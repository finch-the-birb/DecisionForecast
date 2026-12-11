"""Compact indexed storage and unique-slot batch encoder for Stage 1 FinBERT news bags."""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch
from torch import nn

StorageDType = Literal["float16", "float32"]


class IndexedTextBagStore:
    """Compact store of non-empty ``(date, ticker)`` FinBERT bags with unique-slot encoding.

    Instead of materializing ``[B_dates, N, L, M, ...]`` dense tensors inside every
    ``DataLoader`` worker batch (~4.6 GB/batch for ``B=32, N=61, L=96, M=8``),
    this store retains only non-empty ``(date, ticker)`` cells in contiguous slot
    arrays plus an ``int32`` index table ``cell_to_slot [T, N]`` (``-1`` on empty
    days). During training/evaluation, :meth:`encode_windows` encodes each unique
    non-empty ``(date, ticker)`` slot in the batch exactly once via ``text_encoder``
    and gathers the resulting ``[B_dates, N, L, d_out + 1]`` tensor on ``device``
    while preserving full autograd flow to ``text_encoder``.
    """

    def __init__(
        self,
        *,
        cell_to_slot: np.ndarray | torch.Tensor,
        slot_embs: np.ndarray | torch.Tensor,
        slot_mask: np.ndarray | torch.Tensor,
        slot_msg_count: np.ndarray | torch.Tensor,
        slot_age_hours: np.ndarray | torch.Tensor | None = None,
        slot_is_offhours: np.ndarray | torch.Tensor | None = None,
        storage_dtype: StorageDType = "float16",
    ) -> None:
        if storage_dtype not in ("float16", "float32"):
            raise ValueError(
                f"storage_dtype must be 'float16' or 'float32', got {storage_dtype!r}"
            )
        self.storage_dtype: StorageDType = storage_dtype

        cell_t = torch.as_tensor(cell_to_slot, dtype=torch.int32).cpu().contiguous()
        if cell_t.ndim != 2:
            raise ValueError(f"cell_to_slot must be 2D [T, N], got shape {tuple(cell_t.shape)}")

        torch_dtype = torch.float16 if storage_dtype == "float16" else torch.float32
        embs_t = torch.as_tensor(slot_embs, dtype=torch_dtype).cpu().contiguous()
        mask_t = torch.as_tensor(slot_mask, dtype=torch.bool).cpu().contiguous()
        msg_t = torch.as_tensor(slot_msg_count, dtype=torch.int64).cpu().contiguous()

        if embs_t.ndim not in (3, 4):
            raise ValueError(
                f"slot_embs must have shape [S, M, 768] or [S, M, L_mix, 768], got {tuple(embs_t.shape)}"
            )
        n_slots, max_items = int(embs_t.size(0)), int(embs_t.size(1))
        if mask_t.shape != (n_slots, max_items):
            raise ValueError(
                f"slot_mask must have shape {(n_slots, max_items)}, got {tuple(mask_t.shape)}"
            )
        if msg_t.shape != (n_slots,):
            raise ValueError(
                f"slot_msg_count must have shape ({n_slots},), got {tuple(msg_t.shape)}"
            )

        if slot_age_hours is None:
            age_t = torch.zeros((n_slots, max_items), dtype=torch.float32)
        else:
            age_t = torch.as_tensor(slot_age_hours, dtype=torch.float32).cpu().contiguous()
            if age_t.shape != (n_slots, max_items):
                raise ValueError(
                    f"slot_age_hours must have shape {(n_slots, max_items)}, got {tuple(age_t.shape)}"
                )

        if slot_is_offhours is None:
            off_t = torch.zeros((n_slots, max_items), dtype=torch.float32)
        else:
            off_t = torch.as_tensor(slot_is_offhours, dtype=torch.float32).cpu().contiguous()
            if off_t.shape != (n_slots, max_items):
                raise ValueError(
                    f"slot_is_offhours must have shape {(n_slots, max_items)}, got {tuple(off_t.shape)}"
                )

        if n_slots > 0:
            valid_slots = cell_t[cell_t >= 0]
            if valid_slots.numel() > 0 and int(valid_slots.max().item()) >= n_slots:
                raise ValueError("cell_to_slot contains slot index >= n_slots")

        self.cell_to_slot: torch.Tensor = cell_t
        self.slot_embs: torch.Tensor = embs_t
        self.slot_mask: torch.Tensor = mask_t
        self.slot_msg_count: torch.Tensor = msg_t
        self.slot_age_hours: torch.Tensor = age_t
        self.slot_is_offhours: torch.Tensor = off_t

        self.n_dates: int = int(cell_t.size(0))
        self.n_tickers: int = int(cell_t.size(1))
        self.n_slots: int = n_slots
        self.max_items: int = max_items
        self.tail_shape: tuple[int, ...] = tuple(int(d) for d in embs_t.shape[2:])

    @classmethod
    def from_dense_arrays(
        cls,
        bag_embs: np.ndarray,
        bag_mask: np.ndarray,
        msg_count: np.ndarray,
        *,
        bag_age_hours: np.ndarray | None = None,
        bag_is_offhours: np.ndarray | None = None,
        storage_dtype: StorageDType = "float16",
    ) -> IndexedTextBagStore:
        """Compact ``[T, N, M, ...]`` dense FinBERT bag arrays into non-empty slots."""
        if storage_dtype not in ("float16", "float32"):
            raise ValueError(
                f"storage_dtype must be 'float16' or 'float32', got {storage_dtype!r}"
            )

        embs_arr = np.asarray(bag_embs)
        mask_arr = np.asarray(bag_mask, dtype=bool)
        msg_arr = np.asarray(msg_count, dtype=np.int64)

        if embs_arr.ndim not in (4, 5):
            raise ValueError(
                f"bag_embs must have shape [T, N, M, 768[, 4]], got {embs_arr.shape}"
            )
        n_dates, n_tickers, max_items = embs_arr.shape[:3]
        if mask_arr.shape != (n_dates, n_tickers, max_items):
            raise ValueError(
                f"bag_mask must have shape {(n_dates, n_tickers, max_items)}, got {mask_arr.shape}"
            )
        if msg_arr.shape != (n_dates, n_tickers):
            raise ValueError(
                f"msg_count must have shape {(n_dates, n_tickers)}, got {msg_arr.shape}"
            )

        age_arr: np.ndarray | None = None
        if bag_age_hours is not None:
            age_arr = np.asarray(bag_age_hours, dtype=np.float32)
            if age_arr.shape != (n_dates, n_tickers, max_items):
                raise ValueError(
                    f"bag_age_hours must have shape {(n_dates, n_tickers, max_items)}, got {age_arr.shape}"
                )

        off_arr: np.ndarray | None = None
        if bag_is_offhours is not None:
            off_arr = np.asarray(bag_is_offhours, dtype=np.float32)
            if off_arr.shape != (n_dates, n_tickers, max_items):
                raise ValueError(
                    f"bag_is_offhours must have shape {(n_dates, n_tickers, max_items)}, got {off_arr.shape}"
                )

        non_empty = mask_arr.any(axis=-1) & (msg_arr > 0)
        t_idx, k_idx = np.nonzero(non_empty)
        n_slots = int(t_idx.shape[0])

        cell_to_slot = np.full((n_dates, n_tickers), -1, dtype=np.int32)
        np_dtype = np.float16 if storage_dtype == "float16" else np.float32
        tail_shape = embs_arr.shape[3:]

        if n_slots > 0:
            cell_to_slot[t_idx, k_idx] = np.arange(n_slots, dtype=np.int32)
            slot_embs_f32 = np.asarray(embs_arr[t_idx, k_idx], dtype=np.float32)
            if not np.isfinite(slot_embs_f32).all():
                slot_embs_f32 = np.nan_to_num(slot_embs_f32, nan=0.0, posinf=0.0, neginf=0.0)
            slot_embs_np = np.ascontiguousarray(slot_embs_f32, dtype=np_dtype)
            slot_mask_np = np.ascontiguousarray(mask_arr[t_idx, k_idx], dtype=bool)
            slot_msg_np = np.ascontiguousarray(msg_arr[t_idx, k_idx], dtype=np.int64)

            if age_arr is not None:
                slot_age_f32 = np.asarray(age_arr[t_idx, k_idx], dtype=np.float32)
                if not np.isfinite(slot_age_f32).all():
                    slot_age_f32 = np.nan_to_num(
                        slot_age_f32, nan=0.0, posinf=168.0, neginf=0.0
                    )
                slot_age_np = np.ascontiguousarray(
                    np.where(slot_mask_np, slot_age_f32, np.float32(0.0)),
                    dtype=np.float32,
                )
            else:
                slot_age_np = np.zeros((n_slots, max_items), dtype=np.float32)

            if off_arr is not None:
                slot_off_f32 = np.asarray(off_arr[t_idx, k_idx], dtype=np.float32)
                if not np.isfinite(slot_off_f32).all():
                    slot_off_f32 = np.nan_to_num(slot_off_f32, nan=0.0, posinf=1.0, neginf=0.0)
                slot_off_np = np.ascontiguousarray(
                    np.where(slot_mask_np, slot_off_f32, np.float32(0.0)),
                    dtype=np.float32,
                )
            else:
                slot_off_np = np.zeros((n_slots, max_items), dtype=np.float32)
        else:
            slot_embs_np = np.zeros((0, max_items, *tail_shape), dtype=np_dtype)
            slot_mask_np = np.zeros((0, max_items), dtype=bool)
            slot_msg_np = np.zeros((0,), dtype=np.int64)
            slot_age_np = np.zeros((0, max_items), dtype=np.float32)
            slot_off_np = np.zeros((0, max_items), dtype=np.float32)

        return cls(
            cell_to_slot=cell_to_slot,
            slot_embs=slot_embs_np,
            slot_mask=slot_mask_np,
            slot_msg_count=slot_msg_np,
            slot_age_hours=slot_age_np,
            slot_is_offhours=slot_off_np,
            storage_dtype=storage_dtype,
        )

    @property
    def nbytes(self) -> int:
        """Total CPU storage footprint in bytes across index and slot tensors."""
        return (
            self.cell_to_slot.numel() * self.cell_to_slot.element_size()
            + self.slot_embs.numel() * self.slot_embs.element_size()
            + self.slot_mask.numel() * self.slot_mask.element_size()
            + self.slot_msg_count.numel() * self.slot_msg_count.element_size()
            + self.slot_age_hours.numel() * self.slot_age_hours.element_size()
            + self.slot_is_offhours.numel() * self.slot_is_offhours.element_size()
        )

    def _infer_out_dim(self, text_encoder: nn.Module, device: torch.device) -> int:
        d_out_attr = getattr(text_encoder, "d_out", None)
        if d_out_attr is not None:
            return int(d_out_attr) + 1
        dummy_embs = torch.zeros(
            (1, 1, self.max_items, *self.tail_shape),
            dtype=torch.float32,
            device=device,
        )
        dummy_mask = torch.zeros((1, 1, self.max_items), dtype=torch.bool, device=device)
        dummy_msg = torch.zeros((1, 1), dtype=torch.int64, device=device)
        with torch.no_grad():
            if bool(getattr(text_encoder, "accepts_temporal_metadata", False)):
                dummy_meta = torch.zeros((1, 1, self.max_items), dtype=torch.float32, device=device)
                dummy_out = text_encoder(
                    dummy_embs,
                    dummy_mask,
                    dummy_msg,
                    bag_age_hours=dummy_meta,
                    bag_is_offhours=dummy_meta,
                )
            else:
                dummy_out = text_encoder(dummy_embs, dummy_mask, dummy_msg)
        if isinstance(dummy_out, tuple):
            dummy_out = dummy_out[0]
        return int(dummy_out.size(-1))

    def encode_windows(
        self,
        date_idx: torch.Tensor,
        lookback: int,
        text_encoder: nn.Module,
        device: torch.device,
    ) -> torch.Tensor:
        """Encode unique non-empty ``(date, ticker)`` slots for ``date_idx`` windows.

        Args:
            date_idx: 1D tensor ``[B_dates]`` of window end indices ``end_idx``,
                corresponding to lookback slices ``[end_idx - lookback, end_idx)``.
            lookback: Lookback length ``L >= 1``.
            text_encoder: Module accepting ``(bag_embs, bag_mask, msg_count)`` and
                returning ``[B, L, d_out + 1]``.
            device: Target computation device.

        Returns:
            Tensor of shape ``[B_dates, N, lookback, d_out + 1]`` in ``torch.float32``.
        """
        lookback_int = int(lookback)
        if lookback_int < 1:
            raise ValueError(f"lookback must be >= 1, got {lookback_int}")

        idx_t = torch.as_tensor(date_idx, dtype=torch.int64)
        if idx_t.ndim != 1:
            raise ValueError(f"date_idx must be 1D [B_dates], got shape {tuple(idx_t.shape)}")
        b_dates = int(idx_t.size(0))

        if b_dates == 0:
            out_dim = self._infer_out_dim(text_encoder, device)
            return torch.zeros(
                (0, self.n_tickers, lookback_int, out_dim),
                dtype=torch.float32,
                device=device,
            )

        end_cpu = idx_t.detach().to(device="cpu", dtype=torch.int64)
        min_end = int(end_cpu.min().item())
        max_end = int(end_cpu.max().item())
        if min_end < lookback_int or max_end > self.n_dates:
            raise ValueError(
                f"date_idx [{min_end}, {max_end}] out of valid range [{lookback_int}, {self.n_dates}]"
            )

        offsets = torch.arange(-lookback_int, 0, dtype=torch.int64).unsqueeze(0)  # [1, L]
        window_dates = end_cpu.unsqueeze(1) + offsets  # [B_dates, L]
        unique_dates, inverse_idx = torch.unique(window_dates, sorted=True, return_inverse=True)
        u_dates = int(unique_dates.size(0))

        slot_grid = self.cell_to_slot[unique_dates]  # [U_dates, N] int32
        non_empty_mask = slot_grid >= 0  # [U_dates, N] bool
        if not bool(non_empty_mask.any().item()):
            out_dim = self._infer_out_dim(text_encoder, device)
            return torch.zeros(
                (b_dates, self.n_tickers, lookback_int, out_dim),
                dtype=torch.float32,
                device=device,
            )

        u_idx, k_idx = torch.nonzero(non_empty_mask, as_tuple=True)
        active_slots = slot_grid[u_idx, k_idx].to(dtype=torch.int64)  # [K_active]

        first_param = next(text_encoder.parameters(), None)
        enc_dtype = first_param.dtype if first_param is not None else torch.float32

        batch_embs = self.slot_embs[active_slots].unsqueeze(1).to(device=device, dtype=enc_dtype)
        batch_mask = self.slot_mask[active_slots].unsqueeze(1).to(device=device)
        batch_msg = self.slot_msg_count[active_slots].unsqueeze(1).to(device=device)

        if bool(getattr(text_encoder, "accepts_temporal_metadata", False)):
            batch_age = self.slot_age_hours[active_slots].unsqueeze(1).to(
                device=device, dtype=torch.float32
            )
            batch_off = self.slot_is_offhours[active_slots].unsqueeze(1).to(
                device=device, dtype=torch.float32
            )
            encoded_slots = text_encoder(
                batch_embs,
                batch_mask,
                batch_msg,
                bag_age_hours=batch_age,
                bag_is_offhours=batch_off,
            )
        else:
            encoded_slots = text_encoder(batch_embs, batch_mask, batch_msg)
        if isinstance(encoded_slots, tuple):
            encoded_slots = encoded_slots[0]
        encoded_flat = encoded_slots.squeeze(1).to(dtype=torch.float32)  # [K_active, d_out + 1]
        out_dim = int(encoded_flat.size(-1))

        grid = encoded_flat.new_zeros((u_dates, self.n_tickers, out_dim))
        grid = grid.index_put((u_idx.to(device=device), k_idx.to(device=device)), encoded_flat)

        gathered = grid[inverse_idx.to(device=device)]  # [B_dates, L, N, d_out + 1]
        out = gathered.permute(0, 2, 1, 3).contiguous()  # [B_dates, N, L, d_out + 1]
        assert out.shape == (b_dates, self.n_tickers, lookback_int, out_dim)
        assert out.dtype == torch.float32
        return out
