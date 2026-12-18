"""Compact indexed storage and unique-slot batch encoder for Stage 1 news bags."""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch
from torch import nn

StorageDType = Literal["float16", "float32"]
MAX_GPU_TEXT_STORE_BYTES: int = 4_000_000_000


def _norm_device(device: torch.device | str) -> torch.device:
    d = torch.device(device)
    return torch.device("cuda", torch.cuda.current_device()) if d.type == "cuda" and d.index is None and torch.cuda.is_available() else d


class IndexedTextBagStore:
    """Compact store of non-empty ``(date, ticker)`` bags with unique-slot encoding."""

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
            raise ValueError(f"storage_dtype must be 'float16' or 'float32', got {storage_dtype!r}")
        self.storage_dtype: StorageDType = storage_dtype
        cell_t = torch.as_tensor(cell_to_slot, dtype=torch.int32).cpu().contiguous()
        if cell_t.ndim != 2:
            raise ValueError(f"cell_to_slot must be 2D [T, N], got shape {tuple(cell_t.shape)}")
        t_dtype = torch.float16 if storage_dtype == "float16" else torch.float32
        embs_t = torch.as_tensor(slot_embs, dtype=t_dtype).cpu().contiguous()
        mask_t = torch.as_tensor(slot_mask, dtype=torch.bool).cpu().contiguous()
        msg_t = torch.as_tensor(slot_msg_count, dtype=torch.int64).cpu().contiguous()
        if embs_t.ndim not in (3, 4):
            raise ValueError(f"slot_embs must have shape [S, M, D] or [S, M, L_mix, D], got {tuple(embs_t.shape)}")
        n_slots, max_items = int(embs_t.size(0)), int(embs_t.size(1))
        if mask_t.shape != (n_slots, max_items) or msg_t.shape != (n_slots,):
            raise ValueError("slot_mask or slot_msg_count shape mismatch")
        age_t = torch.zeros((n_slots, max_items), dtype=torch.float32) if slot_age_hours is None else torch.as_tensor(slot_age_hours, dtype=torch.float32).cpu().contiguous()
        off_t = torch.zeros((n_slots, max_items), dtype=torch.float32) if slot_is_offhours is None else torch.as_tensor(slot_is_offhours, dtype=torch.float32).cpu().contiguous()
        if age_t.shape != (n_slots, max_items) or off_t.shape != (n_slots, max_items):
            raise ValueError("slot_age_hours or slot_is_offhours shape mismatch")
        if n_slots > 0 and (vs := cell_t[cell_t >= 0]).numel() > 0 and int(vs.max().item()) >= n_slots:
            raise ValueError("cell_to_slot contains slot index >= n_slots")

        self.cell_to_slot, self.slot_embs, self.slot_mask = cell_t, embs_t, mask_t
        self.slot_msg_count, self.slot_age_hours, self.slot_is_offhours = msg_t, age_t, off_t
        self.n_dates, self.n_tickers, self.n_slots, self.max_items = int(cell_t.size(0)), int(cell_t.size(1)), n_slots, max_items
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
        if storage_dtype not in ("float16", "float32"):
            raise ValueError(f"storage_dtype must be 'float16' or 'float32', got {storage_dtype!r}")
        embs_arr, mask_arr, msg_arr = np.asarray(bag_embs), np.asarray(bag_mask, dtype=bool), np.asarray(msg_count, dtype=np.int64)
        if embs_arr.ndim not in (4, 5):
            raise ValueError(f"bag_embs must be 4D or 5D, got {embs_arr.shape}")
        n_dates, n_tickers, max_items = embs_arr.shape[:3]
        if mask_arr.shape != (n_dates, n_tickers, max_items) or msg_arr.shape != (n_dates, n_tickers):
            raise ValueError("bag_mask or msg_count shape mismatch")
        age_arr = None if bag_age_hours is None else np.asarray(bag_age_hours, dtype=np.float32)
        off_arr = None if bag_is_offhours is None else np.asarray(bag_is_offhours, dtype=np.float32)
        if (age_arr is not None and age_arr.shape != mask_arr.shape) or (off_arr is not None and off_arr.shape != mask_arr.shape):
            raise ValueError("bag_age_hours or bag_is_offhours shape mismatch")

        t_idx, k_idx = np.nonzero(mask_arr.any(axis=-1) & (msg_arr > 0))
        n_slots = int(t_idx.shape[0])
        cell_to_slot = np.full((n_dates, n_tickers), -1, dtype=np.int32)
        np_dtype = np.float16 if storage_dtype == "float16" else np.float32
        if n_slots > 0:
            cell_to_slot[t_idx, k_idx] = np.arange(n_slots, dtype=np.int32)
            se = np.asarray(embs_arr[t_idx, k_idx], dtype=np.float32)
            if not np.isfinite(se).all():
                se = np.nan_to_num(se, nan=0.0, posinf=0.0, neginf=0.0)
            slot_embs_np = np.ascontiguousarray(se, dtype=np_dtype)
            slot_mask_np = np.ascontiguousarray(mask_arr[t_idx, k_idx], dtype=bool)
            slot_msg_np = np.ascontiguousarray(msg_arr[t_idx, k_idx], dtype=np.int64)
            if age_arr is not None:
                sa = np.nan_to_num(np.asarray(age_arr[t_idx, k_idx], dtype=np.float32), nan=0.0, posinf=168.0, neginf=0.0)
                slot_age_np = np.ascontiguousarray(np.where(slot_mask_np, sa, np.float32(0.0)), dtype=np.float32)
            else:
                slot_age_np = np.zeros((n_slots, max_items), dtype=np.float32)
            if off_arr is not None:
                so = np.nan_to_num(np.asarray(off_arr[t_idx, k_idx], dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)
                slot_off_np = np.ascontiguousarray(np.where(slot_mask_np, so, np.float32(0.0)), dtype=np.float32)
            else:
                slot_off_np = np.zeros((n_slots, max_items), dtype=np.float32)
        else:
            slot_embs_np = np.zeros((0, max_items, *embs_arr.shape[3:]), dtype=np_dtype)
            slot_mask_np = np.zeros((0, max_items), dtype=bool)
            slot_msg_np = np.zeros((0,), dtype=np.int64)
            slot_age_np = np.zeros((0, max_items), dtype=np.float32)
            slot_off_np = np.zeros((0, max_items), dtype=np.float32)
        return cls(
            cell_to_slot=cell_to_slot, slot_embs=slot_embs_np, slot_mask=slot_mask_np,
            slot_msg_count=slot_msg_np, slot_age_hours=slot_age_np, slot_is_offhours=slot_off_np, storage_dtype=storage_dtype,
        )

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.cell_to_slot, self.slot_embs, self.slot_mask, self.slot_msg_count, self.slot_age_hours, self.slot_is_offhours))

    @property
    def device(self) -> torch.device:
        return self.cell_to_slot.device

    def to(self, device: torch.device | str) -> IndexedTextBagStore:
        target = _norm_device(device)
        if self.cell_to_slot.device == target:
            return self
        self.cell_to_slot, self.slot_embs = self.cell_to_slot.to(device=target).contiguous(), self.slot_embs.to(device=target).contiguous()
        self.slot_mask, self.slot_msg_count = self.slot_mask.to(device=target).contiguous(), self.slot_msg_count.to(device=target).contiguous()
        self.slot_age_hours, self.slot_is_offhours = self.slot_age_hours.to(device=target).contiguous(), self.slot_is_offhours.to(device=target).contiguous()
        return self

    def _infer_out_dim(self, text_encoder: nn.Module, device: torch.device) -> int:
        if (d_out := getattr(text_encoder, "d_out", None)) is not None:
            return int(d_out) + 1
        de = torch.zeros((1, 1, self.max_items, *self.tail_shape), dtype=torch.float32, device=device)
        dm = torch.zeros((1, 1, self.max_items), dtype=torch.bool, device=device)
        dc = torch.zeros((1, 1), dtype=torch.int64, device=device)
        with torch.no_grad():
            if bool(getattr(text_encoder, "accepts_temporal_metadata", False)):
                dmeta = torch.zeros((1, 1, self.max_items), dtype=torch.float32, device=device)
                out = text_encoder(de, dm, dc, bag_age_hours=dmeta, bag_is_offhours=dmeta)
            else:
                out = text_encoder(de, dm, dc)
        return int((out[0] if isinstance(out, tuple) else out).size(-1))

    def encode_windows(self, date_idx: torch.Tensor, lookback: int, text_encoder: nn.Module, device: torch.device, *, _force_host_gather: bool = False) -> torch.Tensor:
        target, L = _norm_device(device), int(lookback)
        if L < 1:
            raise ValueError(f"lookback must be >= 1, got {L}")
        idx_t = torch.as_tensor(date_idx, dtype=torch.int64)
        if idx_t.ndim != 1:
            raise ValueError(f"date_idx must be 1D, got {tuple(idx_t.shape)}")
        b_dates = int(idx_t.size(0))
        if b_dates == 0:
            return torch.zeros((0, self.n_tickers, L, self._infer_out_dim(text_encoder, target)), dtype=torch.float32, device=target)
        idx_det = idx_t.detach()
        oob = int(idx_det.min().item()) < L or int(idx_det.max().item()) > self.n_dates if idx_det.device.type == "cpu" else bool(((idx_det < L) | (idx_det > self.n_dates)).any().item())
        if oob:
            raise ValueError(f"date_idx out of valid range [{L}, {self.n_dates}]")

        enc_dtype = p0.dtype if (p0 := next(text_encoder.parameters(), None)) is not None else torch.float32
        has_temporal = bool(getattr(text_encoder, "accepts_temporal_metadata", False))
        if self.cell_to_slot.device == target and not _force_host_gather:
            win_dates = idx_det.to(device=target, dtype=torch.int64).unsqueeze(1) + torch.arange(-L, 0, dtype=torch.int64, device=target).unsqueeze(0)  # [B, L]
            u_dates_t, inv_idx = torch.unique(win_dates, sorted=True, return_inverse=True)
            slot_grid = self.cell_to_slot[u_dates_t]  # [U, N]
            u_idx, k_idx = torch.nonzero(slot_grid >= 0, as_tuple=True)
            if u_idx.numel() == 0:
                return torch.zeros((b_dates, self.n_tickers, L, self._infer_out_dim(text_encoder, target)), dtype=torch.float32, device=target)
            act_slots = slot_grid[u_idx, k_idx].to(dtype=torch.int64)
            b_embs, b_mask, b_msg = self.slot_embs[act_slots].unsqueeze(1).to(dtype=enc_dtype), self.slot_mask[act_slots].unsqueeze(1), self.slot_msg_count[act_slots].unsqueeze(1)
            b_age, b_off = (self.slot_age_hours[act_slots].unsqueeze(1), self.slot_is_offhours[act_slots].unsqueeze(1)) if has_temporal else (None, None)
        else:
            s_dev = self.cell_to_slot.device
            win_dates = idx_det.to(device=s_dev, dtype=torch.int64).unsqueeze(1) + torch.arange(-L, 0, dtype=torch.int64, device=s_dev).unsqueeze(0)  # [B, L]
            u_dates_t, inv_idx = torch.unique(win_dates, sorted=True, return_inverse=True)
            slot_grid = self.cell_to_slot[u_dates_t]  # [U, N]
            non_empty = slot_grid >= 0
            if not bool(non_empty.any().item()):
                return torch.zeros((b_dates, self.n_tickers, L, self._infer_out_dim(text_encoder, target)), dtype=torch.float32, device=target)
            u_idx, k_idx = torch.nonzero(non_empty, as_tuple=True)
            act_slots = slot_grid[u_idx, k_idx].to(dtype=torch.int64)
            b_embs, b_mask, b_msg = self.slot_embs[act_slots].unsqueeze(1).to(device=target, dtype=enc_dtype), self.slot_mask[act_slots].unsqueeze(1).to(device=target), self.slot_msg_count[act_slots].unsqueeze(1).to(device=target)
            b_age, b_off = (self.slot_age_hours[act_slots].unsqueeze(1).to(device=target, dtype=torch.float32), self.slot_is_offhours[act_slots].unsqueeze(1).to(device=target, dtype=torch.float32)) if has_temporal else (None, None)
            u_idx, k_idx, inv_idx = u_idx.to(device=target), k_idx.to(device=target), inv_idx.to(device=target)

        enc = text_encoder(b_embs, b_mask, b_msg, bag_age_hours=b_age, bag_is_offhours=b_off) if has_temporal else text_encoder(b_embs, b_mask, b_msg)
        enc_flat = (enc[0] if isinstance(enc, tuple) else enc).squeeze(1).to(dtype=torch.float32)
        grid = enc_flat.new_zeros((int(u_dates_t.size(0)), self.n_tickers, int(enc_flat.size(-1)))).index_put((u_idx, k_idx), enc_flat)
        return grid[inv_idx].permute(0, 2, 1, 3).contiguous()
