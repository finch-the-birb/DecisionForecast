"""Synchronized NYSE-calendar panel dataset for Stage 1 training and evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import torch
from scipy import stats  # type: ignore[import-untyped]
from torch.utils.data import Dataset

from src.data.indexed_text_bags import IndexedTextBagStore
from src.data.selective_norm import (
    _DEFAULT_STAGE1_QUANTILES,
    HAR_FEATURE_DIM,
    FrozenGJRAnchorPanel,
    GJRParams,
    _validate_quantiles_array,
    build_regime_stats,
    compute_causal_prefix_vol_panel,
    compute_gjr_ewma_window_stats,
    compute_har_range_vol_panel,
    compute_stationary_har_features_panel,
    normalize_endo_with_sigma,
    selective_revin_stage1,
)

RevINVolMode = Literal["window_std", "ewma", "gjr_ewma", "gjr_garch_frozen", "ewma_full", "pdv_asym"]


class SynchronizedPanelDataset(Dataset):
    """Synchronized cross-sectional panel Dataset aligned to a single NYSE calendar."""

    def __init__(
        self,
        calendar: pd.DatetimeIndex | Sequence[object],
        tickers: Sequence[str],
        endo_panel: np.ndarray,
        exo_panel: np.ndarray,
        close_panel: np.ndarray,
        is_tradable_panel: np.ndarray,
        sample_indices: Sequence[int] | np.ndarray,
        *,
        lookback: int = 60,
        horizon: int = 10,
        quantiles: Sequence[float] = _DEFAULT_STAGE1_QUANTILES,
        endo_ret_idx: int = 0,
        std_floor: float = 1e-6,
        revin_vol_mode: RevINVolMode = "window_std",
        revin_ewma_span: int = 20,
        zero_drift_denorm: bool = False,
        sigma_train_per_ticker: Sequence[float] | np.ndarray | None = None,
        gjr_params: GJRParams | None = None,
        anchor_panel: FrozenGJRAnchorPanel | None = None,
        har_features_panel: np.ndarray | None = None,
        har_mode: Literal["raw_scaled", "stationary_log_ratio"] = "raw_scaled",
        bag_embs_panel: np.ndarray | None = None,
        bag_mask_panel: np.ndarray | None = None,
        msg_count_panel: np.ndarray | None = None,
        text_bag_mode: Literal["dense", "indexed"] = "dense",
        text_bag_store: IndexedTextBagStore | None = None,
        shift_news_days: int = 0,
    ) -> None:
        super().__init__()
        self.calendar = pd.DatetimeIndex(pd.to_datetime(calendar)).normalize()
        self.tickers = tuple(str(t) for t in tickers)
        self.lookback, self.horizon, self.endo_ret_idx, self.std_floor = int(lookback), int(horizon), int(endo_ret_idx), float(std_floor)
        if revin_vol_mode not in ("window_std", "ewma", "gjr_ewma", "gjr_garch_frozen", "ewma_full", "pdv_asym"):
            raise ValueError(f"Unsupported revin_vol_mode={revin_vol_mode!r}")
        if int(revin_ewma_span) < 1 or self.lookback < 1 or self.horizon < 1 or self.std_floor <= 0.0:
            raise ValueError("Invalid lookback, horizon, revin_ewma_span, or std_floor")
        self.revin_vol_mode: RevINVolMode = revin_vol_mode
        self.revin_ewma_span, self.zero_drift_denorm = int(revin_ewma_span), bool(zero_drift_denorm)

        taus_arr = _validate_quantiles_array(quantiles)
        if taus_arr.shape[0] > 1 and not bool(np.all(np.diff(taus_arr) > 0.0)):
            raise ValueError("quantiles must be strictly increasing")
        self.quantiles: tuple[float, ...] = tuple(float(q) for q in taus_arr)
        self._default_z_q = np.ascontiguousarray(stats.norm.ppf(taus_arr), dtype=np.float32)

        n_dates, n_tickers = len(self.calendar), len(self.tickers)
        if n_dates < self.lookback + self.horizon or n_tickers < 1:
            raise ValueError(f"Invalid panel dimensions: dates={n_dates}, tickers={n_tickers}")

        if sigma_train_per_ticker is not None:
            st_arr = np.asarray(sigma_train_per_ticker, dtype=np.float64)
            if st_arr.shape != (n_tickers,) or not bool(np.isfinite(st_arr).all()) or not bool((st_arr > 0.0).all()):
                raise ValueError("sigma_train_per_ticker must be [N] finite positive")
            self.sigma_train_per_ticker: np.ndarray | None = np.ascontiguousarray(st_arr, dtype=np.float64)
        else:
            self.sigma_train_per_ticker = None
        self.gjr_params = gjr_params if gjr_params is not None else GJRParams()

        self.endo_panel = np.ascontiguousarray(endo_panel, dtype=np.float32)
        self.exo_panel = np.ascontiguousarray(exo_panel, dtype=np.float32)
        self.close_panel = np.ascontiguousarray(close_panel, dtype=np.float64)
        self.is_tradable_panel = np.ascontiguousarray(is_tradable_panel, dtype=bool)
        if (
            self.endo_panel.ndim != 3
            or self.endo_panel.shape[:2] != (n_dates, n_tickers)
            or self.exo_panel.ndim != 3
            or self.exo_panel.shape[:2] != (n_dates, n_tickers)
            or self.close_panel.shape != (n_dates, n_tickers)
            or self.is_tradable_panel.shape != (n_dates, n_tickers)
            or not (0 <= self.endo_ret_idx < self.endo_panel.shape[2])
        ):
            raise ValueError("Panel array shapes do not match (n_dates, n_tickers) or endo_ret_idx")

        if self.revin_vol_mode in ("ewma_full", "pdv_asym"):
            cm: Literal["ewma_full", "pdv_asym"] = self.revin_vol_mode
            self.causal_vol_panel: np.ndarray | None = compute_causal_prefix_vol_panel(
                self.endo_panel, self.is_tradable_panel, mode=cm, ewma_span=self.revin_ewma_span, std_floor=self.std_floor, endo_ret_idx=self.endo_ret_idx
            )
        else:
            self.causal_vol_panel = None

        idx_arr = np.asarray(sample_indices, dtype=np.int64)
        if idx_arr.ndim != 1 or (idx_arr.size > 0 and (int(idx_arr.min()) < self.lookback or int(idx_arr.max()) > n_dates - self.horizon)):
            raise ValueError("sample_indices must be 1D within [lookback, n_dates - horizon]")
        self.sample_indices = idx_arr

        if anchor_panel is not None:
            if not isinstance(anchor_panel, FrozenGJRAnchorPanel):
                raise TypeError(f"anchor_panel must be FrozenGJRAnchorPanel, got {type(anchor_panel)}")
            exp_3d = (n_dates, n_tickers, self.horizon)
            for attr, exp in (
                ("anchor_mu", exp_3d), ("anchor_sigma", exp_3d), ("anchor_gjr_sigma", exp_3d),
                ("anchor_u_init", (n_tickers,)), ("anchor_v_init", (n_tickers,)), ("sigma_train_per_ticker", (n_tickers,)),
            ):
                if getattr(anchor_panel, attr).shape != exp:
                    raise ValueError(f"anchor_panel.{attr} shape mismatch: expected {exp}")
            if anchor_panel.anchor_gjr_mu is not None and anchor_panel.anchor_gjr_mu.shape != exp_3d:
                raise ValueError("anchor_panel.anchor_gjr_mu shape mismatch")
            if anchor_panel.anchor_z_q is not None and anchor_panel.anchor_z_q.shape != (n_tickers, len(self.quantiles)):
                raise ValueError("anchor_panel.anchor_z_q shape mismatch")
        self.anchor_panel = anchor_panel

        if har_mode not in ("raw_scaled", "stationary_log_ratio"):
            raise ValueError(f"Unsupported har_mode={har_mode!r}")
        self.har_mode: Literal["raw_scaled", "stationary_log_ratio"] = har_mode
        if har_features_panel is not None:
            har_arr = np.ascontiguousarray(har_features_panel, dtype=np.float32)
            if har_arr.shape != (n_dates, n_tickers, HAR_FEATURE_DIM):
                raise ValueError(f"har_features_panel shape {har_arr.shape} != {(n_dates, n_tickers, HAR_FEATURE_DIM)}")
            self.har_features_panel = np.nan_to_num(har_arr, nan=0.0, posinf=0.0, neginf=0.0) if not np.isfinite(har_arr).all() else har_arr
        elif self.har_mode == "stationary_log_ratio":
            self.har_features_panel = compute_stationary_har_features_panel(self.endo_panel, self.is_tradable_panel, std_floor=self.std_floor, endo_ret_idx=self.endo_ret_idx)
        else:
            if self.sigma_train_per_ticker is not None:
                sig_har = self.sigma_train_per_ticker
            elif self.anchor_panel is not None:
                sig_har = self.anchor_panel.sigma_train_per_ticker
            else:
                pref_ret = np.asarray(self.endo_panel[: self.lookback, :, self.endo_ret_idx], dtype=np.float64)
                pref_trad = self.is_tradable_panel[: self.lookback]
                raw_s, val_s = np.full(n_tickers, np.nan, dtype=np.float64), []
                for k in range(n_tickers):
                    vk = pref_trad[:, k] & np.isfinite(pref_ret[:, k])
                    if int(vk.sum()) >= 2 and np.isfinite(sk := float(np.std(pref_ret[vk, k], ddof=0))):
                        raw_s[k] = sk
                        if sk > 0.0:
                            val_s.append(sk)
                sig_har = np.maximum(np.where(np.isfinite(raw_s), raw_s, float(np.median(val_s)) if val_s else 0.015), max(self.std_floor, 1e-4)).astype(np.float64)
            self.har_features_panel = compute_har_range_vol_panel(self.endo_panel, self.is_tradable_panel, sig_har, std_floor=self.std_floor, endo_ret_idx=self.endo_ret_idx)

        if text_bag_mode not in ("dense", "indexed") or (text_bag_mode == "dense" and text_bag_store is not None):
            raise ValueError("Invalid text_bag_mode / text_bag_store combination")
        if isinstance(shift_news_days, bool) or int(shift_news_days) < 0:
            raise ValueError(f"shift_news_days must be a non-negative integer, got {shift_news_days!r}")
        self.shift_news_days = int(shift_news_days)
        self.text_bag_mode: Literal["dense", "indexed"] = text_bag_mode
        self.text_bag_store: IndexedTextBagStore | None = None
        bag_flags = (bag_embs_panel is not None, bag_mask_panel is not None, msg_count_panel is not None)
        if any(bag_flags) and not all(bag_flags):
            raise ValueError("bag_embs_panel, bag_mask_panel, and msg_count_panel must all be provided or all be None")

        self.bag_embs_panel: np.ndarray | None = None
        self.bag_mask_panel: np.ndarray | None = None
        self.msg_count_panel: np.ndarray | None = None
        self._has_text_bags = False
        if text_bag_mode == "indexed":
            base_store: IndexedTextBagStore | None = None
            if text_bag_store is not None:
                if (text_bag_store.n_dates, text_bag_store.n_tickers) != (n_dates, n_tickers):
                    raise ValueError("text_bag_store dimensions do not match panel")
                base_store = text_bag_store
            elif all(bag_flags):
                assert bag_embs_panel is not None and bag_mask_panel is not None and msg_count_panel is not None
                base_store = IndexedTextBagStore.from_dense_arrays(bag_embs_panel, bag_mask_panel, msg_count_panel)
            if base_store is not None and self.shift_news_days > 0:
                shifted_cell = torch.full_like(base_store.cell_to_slot, -1)
                if self.shift_news_days < base_store.n_dates:
                    shifted_cell[self.shift_news_days :] = base_store.cell_to_slot[: -self.shift_news_days]
                self.text_bag_store = IndexedTextBagStore(
                    cell_to_slot=shifted_cell,
                    slot_embs=base_store.slot_embs,
                    slot_mask=base_store.slot_mask,
                    slot_msg_count=base_store.slot_msg_count,
                    slot_age_hours=base_store.slot_age_hours,
                    slot_is_offhours=base_store.slot_is_offhours,
                    storage_dtype=base_store.storage_dtype,
                )
            else:
                self.text_bag_store = base_store
        elif all(bag_flags):
            be, bm, mc = np.asarray(bag_embs_panel, dtype=np.float32), np.asarray(bag_mask_panel, dtype=bool), np.asarray(msg_count_panel, dtype=np.int64)
            if be.ndim not in (4, 5) or be.shape[:2] != (n_dates, n_tickers) or bm.shape != (n_dates, n_tickers, be.shape[2]) or mc.shape != (n_dates, n_tickers):
                raise ValueError("Dense text-bag array shapes do not match panel")
            self.bag_embs_panel, self.bag_mask_panel, self.msg_count_panel, self._has_text_bags = be, bm, mc, True

    def __len__(self) -> int:
        return int(self.sample_indices.shape[0])

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        end_idx = int(self.sample_indices[item])
        start_idx, t_origin = end_idx - self.lookback, end_idx - 1
        n_tickers, d_endo, c_exo = len(self.tickers), self.endo_panel.shape[2], self.exo_panel.shape[2]

        x_endo_out = np.empty((n_tickers, self.lookback, d_endo), dtype=np.float32)
        x_exo_out = np.empty((n_tickers, self.lookback, c_exo), dtype=np.float32)
        y_out = np.zeros((n_tickers, self.horizon), dtype=np.float32)
        mu_out, sigma_out = np.zeros(n_tickers, dtype=np.float32), np.ones(n_tickers, dtype=np.float32)
        gjr_cum_out = np.empty((n_tickers, self.horizon), dtype=np.float32)
        regime_stats_out = np.empty((n_tickers, 4), dtype=np.float32)
        tradable = self.is_tradable_panel[t_origin].copy()
        target_valid_mask = np.zeros((n_tickers, self.horizon), dtype=bool)
        h_sqrt = np.sqrt(np.arange(1, self.horizon + 1, dtype=np.float64))

        for k in range(n_tickers):
            raw_endo = self.endo_panel[start_idx:end_idx, k, :]
            raw_exo = self.exo_panel[start_idx:end_idx, k, :]
            if not np.isfinite(raw_endo).all():
                raw_endo = np.nan_to_num(raw_endo, nan=0.0, posinf=0.0, neginf=0.0)
            if not np.isfinite(raw_exo).all():
                raw_exo = np.nan_to_num(raw_exo, nan=0.0, posinf=0.0, neginf=0.0)

            sig_tr_k = float(self.sigma_train_per_ticker[k]) if self.sigma_train_per_ticker is not None else None
            vm = self.revin_vol_mode
            if vm == "gjr_garch_frozen" and self.anchor_panel is not None:
                sigma = max(float(self.anchor_panel.anchor_gjr_sigma[t_origin, k, 0]), self.std_floor)
                sigma_prev = max(float(self.anchor_panel.anchor_gjr_sigma[t_origin - 1, k, 0]), self.std_floor) if t_origin > 0 else sigma
                gjr_cum = np.maximum(np.asarray(self.anchor_panel.anchor_gjr_sigma[t_origin, k], dtype=np.float32), np.float32(self.std_floor))
                sig_ref = sig_tr_k if sig_tr_k is not None else max(float(self.anchor_panel.sigma_train_per_ticker[k]), self.std_floor)
                reg_stats = build_regime_stats(sigma, sigma_prev, sig_ref, float(raw_endo[-1, self.endo_ret_idx]))
                endo_norm, mu = normalize_endo_with_sigma(raw_endo, endo_ret_idx=self.endo_ret_idx, sigma=sigma, zero_drift_denorm=self.zero_drift_denorm)
                exo_pass = np.array(raw_exo, dtype=np.float32, copy=True)
            elif vm in ("ewma_full", "pdv_asym"):
                assert self.causal_vol_panel is not None
                sigma, sigma_prev = float(self.causal_vol_panel[t_origin, k]), float(self.causal_vol_panel[max(t_origin - 1, 0), k])
                endo_norm, mu = normalize_endo_with_sigma(raw_endo, endo_ret_idx=self.endo_ret_idx, sigma=sigma, zero_drift_denorm=self.zero_drift_denorm)
                exo_pass = np.array(raw_exo, dtype=np.float32, copy=True)
                gjr_cum = (sigma * h_sqrt).astype(np.float32)
                reg_stats = build_regime_stats(sigma, sigma_prev, sig_tr_k if sig_tr_k is not None else sigma, float(raw_endo[-1, self.endo_ret_idx]))
            elif vm in ("window_std", "ewma"):
                rm: Literal["window_std", "ewma"] = vm
                endo_norm, exo_pass, mu, sigma = selective_revin_stage1(
                    raw_endo, raw_exo, endo_ret_idx=self.endo_ret_idx, std_floor=self.std_floor, vol_mode=rm, ewma_span=self.revin_ewma_span, zero_drift_denorm=self.zero_drift_denorm
                )
                sigma_prev = sigma if raw_endo.shape[0] == 1 else selective_revin_stage1(
                    raw_endo[:-1], raw_exo[:-1], endo_ret_idx=self.endo_ret_idx, std_floor=self.std_floor, vol_mode=rm, ewma_span=self.revin_ewma_span, zero_drift_denorm=self.zero_drift_denorm
                )[3]
                gjr_cum = (sigma * h_sqrt).astype(np.float32)
                reg_stats = build_regime_stats(sigma, sigma_prev, sig_tr_k if sig_tr_k is not None else sigma, float(raw_endo[-1, self.endo_ret_idx]))
            else:
                ret_k = np.asarray(raw_endo[:, self.endo_ret_idx], dtype=np.float64)
                sigma, _, gjr_cum, reg_stats = compute_gjr_ewma_window_stats(ret_k, horizon=self.horizon, sigma_train=sig_tr_k, gjr_params=self.gjr_params, std_floor=self.std_floor)
                endo_norm, mu = normalize_endo_with_sigma(raw_endo, endo_ret_idx=self.endo_ret_idx, sigma=sigma, zero_drift_denorm=self.zero_drift_denorm)
                exo_pass = np.array(raw_exo, dtype=np.float32, copy=True)

            x_endo_out[k], x_exo_out[k], mu_out[k], sigma_out[k], gjr_cum_out[k], regime_stats_out[k] = endo_norm, exo_pass, mu, sigma, gjr_cum, reg_stats
            p0, p_fut = self.close_panel[t_origin, k], self.close_panel[end_idx : end_idx + self.horizon, k]
            p0_valid = bool(np.isfinite(p0) and p0 > 0.0)
            if not p0_valid:
                tradable[k] = False
            elif tradable[k]:
                fut_ok = np.isfinite(p_fut) & (p_fut > 0.0)
                target_valid_mask[k] = fut_ok
                if bool(fut_ok.any()):
                    safe_p_fut = np.where(fut_ok, p_fut, p0)
                    y_out[k] = np.where(fut_ok, np.log(safe_p_fut / p0), 0.0).astype(np.float32)

        out: dict[str, torch.Tensor] = {
            "x_endo": torch.from_numpy(x_endo_out), "x_exo": torch.from_numpy(x_exo_out), "y": torch.from_numpy(y_out),
            "revin_mu": torch.from_numpy(mu_out), "revin_sigma": torch.from_numpy(sigma_out), "gjr_cum_sigma": torch.from_numpy(gjr_cum_out),
            "regime_stats": torch.from_numpy(regime_stats_out),
            "is_tradable": torch.from_numpy(tradable), "target_valid_mask": torch.from_numpy(target_valid_mask),
            "date_idx": torch.tensor(end_idx, dtype=torch.int64),
        }
        if self.anchor_panel is not None:
            out["anchor_gjr_sigma"] = torch.from_numpy(np.ascontiguousarray(self.anchor_panel.anchor_gjr_sigma[t_origin], dtype=np.float32))
        if self.text_bag_mode == "dense" and self._has_text_bags:
            assert self.bag_embs_panel is not None and self.bag_mask_panel is not None and self.msg_count_panel is not None
            if self.shift_news_days == 0:
                be_out = np.ascontiguousarray(np.swapaxes(self.bag_embs_panel[start_idx:end_idx], 0, 1), dtype=np.float32)
                bm_out = np.ascontiguousarray(np.swapaxes(self.bag_mask_panel[start_idx:end_idx], 0, 1), dtype=bool)
                mc_out = np.ascontiguousarray(np.swapaxes(self.msg_count_panel[start_idx:end_idx], 0, 1), dtype=np.int64)
            else:
                s_lo = max(0, start_idx - self.shift_news_days)
                s_hi = max(0, end_idx - self.shift_news_days)
                pad_left = max(0, self.shift_news_days - start_idx)
                n_copy = max(0, s_hi - s_lo)
                be_out = np.zeros((n_tickers, self.lookback, *self.bag_embs_panel.shape[2:]), dtype=np.float32)
                bm_out = np.zeros((n_tickers, self.lookback, self.bag_mask_panel.shape[2]), dtype=bool)
                mc_out = np.zeros((n_tickers, self.lookback), dtype=np.int64)
                if n_copy > 0:
                    be_out[:, pad_left : pad_left + n_copy] = np.swapaxes(self.bag_embs_panel[s_lo:s_hi], 0, 1)
                    bm_out[:, pad_left : pad_left + n_copy] = np.swapaxes(self.bag_mask_panel[s_lo:s_hi], 0, 1)
                    mc_out[:, pad_left : pad_left + n_copy] = np.swapaxes(self.msg_count_panel[s_lo:s_hi], 0, 1)
            if not np.isfinite(be_out).all():
                be_out = np.nan_to_num(be_out, nan=0.0, posinf=0.0, neginf=0.0)
            out["bag_embs"] = torch.from_numpy(be_out)
            out["bag_mask"] = torch.from_numpy(bm_out)
            out["msg_count"] = torch.from_numpy(mc_out)
        return out
