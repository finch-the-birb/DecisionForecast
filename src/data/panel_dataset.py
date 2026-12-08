"""Synchronized NYSE-calendar panel dataset for Stage 1 TimeXer-QR training."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd
import torch
from scipy import stats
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

RevINVolMode = Literal[
    "window_std",
    "ewma",
    "gjr_ewma",
    "gjr_garch_frozen",
    "ewma_full",
    "pdv_asym",
]


class SynchronizedPanelDataset(Dataset):
    """Synchronized cross-sectional panel Dataset aligned to a single NYSE calendar.

    Each item corresponds to one forecast origin ``end_idx`` (lookback window
    ``[end_idx - L, end_idx)`` ending at ``t = end_idx - 1``; targets
    ``y_{t+h, k} = ln(P_{t+h, k} / P_{t, k})`` for ``h = 1..H`` over
    ``[end_idx, end_idx + H)``).

    Returns per-date panel tensors ``[N, L, d_endo]``, ``[N, L, C_exo]``,
    ``[N, H]``, ``[N]``, ``[N]``, ``[N, H]``, ``[N, 4]``, ``[N]``, ``[]``,
    which collate across ``B_dates`` in a ``DataLoader`` to ``[B_dates, N, ...]``.
    """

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
        lookback: int = 96,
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
    ) -> None:
        super().__init__()
        self.calendar = pd.DatetimeIndex(pd.to_datetime(calendar)).normalize()
        self.tickers = tuple(str(t) for t in tickers)
        self.lookback = int(lookback)
        self.horizon = int(horizon)
        self.endo_ret_idx = int(endo_ret_idx)
        self.std_floor = float(std_floor)
        if revin_vol_mode not in (
            "window_std",
            "ewma",
            "gjr_ewma",
            "gjr_garch_frozen",
            "ewma_full",
            "pdv_asym",
        ):
            raise ValueError(
                "revin_vol_mode must be 'window_std', 'ewma', 'gjr_ewma', "
                "'gjr_garch_frozen', 'ewma_full', or 'pdv_asym', "
                f"got {revin_vol_mode!r}"
            )
        if int(revin_ewma_span) < 1:
            raise ValueError(f"revin_ewma_span must be >= 1, got {revin_ewma_span}")
        self.revin_vol_mode: RevINVolMode = revin_vol_mode
        self.revin_ewma_span = int(revin_ewma_span)
        self.zero_drift_denorm = bool(zero_drift_denorm)

        if self.lookback < 1:
            raise ValueError(f"lookback must be >= 1, got {self.lookback}")
        if self.horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {self.horizon}")
        if self.std_floor <= 0.0:
            raise ValueError(f"std_floor must be positive, got {self.std_floor}")

        taus_arr = _validate_quantiles_array(quantiles)
        if taus_arr.shape[0] > 1 and not bool(np.all(np.diff(taus_arr) > 0.0)):
            raise ValueError("quantiles must be strictly increasing")
        self.quantiles: tuple[float, ...] = tuple(float(q) for q in taus_arr)
        self._default_z_q: np.ndarray = np.ascontiguousarray(
            stats.norm.ppf(taus_arr), dtype=np.float32
        )

        n_dates = len(self.calendar)
        n_tickers = len(self.tickers)
        if n_dates < self.lookback + self.horizon:
            raise ValueError(
                f"Calendar length {n_dates} < lookback + horizon ({self.lookback + self.horizon})"
            )
        if n_tickers < 1:
            raise ValueError("tickers must be non-empty")

        self.sigma_train_per_ticker: np.ndarray | None
        if sigma_train_per_ticker is not None:
            sigma_train_arr = np.asarray(sigma_train_per_ticker, dtype=np.float64)
            if sigma_train_arr.shape != (n_tickers,):
                raise ValueError(
                    f"sigma_train_per_ticker must have shape ({n_tickers},), "
                    f"got {sigma_train_arr.shape}"
                )
            if not bool(np.isfinite(sigma_train_arr).all()) or not bool(
                (sigma_train_arr > 0.0).all()
            ):
                raise ValueError(
                    "sigma_train_per_ticker must contain strictly finite positive values"
                )
            self.sigma_train_per_ticker = np.ascontiguousarray(sigma_train_arr, dtype=np.float64)
        else:
            self.sigma_train_per_ticker = None
        self.gjr_params: GJRParams = gjr_params if gjr_params is not None else GJRParams()

        self.endo_panel = np.ascontiguousarray(endo_panel, dtype=np.float32)
        self.exo_panel = np.ascontiguousarray(exo_panel, dtype=np.float32)
        self.close_panel = np.ascontiguousarray(close_panel, dtype=np.float64)
        self.is_tradable_panel = np.ascontiguousarray(is_tradable_panel, dtype=bool)

        if self.endo_panel.ndim != 3 or self.endo_panel.shape[:2] != (n_dates, n_tickers):
            raise ValueError(
                f"endo_panel must have shape ({n_dates}, {n_tickers}, d_endo), "
                f"got {self.endo_panel.shape}"
            )
        if self.exo_panel.ndim != 3 or self.exo_panel.shape[:2] != (n_dates, n_tickers):
            raise ValueError(
                f"exo_panel must have shape ({n_dates}, {n_tickers}, C_exo), "
                f"got {self.exo_panel.shape}"
            )
        if self.close_panel.shape != (n_dates, n_tickers):
            raise ValueError(
                f"close_panel must have shape ({n_dates}, {n_tickers}), "
                f"got {self.close_panel.shape}"
            )
        if self.is_tradable_panel.shape != (n_dates, n_tickers):
            raise ValueError(
                f"is_tradable_panel must have shape ({n_dates}, {n_tickers}), "
                f"got {self.is_tradable_panel.shape}"
            )
        if not 0 <= self.endo_ret_idx < self.endo_panel.shape[2]:
            raise ValueError(
                f"endo_ret_idx {self.endo_ret_idx} out of bounds for d_endo={self.endo_panel.shape[2]}"
            )

        self.causal_vol_panel: np.ndarray | None
        if self.revin_vol_mode in ("ewma_full", "pdv_asym"):
            causal_mode: Literal["ewma_full", "pdv_asym"] = self.revin_vol_mode
            self.causal_vol_panel = compute_causal_prefix_vol_panel(
                self.endo_panel,
                self.is_tradable_panel,
                mode=causal_mode,
                ewma_span=self.revin_ewma_span,
                std_floor=self.std_floor,
                endo_ret_idx=self.endo_ret_idx,
            )
        else:
            self.causal_vol_panel = None

        idx_arr = np.asarray(sample_indices, dtype=np.int64)
        if idx_arr.ndim != 1:
            raise ValueError(f"sample_indices must be 1D, got shape {idx_arr.shape}")
        if idx_arr.size > 0:
            min_idx, max_idx = int(idx_arr.min()), int(idx_arr.max())
            if min_idx < self.lookback or max_idx > n_dates - self.horizon:
                raise ValueError(
                    f"sample_indices [{min_idx}, {max_idx}] out of valid range "
                    f"[{self.lookback}, {n_dates - self.horizon}]"
                )
        self.sample_indices = idx_arr

        if anchor_panel is not None:
            if not isinstance(anchor_panel, FrozenGJRAnchorPanel):
                raise TypeError(
                    f"anchor_panel must be FrozenGJRAnchorPanel or None, got {type(anchor_panel)}"
                )
            if anchor_panel.anchor_mu.shape != (n_dates, n_tickers, self.horizon):
                raise ValueError(
                    f"anchor_panel.anchor_mu must have shape ({n_dates}, {n_tickers}, {self.horizon}), "
                    f"got {anchor_panel.anchor_mu.shape}"
                )
            if anchor_panel.anchor_sigma.shape != (n_dates, n_tickers, self.horizon):
                raise ValueError(
                    f"anchor_panel.anchor_sigma must have shape ({n_dates}, {n_tickers}, {self.horizon}), "
                    f"got {anchor_panel.anchor_sigma.shape}"
                )
            if anchor_panel.anchor_gjr_sigma.shape != (n_dates, n_tickers, self.horizon):
                raise ValueError(
                    f"anchor_panel.anchor_gjr_sigma must have shape ({n_dates}, {n_tickers}, {self.horizon}), "
                    f"got {anchor_panel.anchor_gjr_sigma.shape}"
                )
            if anchor_panel.anchor_u_init.shape != (n_tickers,):
                raise ValueError(
                    f"anchor_panel.anchor_u_init must have shape ({n_tickers},), "
                    f"got {anchor_panel.anchor_u_init.shape}"
                )
            if anchor_panel.anchor_v_init.shape != (n_tickers,):
                raise ValueError(
                    f"anchor_panel.anchor_v_init must have shape ({n_tickers},), "
                    f"got {anchor_panel.anchor_v_init.shape}"
                )
            if anchor_panel.sigma_train_per_ticker.shape != (n_tickers,):
                raise ValueError(
                    f"anchor_panel.sigma_train_per_ticker must have shape ({n_tickers},), "
                    f"got {anchor_panel.sigma_train_per_ticker.shape}"
                )
            if anchor_panel.anchor_gjr_mu is not None and anchor_panel.anchor_gjr_mu.shape != (
                n_dates,
                n_tickers,
                self.horizon,
            ):
                raise ValueError(
                    f"anchor_panel.anchor_gjr_mu must have shape ({n_dates}, {n_tickers}, {self.horizon}), "
                    f"got {anchor_panel.anchor_gjr_mu.shape}"
                )
            if anchor_panel.anchor_z_q is not None and anchor_panel.anchor_z_q.shape != (
                n_tickers,
                len(self.quantiles),
            ):
                raise ValueError(
                    f"anchor_panel.anchor_z_q must have shape ({n_tickers}, {len(self.quantiles)}), "
                    f"got {anchor_panel.anchor_z_q.shape}"
                )
        self.anchor_panel: FrozenGJRAnchorPanel | None = anchor_panel

        if har_mode not in ("raw_scaled", "stationary_log_ratio"):
            raise ValueError(
                f"har_mode must be 'raw_scaled' or 'stationary_log_ratio', got {har_mode!r}"
            )
        self.har_mode: Literal["raw_scaled", "stationary_log_ratio"] = har_mode

        if har_features_panel is not None:
            har_arr = np.ascontiguousarray(har_features_panel, dtype=np.float32)
            if har_arr.shape != (n_dates, n_tickers, HAR_FEATURE_DIM):
                raise ValueError(
                    f"har_features_panel must have shape ({n_dates}, {n_tickers}, {HAR_FEATURE_DIM}), "
                    f"got {har_arr.shape}"
                )
            if not np.isfinite(har_arr).all():
                har_arr = np.nan_to_num(har_arr, nan=0.0, posinf=0.0, neginf=0.0)
            self.har_features_panel = har_arr
        elif self.har_mode == "stationary_log_ratio":
            self.har_features_panel = compute_stationary_har_features_panel(
                self.endo_panel,
                self.is_tradable_panel,
                std_floor=self.std_floor,
                endo_ret_idx=self.endo_ret_idx,
            )
        else:
            if self.sigma_train_per_ticker is not None:
                sigma_for_har = self.sigma_train_per_ticker
            elif self.anchor_panel is not None:
                sigma_for_har = self.anchor_panel.sigma_train_per_ticker
            else:
                floor_har = max(self.std_floor, 1e-4)
                prefix_ret = np.asarray(
                    self.endo_panel[: self.lookback, :, self.endo_ret_idx], dtype=np.float64
                )
                prefix_tradable = self.is_tradable_panel[: self.lookback]
                raw_stds = np.full(n_tickers, np.nan, dtype=np.float64)
                valid_stds: list[float] = []
                for k in range(n_tickers):
                    vk = prefix_tradable[:, k] & np.isfinite(prefix_ret[:, k])
                    if int(vk.sum()) >= 2:
                        s_k = float(np.std(prefix_ret[vk, k], ddof=0))
                        if np.isfinite(s_k):
                            raw_stds[k] = s_k
                            if s_k > 0.0:
                                valid_stds.append(s_k)
                fb_std = float(np.median(valid_stds)) if valid_stds else 0.015
                sigma_for_har = np.maximum(
                    np.where(np.isfinite(raw_stds), raw_stds, fb_std),
                    floor_har,
                ).astype(np.float64)
            self.har_features_panel = compute_har_range_vol_panel(
                self.endo_panel,
                self.is_tradable_panel,
                sigma_for_har,
                std_floor=self.std_floor,
                endo_ret_idx=self.endo_ret_idx,
            )

        if text_bag_mode not in ("dense", "indexed"):
            raise ValueError(
                f"text_bag_mode must be 'dense' or 'indexed', got {text_bag_mode!r}"
            )
        if text_bag_mode == "dense" and text_bag_store is not None:
            raise ValueError("text_bag_store requires text_bag_mode='indexed'")
        self.text_bag_mode: Literal["dense", "indexed"] = text_bag_mode
        self.text_bag_store: IndexedTextBagStore | None = None

        bag_flags = (
            bag_embs_panel is not None,
            bag_mask_panel is not None,
            msg_count_panel is not None,
        )
        if any(bag_flags) and not all(bag_flags):
            raise ValueError(
                "bag_embs_panel, bag_mask_panel, and msg_count_panel must all be provided or all be None"
            )

        if text_bag_mode == "indexed":
            self._has_text_bags = False
            self.bag_embs_panel: np.ndarray | None = None
            self.bag_mask_panel: np.ndarray | None = None
            self.msg_count_panel: np.ndarray | None = None
            if text_bag_store is not None:
                if (text_bag_store.n_dates, text_bag_store.n_tickers) != (n_dates, n_tickers):
                    raise ValueError(
                        f"text_bag_store shape {(text_bag_store.n_dates, text_bag_store.n_tickers)} "
                        f"does not match panel {(n_dates, n_tickers)}"
                    )
                self.text_bag_store = text_bag_store
            elif all(bag_flags):
                assert bag_embs_panel is not None
                assert bag_mask_panel is not None
                assert msg_count_panel is not None
                self.text_bag_store = IndexedTextBagStore.from_dense_arrays(
                    bag_embs_panel, bag_mask_panel, msg_count_panel
                )
        else:
            self._has_text_bags = all(bag_flags)
            if self.text_bag_mode == "dense" and self._has_text_bags:
                bag_embs_arr = np.asarray(bag_embs_panel, dtype=np.float32)
                bag_mask_arr = np.asarray(bag_mask_panel, dtype=bool)
                msg_count_arr = np.asarray(msg_count_panel, dtype=np.int64)
                if bag_embs_arr.ndim not in (4, 5) or bag_embs_arr.shape[:2] != (n_dates, n_tickers):
                    raise ValueError(
                        f"bag_embs_panel must have shape ({n_dates}, {n_tickers}, M, 768[, 4]), "
                        f"got {bag_embs_arr.shape}"
                    )
                max_items = bag_embs_arr.shape[2]
                if bag_mask_arr.shape != (n_dates, n_tickers, max_items):
                    raise ValueError(
                        f"bag_mask_panel must have shape ({n_dates}, {n_tickers}, {max_items}), "
                        f"got {bag_mask_arr.shape}"
                    )
                if msg_count_arr.shape != (n_dates, n_tickers):
                    raise ValueError(
                        f"msg_count_panel must have shape ({n_dates}, {n_tickers}), "
                        f"got {msg_count_arr.shape}"
                    )
                self.bag_embs_panel = bag_embs_arr
                self.bag_mask_panel = bag_mask_arr
                self.msg_count_panel = msg_count_arr
            else:
                self.bag_embs_panel = None
                self.bag_mask_panel = None
                self.msg_count_panel = None

    def __len__(self) -> int:
        return int(self.sample_indices.shape[0])

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        end_idx = int(self.sample_indices[item])
        start_idx = end_idx - self.lookback
        t_origin = end_idx - 1
        n_tickers = len(self.tickers)
        d_endo = self.endo_panel.shape[2]
        c_exo = self.exo_panel.shape[2]

        x_endo_out = np.empty((n_tickers, self.lookback, d_endo), dtype=np.float32)
        x_exo_out = np.empty((n_tickers, self.lookback, c_exo), dtype=np.float32)
        y_out = np.zeros((n_tickers, self.horizon), dtype=np.float32)
        mu_out = np.zeros(n_tickers, dtype=np.float32)
        sigma_out = np.ones(n_tickers, dtype=np.float32)
        gjr_cum_out = np.empty((n_tickers, self.horizon), dtype=np.float32)
        regime_stats_out = np.empty((n_tickers, 4), dtype=np.float32)

        tradable = self.is_tradable_panel[t_origin].copy()
        h_sqrt = np.sqrt(np.arange(1, self.horizon + 1, dtype=np.float64))

        for k in range(n_tickers):
            raw_endo = self.endo_panel[start_idx:end_idx, k, :]  # [L, d_endo]
            raw_exo = self.exo_panel[start_idx:end_idx, k, :]  # [L, C_exo]
            if not np.isfinite(raw_endo).all():
                raw_endo = np.nan_to_num(raw_endo, nan=0.0, posinf=0.0, neginf=0.0)
            if not np.isfinite(raw_exo).all():
                raw_exo = np.nan_to_num(raw_exo, nan=0.0, posinf=0.0, neginf=0.0)

            sigma_train_k = (
                float(self.sigma_train_per_ticker[k])
                if self.sigma_train_per_ticker is not None
                else None
            )
            vol_mode = self.revin_vol_mode
            if vol_mode == "gjr_garch_frozen" and self.anchor_panel is not None:
                sigma = max(
                    float(self.anchor_panel.anchor_gjr_sigma[t_origin, k, 0]),
                    self.std_floor,
                )
                sigma_prev = (
                    max(
                        float(self.anchor_panel.anchor_gjr_sigma[t_origin - 1, k, 0]),
                        self.std_floor,
                    )
                    if t_origin > 0
                    else sigma
                )
                gjr_cum = np.maximum(
                    np.asarray(self.anchor_panel.anchor_gjr_sigma[t_origin, k], dtype=np.float32),
                    np.float32(self.std_floor),
                )
                sigma_train_ref = (
                    sigma_train_k
                    if sigma_train_k is not None
                    else max(
                        float(self.anchor_panel.sigma_train_per_ticker[k]),
                        self.std_floor,
                    )
                )
                reg_stats = build_regime_stats(
                    sigma_t=sigma,
                    sigma_prev=sigma_prev,
                    sigma_train=sigma_train_ref,
                    last_ret=float(raw_endo[-1, self.endo_ret_idx]),
                )
                endo_norm, mu = normalize_endo_with_sigma(
                    raw_endo,
                    endo_ret_idx=self.endo_ret_idx,
                    sigma=sigma,
                    zero_drift_denorm=self.zero_drift_denorm,
                )
                exo_pass = np.array(raw_exo, dtype=np.float32, copy=True)
            elif vol_mode in ("ewma_full", "pdv_asym"):
                assert self.causal_vol_panel is not None
                sigma = float(self.causal_vol_panel[t_origin, k])
                sigma_prev = float(self.causal_vol_panel[max(t_origin - 1, 0), k])
                endo_norm, mu = normalize_endo_with_sigma(
                    raw_endo,
                    endo_ret_idx=self.endo_ret_idx,
                    sigma=sigma,
                    zero_drift_denorm=self.zero_drift_denorm,
                )
                exo_pass = np.array(raw_exo, dtype=np.float32, copy=True)
                gjr_cum = (sigma * h_sqrt).astype(np.float32)
                reg_stats = build_regime_stats(
                    sigma_t=sigma,
                    sigma_prev=sigma_prev,
                    sigma_train=sigma_train_k if sigma_train_k is not None else sigma,
                    last_ret=float(raw_endo[-1, self.endo_ret_idx]),
                )
            elif vol_mode in ("window_std", "ewma"):
                revin_mode: Literal["window_std", "ewma"] = vol_mode
                endo_norm, exo_pass, mu, sigma = selective_revin_stage1(
                    raw_endo,
                    raw_exo,
                    endo_ret_idx=self.endo_ret_idx,
                    std_floor=self.std_floor,
                    vol_mode=revin_mode,
                    ewma_span=self.revin_ewma_span,
                    zero_drift_denorm=self.zero_drift_denorm,
                )
                if raw_endo.shape[0] == 1:
                    sigma_prev = sigma
                else:
                    _, _, _, sigma_prev = selective_revin_stage1(
                        raw_endo[:-1],
                        raw_exo[:-1],
                        endo_ret_idx=self.endo_ret_idx,
                        std_floor=self.std_floor,
                        vol_mode=revin_mode,
                        ewma_span=self.revin_ewma_span,
                        zero_drift_denorm=self.zero_drift_denorm,
                    )
                gjr_cum = (sigma * h_sqrt).astype(np.float32)
                reg_stats = build_regime_stats(
                    sigma_t=sigma,
                    sigma_prev=sigma_prev,
                    sigma_train=sigma_train_k if sigma_train_k is not None else sigma,
                    last_ret=float(raw_endo[-1, self.endo_ret_idx]),
                )
            else:
                ret_k = np.asarray(raw_endo[:, self.endo_ret_idx], dtype=np.float64)
                sigma, _, gjr_cum, reg_stats = compute_gjr_ewma_window_stats(
                    ret_k,
                    horizon=self.horizon,
                    sigma_train=sigma_train_k,
                    gjr_params=self.gjr_params,
                    std_floor=self.std_floor,
                )
                endo_norm, mu = normalize_endo_with_sigma(
                    raw_endo,
                    endo_ret_idx=self.endo_ret_idx,
                    sigma=sigma,
                    zero_drift_denorm=self.zero_drift_denorm,
                )
                exo_pass = np.array(raw_exo, dtype=np.float32, copy=True)

            x_endo_out[k] = endo_norm
            x_exo_out[k] = exo_pass
            mu_out[k] = mu
            sigma_out[k] = sigma
            gjr_cum_out[k] = gjr_cum
            regime_stats_out[k] = reg_stats

            p0 = self.close_panel[t_origin, k]
            p_fut = self.close_panel[end_idx : end_idx + self.horizon, k]
            valid_future = bool(
                np.isfinite(p0) and p0 > 0.0 and np.isfinite(p_fut).all() and (p_fut > 0.0).all()
            )
            if valid_future:
                y_out[k] = np.log(p_fut / p0).astype(np.float32)
            else:
                y_out[k] = 0.0
                tradable[k] = False

        assert x_endo_out.shape == (n_tickers, self.lookback, d_endo)
        assert x_exo_out.shape == (n_tickers, self.lookback, c_exo)
        assert y_out.shape == (n_tickers, self.horizon)
        assert mu_out.shape == (n_tickers,)
        assert sigma_out.shape == (n_tickers,)
        assert gjr_cum_out.shape == (n_tickers, self.horizon)
        assert regime_stats_out.shape == (n_tickers, 4)
        assert tradable.shape == (n_tickers,)

        har_out = np.ascontiguousarray(self.har_features_panel[t_origin], dtype=np.float32)
        if self.anchor_panel is not None:
            anchor_mu_out = np.ascontiguousarray(
                self.anchor_panel.anchor_mu[t_origin], dtype=np.float32
            )
            anchor_sigma_out = np.ascontiguousarray(
                self.anchor_panel.anchor_sigma[t_origin], dtype=np.float32
            )
            anchor_gjr_sigma_out = np.ascontiguousarray(
                self.anchor_panel.anchor_gjr_sigma[t_origin], dtype=np.float32
            )
            anchor_u_out = np.ascontiguousarray(self.anchor_panel.anchor_u_init, dtype=np.float32)
            anchor_v_out = np.ascontiguousarray(self.anchor_panel.anchor_v_init, dtype=np.float32)
        else:
            h_steps = np.arange(1, self.horizon + 1, dtype=np.float32)[None, :]
            anchor_mu_out = np.ascontiguousarray(mu_out[:, None] * h_steps, dtype=np.float32)
            anchor_sigma_out = np.ascontiguousarray(gjr_cum_out, dtype=np.float32)
            anchor_gjr_sigma_out = np.ascontiguousarray(gjr_cum_out, dtype=np.float32)
            anchor_u_out = np.zeros(n_tickers, dtype=np.float32)
            anchor_v_out = np.zeros(n_tickers, dtype=np.float32)

        if self.anchor_panel is not None and self.anchor_panel.anchor_gjr_mu is not None:
            anchor_gjr_mu_out = np.ascontiguousarray(
                self.anchor_panel.anchor_gjr_mu[t_origin], dtype=np.float32
            )
        else:
            anchor_gjr_mu_out = anchor_mu_out

        if self.anchor_panel is not None and self.anchor_panel.anchor_z_q is not None:
            anchor_z_q_out = np.ascontiguousarray(self.anchor_panel.anchor_z_q, dtype=np.float32)
        else:
            anchor_z_q_out = np.broadcast_to(
                self._default_z_q[None, :], (n_tickers, len(self.quantiles))
            ).copy()

        out: dict[str, torch.Tensor] = {
            "x_endo": torch.from_numpy(x_endo_out),
            "x_exo": torch.from_numpy(x_exo_out),
            "y": torch.from_numpy(y_out),
            "revin_mu": torch.from_numpy(mu_out),
            "revin_sigma": torch.from_numpy(sigma_out),
            "gjr_cum_sigma": torch.from_numpy(gjr_cum_out),
            "regime_stats": torch.from_numpy(regime_stats_out),
            "har_features": torch.from_numpy(har_out),
            "anchor_mu": torch.from_numpy(anchor_mu_out),
            "anchor_sigma": torch.from_numpy(anchor_sigma_out),
            "anchor_gjr_mu": torch.from_numpy(anchor_gjr_mu_out),
            "anchor_gjr_sigma": torch.from_numpy(anchor_gjr_sigma_out),
            "anchor_z_q": torch.from_numpy(anchor_z_q_out),
            "anchor_u_init": torch.from_numpy(anchor_u_out),
            "anchor_v_init": torch.from_numpy(anchor_v_out),
            "is_tradable": torch.from_numpy(tradable),
            "date_idx": torch.tensor(end_idx, dtype=torch.int64),
        }
        if self.text_bag_mode == "dense" and self._has_text_bags:
            assert self.bag_embs_panel is not None
            assert self.bag_mask_panel is not None
            assert self.msg_count_panel is not None
            max_items = self.bag_embs_panel.shape[2]
            bag_embs_out = np.ascontiguousarray(
                np.swapaxes(self.bag_embs_panel[start_idx:end_idx], 0, 1),
                dtype=np.float32,
            )
            if not np.isfinite(bag_embs_out).all():
                bag_embs_out = np.nan_to_num(bag_embs_out, nan=0.0, posinf=0.0, neginf=0.0)
            bag_mask_out = np.ascontiguousarray(
                np.swapaxes(self.bag_mask_panel[start_idx:end_idx], 0, 1),
                dtype=bool,
            )
            msg_count_out = np.ascontiguousarray(
                np.swapaxes(self.msg_count_panel[start_idx:end_idx], 0, 1),
                dtype=np.int64,
            )
            assert bag_embs_out.shape[:3] == (n_tickers, self.lookback, max_items)
            assert bag_mask_out.shape == (n_tickers, self.lookback, max_items)
            assert msg_count_out.shape == (n_tickers, self.lookback)
            out["bag_embs"] = torch.from_numpy(bag_embs_out)
            out["bag_mask"] = torch.from_numpy(bag_mask_out)
            out["msg_count"] = torch.from_numpy(msg_count_out)

        return out
