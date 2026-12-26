"""Fast CPU direct multi-horizon quantile gradient boosting baselines (VolMacro & Multimodal).

Grounded in [Chernozhukov_2010_Noncrossing_correct.pdf | pp. 4-6 | Sec. 2] and
[Liu_2025_Path_Dependent_Realized_Volatility_HAR_PD.pdf | pp. 5-6 | Eqs. (5)-(6)].
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal, Self

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor  # type: ignore[import-untyped]

from src.models.quantile_losses import STAGE1_QUANTILES, _validate_quantiles

_lgb: Any
try:
    import lightgbm as _lgb  # type: ignore[import-untyped,no-redef]
except ImportError:  # pragma: no cover
    _lgb = None

TabularVariant = Literal["volmacro", "multimodal"]


class LightGBMQRBaseline:
    """Horizon-pooled quantile GBDT predicting standardized targets ``y_{t+h} / (sqrt(h) * sigma_EWMA)``."""

    def __init__(
        self, horizon: int = 10, quantiles: Sequence[float] = STAGE1_QUANTILES,
        variant: TabularVariant = "volmacro", text_pca_dim: int = 5, n_estimators: int = 400,
        learning_rate: float = 0.05, num_leaves: int = 31, min_child_samples: int = 20, seed: int = 42,
        early_stopping_rounds: int | None = 30,
    ) -> None:
        if horizon < 1 or text_pca_dim < 1 or n_estimators < 1 or num_leaves < 2 or min_child_samples < 1:
            raise ValueError("Invalid LightGBMQRBaseline integer hyperparameters")
        if early_stopping_rounds is not None and int(early_stopping_rounds) < 1:
            raise ValueError(f"early_stopping_rounds must be >= 1 when set, got {early_stopping_rounds}")
        if learning_rate <= 0.0 or variant not in ("volmacro", "multimodal"):
            raise ValueError(f"Invalid learning_rate={learning_rate} or variant={variant!r}")
        self.horizon, self.text_pca_dim = int(horizon), int(text_pca_dim)
        self.quantiles = _validate_quantiles(quantiles)
        self.n_quantiles, self.variant = len(self.quantiles), variant
        self.n_estimators, self.learning_rate = int(n_estimators), float(learning_rate)
        self.num_leaves, self.min_child_samples, self.seed = int(num_leaves), int(min_child_samples), int(seed)
        self.early_stopping_rounds: int | None = int(early_stopping_rounds) if early_stopping_rounds is not None else None
        self._models_: list[Any] = []
        self._best_iterations_: list[int] = []
        self._pca_mean_: np.ndarray | None = None
        self._pca_components_: np.ndarray | None = None
        self._n_base_features_: int | None = None

    def _fit_transform_multimodal(self, n_rows: int, text_arr: np.ndarray | None, news_feats: np.ndarray | None, *, fit_pca: bool) -> np.ndarray:
        if news_feats is None:
            nf = np.zeros((n_rows, 4), dtype=np.float64)
            if text_arr is not None:
                t_tmp = np.nan_to_num(np.asarray(text_arr, dtype=np.float64).reshape(n_rows, -1), nan=0.0, posinf=0.0, neginf=0.0)
                norms = np.clip(np.linalg.norm(t_tmp, axis=1), 0.0, 50.0)
                nf[:, 1], nf[:, 3] = (norms > 1e-8).astype(np.float64), norms
        else:
            nf = np.nan_to_num(np.asarray(news_feats, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            if nf.shape != (n_rows, 4):
                raise ValueError(f"Expected news_feats shape {(n_rows, 4)}, got {nf.shape}")
        if text_arr is None:
            if fit_pca:
                self._pca_mean_, self._pca_components_ = None, None
            return np.concatenate([nf, np.zeros((n_rows, self.text_pca_dim), dtype=np.float64)], axis=1)

        t_clean = np.nan_to_num(np.asarray(text_arr, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if t_clean.ndim != 2 or t_clean.shape[0] != n_rows:
            raise ValueError(f"Expected 2D text array [M={n_rows}, D], got {t_clean.shape}")
        active_mask = nf[:, 1] > 0.5  # strictly non-empty news slots (mc > 0)
        if fit_pca:
            if bool(np.any(active_mask)):
                t_active = t_clean[active_mask]
                mean_tr = np.mean(t_active, axis=0)
                centered = t_active - mean_tr[None, :]
                comps = np.zeros((t_clean.shape[1], self.text_pca_dim), dtype=np.float64)
                if float(np.max(np.abs(centered))) > 1e-12:
                    _, _, vt = np.linalg.svd(centered, full_matrices=False)
                    k_eff = min(self.text_pca_dim, int(vt.shape[0]))
                    v_top = vt[:k_eff].copy()
                    signs = np.where(v_top[np.arange(k_eff), np.argmax(np.abs(v_top), axis=1)] < 0.0, -1.0, 1.0)
                    comps[:, :k_eff] = (v_top * signs[:, None]).T
                self._pca_mean_, self._pca_components_ = mean_tr, comps
            else:
                self._pca_mean_, self._pca_components_ = None, None
        proj = np.zeros((n_rows, self.text_pca_dim), dtype=np.float64)
        if self._pca_mean_ is not None and self._pca_components_ is not None:
            if t_clean.shape[1] != self._pca_components_.shape[0]:
                raise ValueError(f"Expected text dim {self._pca_components_.shape[0]}, got {t_clean.shape[1]}")
            if bool(np.any(active_mask)):
                proj[active_mask] = (t_clean[active_mask] - self._pca_mean_[None, :]) @ self._pca_components_
        return np.concatenate([np.clip(nf, -20.0, 50.0), np.clip(proj, -50.0, 50.0)], axis=1)

    def _build_pooled_design(self, base_x: np.ndarray) -> np.ndarray:
        h_idx = np.arange(1, self.horizon + 1, dtype=np.float64)
        h_f = np.column_stack([h_idx / float(self.horizon), np.sqrt(h_idx / float(self.horizon)), (h_idx == 1.0).astype(np.float64)])
        out = np.concatenate([np.repeat(base_x, self.horizon, axis=0), np.tile(h_f, (base_x.shape[0], 1))], axis=1)
        assert out.shape == (base_x.shape[0] * self.horizon, base_x.shape[1] + 3)
        return out

    def fit(
        self, x_train: np.ndarray, y_std_train: np.ndarray, *,
        text_train: np.ndarray | None = None, news_feats_train: np.ndarray | None = None,
        x_val: np.ndarray | None = None, y_std_val: np.ndarray | None = None,
        text_val: np.ndarray | None = None, news_feats_val: np.ndarray | None = None,
    ) -> Self:
        x_num = np.nan_to_num(np.asarray(x_train, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if x_num.ndim != 2 or x_num.shape[0] < 1:
            raise ValueError(f"Expected 2D non-empty x_train [M, D], got {x_num.shape}")
        m_rows, y_arr = int(x_num.shape[0]), np.asarray(y_std_train, dtype=np.float64)
        y_arr = y_arr[:, None] if (y_arr.ndim == 1 and self.horizon == 1) else y_arr
        if y_arr.shape != (m_rows, self.horizon) or not np.isfinite(y_arr).all():
            raise ValueError(f"Expected finite y_std_train shape {(m_rows, self.horizon)}, got {y_arr.shape}")
        if (x_val is None) != (y_std_val is None):
            raise ValueError("x_val and y_std_val must be provided together or both omitted")

        base = np.concatenate([x_num, self._fit_transform_multimodal(m_rows, text_train, news_feats_train, fit_pca=True)], axis=1) if self.variant == "multimodal" else x_num
        self._n_base_features_ = int(base.shape[1])
        x_pool, y_pool = self._build_pooled_design(base), np.clip(y_arr.reshape(-1), -25.0, 25.0)

        x_pool_val: np.ndarray | None = None
        y_pool_val: np.ndarray | None = None
        if x_val is not None and y_std_val is not None:
            xv_num = np.nan_to_num(np.asarray(x_val, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            if xv_num.ndim != 2 or xv_num.shape[0] < 1:
                raise ValueError(f"Expected 2D non-empty x_val [M_val, D], got {xv_num.shape}")
            mv_rows, yv_arr = int(xv_num.shape[0]), np.asarray(y_std_val, dtype=np.float64)
            yv_arr = yv_arr[:, None] if (yv_arr.ndim == 1 and self.horizon == 1) else yv_arr
            if yv_arr.shape != (mv_rows, self.horizon) or not np.isfinite(yv_arr).all():
                raise ValueError(f"Expected finite y_std_val shape {(mv_rows, self.horizon)}, got {yv_arr.shape}")
            base_v = np.concatenate([xv_num, self._fit_transform_multimodal(mv_rows, text_val, news_feats_val, fit_pca=False)], axis=1) if self.variant == "multimodal" else xv_num
            if base_v.shape[1] != self._n_base_features_:
                raise ValueError(f"Expected {self._n_base_features_} validation base features, got {base_v.shape[1]}")
            x_pool_val, y_pool_val = self._build_pooled_design(base_v), np.clip(yv_arr.reshape(-1), -25.0, 25.0)

        eff_mc = min(self.min_child_samples, max(2, int(x_pool.shape[0]) // 4))
        use_es = _lgb is not None and self.early_stopping_rounds is not None and x_pool_val is not None and y_pool_val is not None
        models: list[Any] = []
        best_iters: list[int] = []
        for qi, tau in enumerate(self.quantiles):
            est: Any = (
                _lgb.LGBMRegressor(objective="quantile", alpha=float(tau), n_estimators=self.n_estimators, learning_rate=self.learning_rate, num_leaves=self.num_leaves, min_child_samples=eff_mc, random_state=self.seed + qi, n_jobs=1, verbose=-1)
                if _lgb is not None else
                HistGradientBoostingRegressor(loss="quantile", quantile=float(tau), max_iter=self.n_estimators, learning_rate=self.learning_rate, max_leaf_nodes=max(self.num_leaves, 2), min_samples_leaf=eff_mc, random_state=self.seed + qi)
            )
            if use_es:
                assert x_pool_val is not None and y_pool_val is not None and self.early_stopping_rounds is not None
                est.fit(
                    x_pool, y_pool,
                    eval_set=[(x_pool_val, y_pool_val)],
                    callbacks=[_lgb.early_stopping(self.early_stopping_rounds, verbose=False)],
                )
                bi = int(getattr(est, "best_iteration_", 0) or self.n_estimators)
                best_iters.append(bi)
            else:
                est.fit(x_pool, y_pool)
                best_iters.append(self.n_estimators)
            models.append(est)
        self._models_ = models
        self._best_iterations_ = best_iters
        return self

    def predict(self, x_eval: np.ndarray, sigma_ewma_eval: np.ndarray, *, text_eval: np.ndarray | None = None, news_feats_eval: np.ndarray | None = None) -> np.ndarray:
        if not self._models_ or self._n_base_features_ is None:
            raise RuntimeError("LightGBMQRBaseline must be fitted before predict()")
        x_num = np.nan_to_num(np.asarray(x_eval, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if x_num.ndim != 2 or x_num.shape[0] < 1:
            raise ValueError(f"Expected 2D non-empty x_eval [M, D], got {x_num.shape}")
        m_rows, sig = int(x_num.shape[0]), np.asarray(sigma_ewma_eval, dtype=np.float64).reshape(-1)
        if sig.shape != (m_rows,) or not np.isfinite(sig).all():
            raise ValueError(f"Expected finite 1D sigma_ewma_eval of length {m_rows}, got {sigma_ewma_eval.shape}")

        base = np.concatenate([x_num, self._fit_transform_multimodal(m_rows, text_eval, news_feats_eval, fit_pca=False)], axis=1) if self.variant == "multimodal" else x_num
        if base.shape[1] != self._n_base_features_:
            raise ValueError(f"Expected {self._n_base_features_} base features, got {base.shape[1]}")
        x_pool = self._build_pooled_design(base)
        q_std = np.column_stack([np.asarray(m.predict(x_pool), dtype=np.float64) for m in self._models_]).reshape(m_rows, self.horizon, self.n_quantiles)
        scale = np.maximum(sig, 1e-6)[:, None, None] * np.sqrt(np.arange(1, self.horizon + 1, dtype=np.float64))[None, :, None]
        q_hat = np.sort(np.nan_to_num(q_std * scale, nan=0.0, posinf=0.0, neginf=0.0), axis=-1)  # [M, H, Q]
        assert q_hat.shape == (m_rows, self.horizon, self.n_quantiles) and np.isfinite(q_hat).all()
        return q_hat


def build_causal_volmacro_features(endo_panel: np.ndarray, exo_scaled: np.ndarray, indices: np.ndarray, lookback: int) -> np.ndarray:
    """Build causal ``[T_idx, N, 9 + d_exo]`` tabular summaries strictly from ``<= end_idx - 1``."""
    t_len, n_tickers, d_endo, d_exo = int(indices.shape[0]), int(endo_panel.shape[1]), int(endo_panel.shape[2]), int(exo_scaled.shape[2])
    out = np.empty((t_len, n_tickers, 9 + d_exo), dtype=np.float64)
    w5, w21 = min(int(lookback), 5), min(int(lookback), 21)
    for i, raw_end in enumerate(indices):
        end_idx = int(raw_end)
        we = np.nan_to_num(endo_panel[end_idx - lookback : end_idx], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
        xt = np.nan_to_num(exo_scaled[end_idx - 1], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
        r = we[:, :, 0]
        pk = we[:, :, 1] if d_endo >= 2 else np.abs(r)
        gk = we[:, :, 2] if d_endo >= 3 else pk
        endo_s = np.column_stack([r[-1], np.sum(r[-w5:], axis=0), np.sum(r[-w21:], axis=0), np.std(r[-w5:], axis=0), np.std(r[-w21:], axis=0), pk[-1], np.mean(pk[-w5:], axis=0), np.mean(pk[-w21:], axis=0), np.mean(gk[-w21:], axis=0)])
        out[i] = np.concatenate([endo_s, xt], axis=1)
    return out


def extract_causal_daily_text_and_news_panel(text_cache: Mapping[str, Any] | np.ndarray | None, n_dates: int, n_tickers: int) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Extract causal daily mean bag embeddings ``[T, N, D]`` and 4D news features ``[T, N, 4]``."""
    if text_cache is None:
        return None, None
    tc: Mapping[str, Any] = {"bag_embs": text_cache} if isinstance(text_cache, np.ndarray) else text_cache
    embs = np.mean(e5, axis=3) if (e5 := np.asarray(tc["bag_embs"], dtype=np.float32)).ndim == 5 else e5
    if embs.ndim == 4:
        mask = np.asarray(tc.get("bag_mask", np.ones(embs.shape[:3], dtype=bool)), dtype=bool)
        daily_emb = np.where(mask[..., None], embs, 0.0).sum(axis=2) / np.maximum(mask.sum(axis=2, keepdims=True), 1).astype(np.float32)
    elif embs.ndim == 3:
        daily_emb = embs
    else:
        raise ValueError(f"Unsupported bag_embs shape {embs.shape}")
    if daily_emb.shape[:2] != (n_dates, n_tickers):
        raise ValueError(f"Text cache leading shape {daily_emb.shape[:2]} != {(n_dates, n_tickers)}")
    daily_clean = np.nan_to_num(daily_emb.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    raw_mc = tc.get("msg_count")
    mc = np.maximum(np.asarray(raw_mc, dtype=np.float64), 0.0) if raw_mc is not None else (np.linalg.norm(daily_clean, axis=-1) > 1e-8).astype(np.float64)
    ln_mc = np.log1p(mc)
    rec_5d = np.lib.stride_tricks.sliding_window_view(np.pad(ln_mc, ((4, 0), (0, 0)), mode="edge"), 5, axis=0).mean(axis=-1)
    news_4d = np.stack([ln_mc, (mc > 0.0).astype(np.float64), rec_5d, np.clip(np.linalg.norm(daily_clean, axis=-1), 0.0, 50.0)], axis=-1)
    return daily_clean, news_4d


__all__ = ["LightGBMQRBaseline", "TabularVariant", "build_causal_volmacro_features", "extract_causal_daily_text_and_news_panel"]
