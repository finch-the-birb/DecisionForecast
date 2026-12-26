"""FNSPID descriptive statistics, survivorship sensitivity audit, and Stage 1 model complexity CLI."""

from __future__ import annotations

import argparse, json, os, time  # isort: skip
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import torch
from hydra.core.global_hydra import GlobalHydra

from src.data import paths as s1p, stage1_cache as s1c, walk_forward as s1w  # isort: skip
from src.training import builder as s1b, evaluator as s1e  # isort: skip

_CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
_SKIP_TICKERS: frozenset[str] = s1c.NON_EQUITY_ETF_ETN_TICKERS | frozenset({"SPY", "VIX", "^VIX"})


def _pct_summary(vals: np.ndarray) -> dict[str, float]:
    if vals.size == 0:
        return {"median": 0.0, "iqr": 0.0, "p95": 0.0, "p25": 0.0, "p75": 0.0, "mean": 0.0}
    p25, med, p75, p95 = (float(x) for x in np.percentile(vals, [25.0, 50.0, 75.0, 95.0]))
    return {"median": med, "iqr": p75 - p25, "p95": p95, "p25": p25, "p75": p75, "mean": float(np.mean(vals))}


def audit_fnspid_descriptive_stats(panel_cache: Mapping[str, Any], text_bag_cache: Mapping[str, Any] | None = None, *, sector_map: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Compute zero-news rates [data/fnspid.pdf | pp. 3-5 | Sec. 3], article count quantiles, and sectors."""
    bag_src = text_bag_cache if text_bag_cache is not None else panel_cache
    if (dates_raw := panel_cache.get("calendar", panel_cache.get("dates", bag_src.get("calendar", bag_src.get("dates"))))) is None:
        raise KeyError("panel_cache must provide 'calendar' or 'dates'")
    cal = pd.DatetimeIndex(pd.to_datetime(dates_raw)).normalize()
    tickers = [str(t) for t in np.asarray(t_raw).tolist()] if (t_raw := panel_cache.get("tickers", bag_src.get("tickers"))) is not None else []
    n_k = max(len(tickers), 1)
    if "msg_count" in bag_src or "raw_msg_count" in bag_src:
        mc = np.asarray(bag_src["msg_count" if "msg_count" in bag_src else "raw_msg_count"], dtype=np.float64)
    else:
        mc = np.asarray(bag_src["bag_mask"], dtype=bool).sum(axis=-1, dtype=np.float64) if "bag_mask" in bag_src else (np.diff(np.asarray(bag_src["bag_offsets"], dtype=np.int64)).reshape(len(cal), n_k).astype(np.float64) if "bag_offsets" in bag_src else np.zeros((len(cal), n_k), dtype=np.float64))
    valid = np.asarray(vm_raw, dtype=bool) if (vm_raw := panel_cache.get("valid_mask", panel_cache.get("is_tradable_panel"))) is not None else np.ones_like(mc, dtype=bool)
    assert mc.ndim == 2 and mc.shape[0] == len(cal) and valid.shape == mc.shape  # [T, K]
    all_v = mc[valid]
    all_dist, act_dist = _pct_summary(all_v), _pct_summary(all_v[all_v > 0.0])
    try:
        fold_rows = {f"fold_{fw.fold.fold_id}_{fw.fold.test_start.year}": fw.test_end_idx for fw in s1w.stage1_walk_forward_splits(cal, horizon=10, lookback=60, folds=s1w.DEFAULT_FOLDS)}
    except ValueError:
        fold_rows = {f"fold_{fid}_{yr}": np.flatnonzero(cal.year == yr) for fid, yr in ((1, 2021), (2, 2022), (3, 2023))}
    per_fold = {fk: {"zero_news_rate": (float(np.mean(fv == 0.0)) if (fv := (mc[r_idx][valid[r_idx]] if r_idx.size > 0 else np.zeros(0, dtype=np.float64))).size > 0 else 0.0), "n_valid_cells": int(fv.size), **_pct_summary(fv)} for fk, r_idx in fold_rows.items()}
    fold_zero = {fk: float(pf["zero_news_rate"]) for fk, pf in per_fold.items()}
    smap = sector_map if sector_map is not None else (panel_cache["sector_map"] if isinstance(panel_cache.get("sector_map"), Mapping) else (dict(zip(tickers, (str(s) for s in panel_cache["sectors"]), strict=False)) if ("sectors" in panel_cache and tickers) else None))
    sec_counts = dict(sorted((Counter(str(smap.get(t, smap.get(t.upper(), "Unknown"))) for t in tickers) if (smap is not None and tickers) else Counter[str]()).items(), key=lambda kv: (-kv[1], kv[0])))
    return {"n_dates": int(mc.shape[0]), "n_tickers": int(mc.shape[1]), "n_valid_cells": int(all_v.size), "zero_news_rate_overall": float(np.mean(all_v == 0.0)) if all_v.size > 0 else 0.0, "zero_news_rate_by_fold": fold_zero, "per_fold": per_fold, "daily_articles_all": all_dist, "daily_articles_active": act_dist, "median": all_dist["median"], "iqr": all_dist["iqr"], "p95": all_dist["p95"], "sector_counts": sec_counts, "sector_shares": ({k: float(v / len(tickers)) for k, v in sec_counts.items()} if sec_counts and tickers else {})}


def _stream_ticker_bars(path: Path, s_ts: pd.Timestamp, e_ts: pd.Timestamp, c_ts: pd.Timestamp) -> tuple[pd.Timestamp, pd.DatetimeIndex, float] | None:
    try:
        df = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path, usecols=lambda c: str(c).strip().lower() in {"date", "close", "volume"})
    except (OSError, ValueError, KeyError, pd.errors.EmptyDataError, pd.errors.ParserError):
        return None
    if not {"date", "close", "volume"}.issubset(cmap := {str(c).strip().lower(): str(c) for c in df.columns}):
        return None
    dts = pd.DatetimeIndex(pd.to_datetime(df[cmap["date"]], utc=True, errors="coerce")).tz_convert(None).normalize()
    cl, vl = pd.to_numeric(df[cmap["close"]], errors="coerce").to_numpy(dtype=np.float64), pd.to_numeric(df[cmap["volume"]], errors="coerce").to_numpy(dtype=np.float64)
    if not np.any(ok := ~dts.isna() & np.isfinite(cl) & (cl > 0.0) & np.isfinite(vl) & (vl >= 0.0)):
        return None
    sub = pd.DataFrame({"c": cl[ok], "v": vl[ok]}, index=dts[ok]).sort_index().loc[lambda d: ~d.index.duplicated(keep="last")]
    tr = ((idx := pd.DatetimeIndex(sub.index)) >= s_ts) & (idx <= min(e_ts, c_ts))
    return idx[0], idx[(idx >= s_ts) & (idx <= e_ts)], (float(np.median(sub["c"].to_numpy()[tr] * sub["v"].to_numpy()[tr])) if np.any(tr) else 0.0)


def audit_survivorship_sensitivity(prices_dir: Path, *, top_k: int = 300, min_valid_ratio: float = 0.98, train_cutoff: str = "2019-12-31", start_date: str = "2015-01-01", end_date: str = "2023-12-31", oos_losses: np.ndarray | None = None, ticker_order: Sequence[str] | None = None, delist_dates: Mapping[str, int] | None = None) -> dict[str, Any]:
    """Audit causal Fold-1 point-in-time top-K universe vs 2015-2023 survivor universe and OOS loss delta."""
    root, s_ts, e_ts, c_ts = Path(prices_dir), pd.Timestamp(start_date).normalize(), pd.Timestamp(end_date).normalize(), pd.Timestamp(train_cutoff).normalize()
    spy_cal = next((sp[1] for sp_p in (root / "SPY.csv", root / "spy.csv", root / "SPY.parquet") if sp_p.is_file() and (sp := _stream_ticker_bars(sp_p, s_ts, e_ts, c_ts)) is not None and len(sp[1]) > 0), None)
    seen, recs, raw_candidates = set(), {}, 0
    for p in sorted([*root.glob("*.csv"), *root.glob("*.parquet")]):
        if (sym := p.stem.strip().upper()) and sym not in seen and sym not in _SKIP_TICKERS:
            seen.add(sym)
            raw_candidates += 1
            if (parsed := _stream_ticker_bars(p, s_ts, e_ts, c_ts)) is not None and len(parsed[1]) > 0:
                recs[sym] = parsed
    cal = spy_cal if spy_cal is not None else pd.DatetimeIndex(sorted({ts for _, w_idx, _ in recs.values() for ts in w_idx}))
    pre_cal, post_cal = cal[cal <= c_ts], (cal[cal >= pd.Timestamp("2021-01-01")] if np.any(cal >= pd.Timestamp("2021-01-01")) else cal[cal > c_ts])
    pit_cands, surv_cands, bad_post, inferred_delist = [], [], set(), {}
    for sym, (first_ts, w_idx, dvol) in recs.items():
        if len(cal) == 0 or first_ts > cal[0] or len(pre_cal) == 0 or dvol <= 0.0 or float(np.mean(pre_cal.isin(w_idx))) < float(min_valid_ratio):
            continue
        v_pos, p_pos = np.flatnonzero(on_cal := cal.isin(w_idx)), np.flatnonzero(on_post := post_cal.isin(w_idx))
        gap, post_r = ((len(cal) - 1 - int(v_pos[-1])) if v_pos.size > 0 else len(cal)), (float(np.mean(on_post)) if len(post_cal) > 0 else float(np.mean(on_cal)))
        inferred_delist[sym] = (int(p_pos[-1]) + 1) if p_pos.size > 0 else 0
        pit_cands.append((sym, dvol))
        if post_r < float(min_valid_ratio) or gap > 20:
            bad_post.add(sym)
        elif float(np.mean(on_cal)) >= float(min_valid_ratio):
            surv_cands.append((sym, dvol))
    pit_top, surv_top = [s for s, _ in sorted(pit_cands, key=lambda it: (-it[1], it[0]))[: int(top_k)]], [s for s, _ in sorted(surv_cands, key=lambda it: (-it[1], it[0]))[: int(top_k)]]
    delisted = [s for s in pit_top if s in bad_post]
    surv_loss = pit_loss = abs_delta = None
    if oos_losses is not None:
        losses = np.asarray(oos_losses, dtype=np.float64)
        assert losses.ndim == 2  # [T, K]
        order = [str(t).strip().upper() for t in ticker_order] if ticker_order is not None else pit_top[: losses.shape[1]]
        dmap = {str(k).strip().upper(): int(v) for k, v in delist_dates.items()} if delist_dates else {s: inferred_delist[s] for s in delisted}
        s_mask = np.isfinite(losses) & np.asarray([sym not in (set(dmap) | set(delisted)) for sym in order[: losses.shape[1]]], dtype=bool)[np.newaxis, :]
        cuts = np.asarray([max(0, dmap.get(sym, losses.shape[0])) for sym in order[: losses.shape[1]]], dtype=np.int64)[np.newaxis, :]
        p_mask = np.isfinite(losses) & (np.arange(losses.shape[0], dtype=np.int64)[:, np.newaxis] < cuts)
        surv_loss, pit_loss = (float(np.mean(losses[s_mask])) if np.any(s_mask) else float("nan")), (float(np.mean(losses[p_mask])) if np.any(p_mask) else float("nan"))
        abs_delta = float(abs(pit_loss - surv_loss))
    return {"raw_candidates": raw_candidates, "valid_pre_cutoff": len(pit_cands), "valid_2015_2023": len(surv_cands), "point_in_time_top_k": pit_top, "survivor_2015_2023_top_k": surv_top, "delisted_or_halted_2021_2023": delisted, "n_point_in_time_top_k": len(pit_top), "n_survivor_2015_2023_top_k": len(surv_top), "n_delisted_or_halted_2021_2023": len(delisted), "survivor_mean_loss": surv_loss, "point_in_time_masked_mean_loss": pit_loss, "abs_delta": abs_delta}


def benchmark_stage1_models(*, backbones: Sequence[str] = ("dlinear", "patchtst", "timemixer", "timexer", "itransformer"), fusions: Sequence[str] = ("none", "timemmd", "msgca"), batch_size: int = 2) -> list[dict[str, Any]]:
    """Benchmark trainable parameter counts and 1-batch CPU train/infer step latency across Stage 1 grid."""
    dev, bs, k_a, gen = torch.device("cpu"), max(1, int(batch_size)), 2, torch.Generator().manual_seed(42)
    GlobalHydra.instance().clear()
    rows: list[dict[str, Any]] = []
    with hydra.initialize_config_dir(version_base=None, config_dir=str(_CONFIG_DIR)):
        for bb in backbones:
            for fus in fusions:
                cfg = hydra.compose(config_name="config", overrides=[f"backbone={bb}", f"fusion={fus}"])
                L, H, d_en, d_ex, r_dim, n_q = int(cfg.data.lookback_T), int(cfg.data.horizon), int(cfg.data.d_endo), int(cfg.data.d_exo), int(cfg.embedding.raw_dim), len(s1b.resolve_cfg_quantiles(cfg))
                gjr = (sig := 0.015 + 0.005 * torch.rand((bs, k_a), generator=gen)).unsqueeze(-1) * torch.arange(1, H + 1, dtype=torch.float32).sqrt()
                mf = (bmask := ((torch.arange(k_a).view(1, k_a, 1, 1) >= k_a - 1) & (torch.arange(L).view(1, 1, L, 1) >= L - 2)).expand(bs, k_a, L, 2).clone()).float()
                batch = {"x_endo": torch.randn((bs, k_a, L, d_en), generator=gen), "x_exo": torch.randn((bs, k_a, L, d_ex), generator=gen), "y": gjr * 0.5 * torch.randn((bs, k_a, H), generator=gen), "revin_mu": torch.zeros((bs, k_a)), "revin_sigma": sig, "gjr_cum_sigma": gjr, "is_tradable": torch.ones((bs, k_a), dtype=torch.bool), "bag_embs": torch.randn((bs, k_a, L, 2, r_dim), generator=gen) * mf.unsqueeze(-1), "bag_mask": bmask, "msg_count": mf.sum(dim=-1), "bag_age_hours": 4.0 * mf, "bag_is_offhours": mf}
                model, crit = s1b.build_stage1_forecaster(cfg).to(dev), s1b.build_stage1_loss(cfg).to(dev)
                pg = model.parameter_groups()
                bb_p, tf_p, hs_p = sum(p.numel() for p in pg["backbone"]), sum(p.numel() for p in pg["text_fusion"]), sum(p.numel() for p in pg["head"]) + sum(p.numel() for p in pg["scale"])
                model.train()
                t0 = time.perf_counter()
                out, y_t, vm, sc, _ = s1e.forward_stage1_batch(model, batch, dev)
                loss, _ = crit(out.q_hat, y_t, valid_mask=vm, scale_sigma=sc)
                loss.backward()
                tr_ms = (time.perf_counter() - t0) * 1000.0
                model.eval()
                with torch.no_grad():
                    t1 = time.perf_counter()
                    out_e = s1e.forward_stage1_batch(model, batch, dev)[0]
                    inf_ms = (time.perf_counter() - t1) * 1000.0
                assert out_e.q_hat.shape == (bs, k_a, H, n_q) and bool(torch.isfinite(loss))  # [B, K, H, Q]
                rows.append({"backbone": str(bb), "fusion": str(fus), "total_params": bb_p + tf_p + hs_p, "backbone_params": bb_p, "text_fusion_params": tf_p, "head_scale_params": hs_p, "train_step_ms": round(tr_ms, 3), "infer_step_ms": round(inf_ms, 3)})
    return rows


def render_markdown_summary(payload: Mapping[str, Any]) -> str:
    """Render deterministic GitHub-Flavored Markdown tables from dataset & model audit payload."""
    lines = ["# FNSPID Dataset & Stage 1 Complexity Summary"]
    if isinstance(ds := payload.get("descriptive_stats"), Mapping):
        fz = ds.get("zero_news_rate_by_fold", {})
        lines += ["", "## Descriptive News Coverage", "| Scope | Zero-News Rate | Median | IQR | P95 |", "|---|---:|---:|---:|---:|", f"| Overall (`T={ds.get('n_dates', 0)}, K={ds.get('n_tickers', 0)}`) | {float(ds.get('zero_news_rate_overall', 0.0)):.4f} | {float(ds.get('median', 0.0)):.2f} | {float(ds.get('iqr', 0.0)):.2f} | {float(ds.get('p95', 0.0)):.2f} |"]
        lines += [f"| `{fk}` | {float(fz.get(fk, 0.0)):.4f} | {float(ds.get('per_fold', {}).get(fk, {}).get('median', 0.0)):.2f} | {float(ds.get('per_fold', {}).get(fk, {}).get('iqr', 0.0)):.2f} | {float(ds.get('per_fold', {}).get(fk, {}).get('p95', 0.0)):.2f} |" for fk in ("fold_1_2021", "fold_2_2022", "fold_3_2023")]
        if isinstance(sc := ds.get("sector_counts"), Mapping) and sc:
            lines += ["", "## Sector Composition", "| Sector | Count | Share |", "|---|---:|---:|", *[f"| {sec} | {cnt} | {float(ds.get('sector_shares', {}).get(sec, 0.0)):.4f} |" for sec, cnt in sc.items()]]
    if isinstance(sv := payload.get("survivorship"), Mapping):
        lines += ["", "## Survivorship Sensitivity Audit", "| Metric | Value |", "|---|---:|", f"| Raw Candidates | {sv.get('raw_candidates', 0)} |", f"| Valid Pre-Cutoff | {sv.get('valid_pre_cutoff', 0)} |", f"| Point-in-Time Top-K | {len(sv.get('point_in_time_top_k', []))} |", f"| Survivor 2015-2023 Top-K | {len(sv.get('survivor_2015_2023_top_k', []))} |", f"| Delisted/Halted 2021-2023 | {len(sv.get('delisted_or_halted_2021_2023', []))} |"]
        if sv.get("abs_delta") is not None:
            lines += [f"| Survivor Mean Loss | {float(sv['survivor_mean_loss']):.6f} |", f"| Point-in-Time Masked Mean Loss | {float(sv['point_in_time_masked_mean_loss']):.6f} |", f"| Abs Delta | {float(sv['abs_delta']):.6f} |"]
    if isinstance(bm := payload.get("model_benchmarks"), Sequence) and bm:
        lines += ["", "## Stage 1 Parameter & CPU Latency Benchmark", "| Backbone | Fusion | Total Params | Backbone | Text/Fusion | Head+Scale | Train (ms) | Infer (ms) |", "|---|---|---:|---:|---:|---:|---:|---:|"]
        lines += [f"| `{r['backbone']}` | `{r['fusion']}` | {r['total_params']} | {r['backbone_params']} | {r['text_fusion_params']} | {r['head_scale_params']} | {float(r['train_step_ms']):.2f} | {float(r['infer_step_ms']):.2f} |" for r in bm]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export FNSPID dataset transparency, survivorship, and complexity stats.")
    ap.add_argument("--data-root", type=Path, default=Path(os.environ.get("FNSPID_ROOT", "Data/FNSPID")))
    ap.add_argument("--ticker-set", default="paper_clean_300")
    ap.add_argument("--fold", type=int, default=3)
    ap.add_argument("--top-k", type=int, default=300)
    ap.add_argument("--oos-losses-npz", type=Path, default=None, help="Optional .npz containing oos_losses [T, K] (and optional ticker_order/tickers, delist_tickers/delist_idx).")
    ap.add_argument("--benchmark-models", action="store_true")
    ap.add_argument("--output-json", type=Path, default=None)
    ap.add_argument("--output-md", type=Path, default=None)
    args = ap.parse_args(list(argv) if argv is not None else None)
    oos_losses: np.ndarray | None = None
    ticker_order: list[str] | None = None
    delist_dates: dict[str, int] | None = None
    if args.oos_losses_npz is not None:
        if not args.oos_losses_npz.is_file():
            raise FileNotFoundError(f"OOS losses NPZ not found at {args.oos_losses_npz}")
        with np.load(args.oos_losses_npz, allow_pickle=False) as lnpz:
            l_key = "oos_losses" if "oos_losses" in lnpz.files else "losses"
            if l_key not in lnpz.files:
                raise KeyError(f"{args.oos_losses_npz} must contain 'oos_losses' or 'losses'; found {lnpz.files}")
            oos_losses = np.asarray(lnpz[l_key], dtype=np.float64)
            if "ticker_order" in lnpz.files:
                ticker_order = [str(t) for t in lnpz["ticker_order"].tolist()]
            elif "tickers" in lnpz.files:
                ticker_order = [str(t) for t in lnpz["tickers"].tolist()]
            if "delist_tickers" in lnpz.files and "delist_idx" in lnpz.files:
                delist_dates = {str(t): int(i) for t, i in zip(lnpz["delist_tickers"].tolist(), lnpz["delist_idx"].tolist(), strict=True)}
    p_cache, t_cache = s1c.stage1_panel_cache_path(args.data_root, args.ticker_set, int(args.fold)), s1c.stage1_text_bag_cache_path(args.data_root, args.ticker_set, int(args.fold))
    m_sec = json.loads(m_p.read_text(encoding="utf-8")).get("sector_map") if (m_p := args.data_root / "cache" / f"{args.ticker_set}_universe.json").is_file() else None
    p_dir = next((d for d in (s1p.local_prices_dir(args.data_root), args.data_root / "prices", args.data_root) if d.is_dir() and (any(d.glob("*.csv")) or any(d.glob("*.parquet")))), None)
    payload: dict[str, Any] = {
        "ticker_set": args.ticker_set,
        "top_k": int(args.top_k),
        **({"descriptive_stats": audit_fnspid_descriptive_stats(s1c.load_stage1_panel_cache(p_cache), s1c.load_stage1_text_bag_cache(t_cache) if t_cache.is_file() else None, sector_map=m_sec if isinstance(m_sec, Mapping) else None)} if p_cache.is_file() else {}),
        **({"survivorship": audit_survivorship_sensitivity(p_dir, top_k=int(args.top_k), oos_losses=oos_losses, ticker_order=ticker_order, delist_dates=delist_dates)} if p_dir is not None else {}),
        **({"model_benchmarks": benchmark_stage1_models()} if args.benchmark_models else {}),
    }
    for out_p, text in ((args.output_json, json.dumps(payload, indent=2, sort_keys=True) + "\n"), (args.output_md, render_markdown_summary(payload))):
        if out_p is not None:
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
