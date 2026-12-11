"""Smoke tests for Sprint 4.17 publication figure generator (Figs 1-7) and Fold-2 showcase exporter."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.export_showcase_bells import export_showcase_bells
from scripts.generate_report_figures import (
    FIVE_SEEDS,
    reconstruct_monotone_pdf,
)
from scripts.generate_report_figures import (
    main as generate_main,
)
from src.models.quantile_losses import STAGE1_QUANTILES

FORBIDDEN_RAW_TOKENS = (
    "s415",
    "s416",
    "msgca",
    "timemmd",
    "ewma_full",
    "meanlast",
    "volmacro",
    "no_exonorm",
    "L60_t3",
)

BENCHMARK_MODELS = (
    "patchtst_s416_L60_meanlast_msgca",
    "timemixer_s416_L60_direct",
    "timemixer_s416_L60_timemmd",
    "patchtst_s416_L60_meanlast_direct",
    "timemixer_s416_L60_msgca",
    "dlinear_s415_L60_ewma_full",
    "dlinear_s415_msgca_L60_t3",
    "timexer_s416_L60_no_exonorm",
    "gjr_garch_frozen",
    "gjr_garch",
    "caviar_as_frozen",
    "qr_ridge",
)

ABLATION_EXTRA_MODELS = (
    "timemixer_s416_L60_msgca_t1",
    "timemixer_s416_L60_msgca_t2",
    "timemixer_s416_L60_multivar_direct",
    "dlinear_s415_timemmd_L60_t3",
    "itransformer_s416_L60_no_exonorm",
)


def _make_synthetic_oos_report(model_keys: tuple[str, ...], seed_offset: float) -> dict:
    models = {}
    for idx, m in enumerate(model_keys):
        base_crps = 0.02568 if m == "qr_ridge" else 0.02472 + idx * 0.000018 + seed_offset * 1e-5
        base_wink = 0.2120 + idx * 0.0004 + seed_offset * 1e-4
        base_fz0 = -2.2325 if m == "qr_ridge" else -2.318 + idx * 0.004 + seed_offset * 1e-3
        models[m] = {
            "cal_crps": base_crps,
            "cal_winkler": base_wink,
            "cal_fz0": base_fz0,
            "cal_winkler_h1": base_wink * 0.98,
            "cal_winkler_h5": base_wink * 1.00,
            "cal_winkler_h10": base_wink * 1.02,
        }

    mcs = {}
    for hk in ("h1", "h5", "h10"):
        mcs[hk] = {}
        for met in ("crps", "wql", "winkler", "fz0"):
            mcs[hk][met] = {"mcs_names": list(model_keys[:6])}

    pairwise = {}
    for cand in ("gjr_garch_frozen", "patchtst_s416_L60_meanlast_direct"):
        pairwise[cand] = {}
        for h_i, hk in enumerate(("h1", "h5", "h10")):
            pairwise[cand][hk] = {}
            for met in ("crps", "wql", "winkler", "fz0"):
                pairwise[cand][hk][met] = {
                    "dm_statistic": 8.0 - 2.5 * h_i + seed_offset * 0.2,
                    "dm_reject_holm": h_i == 0,
                }

    return {
        "reference_model": "timemixer_s416_L60_msgca",
        "models": models,
        "mcs": mcs,
        "pairwise": pairwise,
    }


@pytest.mark.smoke
def test_local_figures_1_to_5_and_label_hygiene(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    for i, seed in enumerate(FIVE_SEEDS):
        d = runs_dir / f"stage1_oos_paper_c300_s{seed}"
        d.mkdir(parents=True)
        (d / "oos_report.json").write_text(
            json.dumps(_make_synthetic_oos_report(BENCHMARK_MODELS, float(i))),
            encoding="utf-8",
        )

    ab_dir = runs_dir / "stage1_oos_s416_ablation_c300_s42"
    ab_dir.mkdir(parents=True)
    (ab_dir / "oos_report.json").write_text(
        json.dumps(_make_synthetic_oos_report(BENCHMARK_MODELS + ABLATION_EXTRA_MODELS, 0.0)),
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_figs"
    mirror_dir = tmp_path / "mirror_figs"
    rc = generate_main(
        [
            "--mode",
            "local",
            "--runs-dir",
            str(runs_dir),
            "--out-dir",
            str(out_dir),
            "--mirror-dir",
            str(mirror_dir),
        ]
    )
    assert rc == 0

    stems = (
        "fig1_framework_architecture",
        "fig2_benchmark_5seed_c300",
        "fig3_horizon_profile_dm",
        "fig4_mcs_heatmap_5seed",
        "fig5_ablations_summary",
    )
    for stem in stems:
        for ext in (".png", ".svg"):
            f_out = out_dir / f"{stem}{ext}"
            f_mir = mirror_dir / f"{stem}{ext}"
            assert f_out.is_file() and f_out.stat().st_size > 1000
            assert f_mir.is_file() and f_mir.read_bytes() == f_out.read_bytes()

        svg_text = (out_dir / f"{stem}.svg").read_text(encoding="utf-8")
        for token in FORBIDDEN_RAW_TOKENS:
            assert token not in svg_text, f"Forbidden raw token {token!r} found in {stem}.svg"


@pytest.mark.smoke
def test_bells_fig6_and_pchip_pdf_reconstruction(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    t_len, k_sel, horizon, n_q = 70, 3, 10, len(STAGE1_QUANTILES)
    z_q = np.linspace(-2.5, 2.5, n_q, dtype=np.float64)

    # Verify monotone PDF reconstruction even with non-strictly-increasing input
    q_flat = np.zeros(n_q, dtype=np.float64)
    y_grid, pdf = reconstruct_monotone_pdf(STAGE1_QUANTILES, q_flat)
    assert y_grid.shape == pdf.shape
    assert np.all(np.isfinite(pdf)) and np.all(pdf > 0.0)

    sigma = np.full((t_len, k_sel), 0.015, dtype=np.float32)
    sigma[35:45, :] = 0.045
    targets = (rng.normal(0.0, 1.0, size=(t_len, k_sel, horizon)) * sigma[:, :, None]).astype(np.float32)
    cal_preds = np.zeros((3, t_len, k_sel, horizon, n_q), dtype=np.float32)
    for m_i in range(3):
        scale = 1.0 + 0.1 * m_i
        cal_preds[m_i] = (sigma[:, :, None, None] * scale * z_q[None, None, None, :]).astype(np.float32)

    day_has_news = np.zeros((t_len, k_sel), dtype=bool)
    day_has_news[35:45, :] = True
    news_count = day_has_news.astype(np.int32) * 3

    # Include pinched cal_preds (dQ_cal == 0) to prove Fig 7 builds smooth PDFs from raw_preds only
    cal_pinched = cal_preds.copy()
    cal_pinched[..., 4] = cal_pinched[..., 5]
    cal_pinched[..., 13] = cal_pinched[..., 12]

    bells_npz = tmp_path / "bells_synth.npz"
    np.savez_compressed(
        bells_npz,
        dates=np.asarray([f"2022-03-{(i % 28) + 1:02d}" for i in range(t_len)], dtype=str),
        tickers=np.asarray(["AMTD", "NVDA", "TSLA", "BABA"], dtype=str)[:k_sel],
        quantiles=np.asarray(STAGE1_QUANTILES, dtype=np.float64),
        model_names=np.asarray(
            ["patchtst_s416_L60_meanlast_msgca", "timemixer_s416_L60_msgca", "gjr_garch_frozen"],
            dtype=str,
        ),
        cal_preds=cal_pinched,
        raw_preds=cal_preds,
        targets=targets,
        valid_mask=np.ones((t_len, k_sel), dtype=bool),
        revin_sigma=sigma,
        news_count=news_count,
        day_has_news=day_has_news,
    )
    assert bells_npz.stat().st_size < 5 * 1024 * 1024

    out_dir = tmp_path / "out_bells"
    mirror_dir = tmp_path / "mirror_bells"
    rc = generate_main(
        [
            "--mode",
            "bells",
            "--bells-npz",
            str(bells_npz),
            "--out-dir",
            str(out_dir),
            "--mirror-dir",
            str(mirror_dir),
        ]
    )
    assert rc == 0
    for stem in ("fig6_quantile_fans_10d", "fig7_predictive_densities"):
        for ext in (".png", ".svg"):
            f_out = out_dir / f"{stem}{ext}"
            f_mir = mirror_dir / f"{stem}{ext}"
            assert f_out.is_file() and f_out.stat().st_size > 1000
            assert f_mir.is_file() and f_mir.read_bytes() == f_out.read_bytes()

        svg_text = (out_dir / f"{stem}.svg").read_text(encoding="utf-8")
        for token in FORBIDDEN_RAW_TOKENS:
            assert token not in svg_text


@pytest.mark.smoke
def test_export_showcase_bells_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    t_val2, t_test, n_tickers, horizon, n_q = 20, 40, 6, 10, len(STAGE1_QUANTILES)
    z_q = np.linspace(-2.2, 2.2, n_q, dtype=np.float32)

    specs = []
    for m_name in ("patchtst_s416_L60_meanlast_msgca", "gjr_garch_frozen"):
        fdir = tmp_path / f"{m_name}_fold2"
        fdir.mkdir(parents=True)
        for split_name, t_len in (("val2", t_val2), ("test", t_test)):
            sigma = np.full((t_len, n_tickers, horizon), 0.02, dtype=np.float32)
            preds = (sigma[:, :, :, None] * z_q[None, None, None, :]).astype(np.float32)
            targets = (rng.normal(0.0, 0.02, size=(t_len, n_tickers, horizon))).astype(np.float32)
            torch.save(
                {
                    "preds": torch.from_numpy(preds),
                    "targets": torch.from_numpy(targets),
                    "valid_mask": torch.ones((t_len, n_tickers), dtype=torch.bool),
                    "sigma_panel": torch.from_numpy(sigma),
                },
                fdir / f"{split_name}_predictions.pt",
            )
        specs.append((m_name, fdir))

    # Optional synthetic text bags .npz
    bags_path = tmp_path / "stage1_text_bags_synth_layer11_fold2.npz"
    np.savez_compressed(
        bags_path,
        msg_count=rng.integers(0, 4, size=(t_test, n_tickers), dtype=np.int32),
    )

    out_npz = tmp_path / "bells_roundtrip.npz"
    export_showcase_bells(
        specs,
        data_root=tmp_path / "nonexistent_data_root",
        ticker_set="synth",
        fold_id=2,
        top_k_tickers=3,
        text_bags_npz=bags_path,
        output_path=out_npz,
    )
    assert out_npz.is_file()
    assert out_npz.stat().st_size < 5 * 1024 * 1024

    with np.load(out_npz, allow_pickle=False) as bundle:
        assert bundle["cal_preds"].shape == (2, t_test, 3, horizon, n_q)
        assert bundle["targets"].shape == (t_test, 3, horizon)
        assert bundle["revin_sigma"].shape == (t_test, 3)
        assert bundle["day_has_news"].shape == (t_test, 3)

    out_dir = tmp_path / "fig6_out"
    rc = generate_main(
        [
            "--mode",
            "bells",
            "--bells-npz",
            str(out_npz),
            "--out-dir",
            str(out_dir),
            "--mirror-dir",
            "",
        ]
    )
    assert rc == 0
    assert (out_dir / "fig6_quantile_fans_10d.png").is_file()
    assert (out_dir / "fig7_predictive_densities.png").is_file()
