"""Contract suite 13: compare_runs, prepare_stage1_cache dev/manifest polish, and report figures."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from omegaconf import DictConfig, OmegaConf

import scripts.compare_runs as cmp_mod
import scripts.export_showcase_bells as bells_mod
import scripts.generate_report_figures as figs_mod
import scripts.prepare_stage1_cache as cache_cli_mod

pytestmark = pytest.mark.smoke

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_compare_runs_summary_seed_aggregation_and_oos_report_tables(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runs_dir = tmp_path / "runs"
    for rid, sha, status, nan_flag, crps in (
        ("patchtst_msgca_f3_s42", "abcdef1234567890", "ok", False, 0.0210),
        ("patchtst_msgca_f3_s123", "abcdef1234567890", "ok", False, 0.0230),
        ("dlinear_none_f3_s42", "1111112222223333", "ok", True, 0.0290),
    ):
        rdir = runs_dir / rid
        rdir.mkdir(parents=True)
        (rdir / "summary.json").write_text(
            json.dumps({
                "run_id": rid, "git_sha": sha, "status": status,
                "nan_detected": nan_flag, "metrics": {"cal_crps": crps},
            }),
            encoding="utf-8",
        )

    paths = cmp_mod.discover_paths([str(runs_dir / "*")])
    loaded = [cmp_mod.load_run_summary(p) for p in paths]
    md_raw = cmp_mod.build_markdown_table(loaded, metric_keys=["cal_crps"], sort_by="cal_crps")
    assert "INVALID (nan)" in md_raw and "patchtst_msgca_f3_s42" in md_raw

    md_agg = cmp_mod.build_seed_aggregated_table(loaded, metric_keys=["cal_crps"], sort_by="cal_crps")
    assert "patchtst_msgca_f3" in md_agg and "±" in md_agg and "abcdef123456" in md_agg

    # Deterministic CLI execution on both summary.json and oos_report.json
    oos_p = tmp_path / "oos_report.json"
    oos_p.write_text(
        json.dumps({"models": {"patchtst_msgca": {"crps": 0.019, "fz0": -2.15}, "qr_ridge": {"crps": 0.025, "fz0": -1.90}}}),
        encoding="utf-8",
    )
    assert cmp_mod.main(["--runs", str(runs_dir / "*"), "--aggregate-seeds", "--metrics", "cal_crps"]) == 0
    out1 = capsys.readouterr().out
    assert cmp_mod.main(["--runs", str(runs_dir / "*"), "--aggregate-seeds", "--metrics", "cal_crps"]) == 0
    out2 = capsys.readouterr().out
    assert out1 == out2

    assert cmp_mod.main(["--oos-report", str(oos_p), "--sort-by", "crps"]) == 0
    oos_table = capsys.readouterr().out
    assert oos_table.index("patchtst_msgca") < oos_table.index("qr_ridge")


def test_prepare_stage1_cache_dev_tickers_and_universe_manifest_resolution(tmp_path: Path) -> None:
    for cfg_rel, expected_manifest_name in (
        ("configs/data/c100.yaml", "paper_clean_universe.json"),
        ("configs/data/c300.yaml", "paper_clean_300_universe.json"),
    ):
        cfg = OmegaConf.load(REPO_ROOT / cfg_rel)
        assert isinstance(cfg, DictConfig)
        dev_tickers, written = cache_cli_mod.resolve_ticker_universe(
            cfg, root=tmp_path, ticker_set="dev", folds=[1, 2, 3],
        )
        assert dev_tickers == ["AAPL", "MSFT", "NVDA", "JPM", "XOM"]
        assert written is None

        manifest_p = cache_cli_mod._resolve_clean_universe_manifest_path(
            cfg, tmp_path, ticker_set=str(cfg.ticker_set),
        )
        assert manifest_p == tmp_path / "cache" / expected_manifest_name

    # Legacy fallback compatibility: tickers.dev and clean_universe_manifest
    legacy_cfg = OmegaConf.create({
        "clean_universe_manifest": "${data.root}/cache/custom_legacy_manifest.json",
        "tickers": {"dev": ["IBM", "ORCL"]},
    })
    assert isinstance(legacy_cfg, DictConfig)
    leg_tickers, _ = cache_cli_mod.resolve_ticker_universe(
        legacy_cfg, root=tmp_path, ticker_set="dev", folds=[1],
    )
    assert leg_tickers == ["IBM", "ORCL"]
    assert cache_cli_mod._resolve_clean_universe_manifest_path(legacy_cfg, tmp_path) == (
        tmp_path / "cache" / "custom_legacy_manifest.json"
    )


def test_report_figures_and_export_showcase_bells_hygiene_and_smoke(tmp_path: Path) -> None:
    name, p = bells_mod._parse_fold2_spec("patchtst_msgca=/tmp/fold2_dir")
    assert name == "patchtst_msgca" and p == Path("/tmp/fold2_dir")
    with pytest.raises(ValueError, match="Invalid --fold2-spec"):
        bells_mod._parse_fold2_spec("missing_equals_sign")

    # Publication label hygiene: display names must never leak internal sprint tags (s415/s416/L60/_t1)
    forbidden_tag_re = re.compile(r"(?:\bs4\d{2}\b|\bL60\b|_t[123]\b|meanlast|no_exonorm)", re.IGNORECASE)
    assert len(figs_mod.MODEL_DISPLAY_NAMES) >= 15
    for key, label in figs_mod.MODEL_DISPLAY_NAMES.items():
        assert not forbidden_tag_re.search(label), f"Internal code leaked in display label for {key}: {label!r}"
        assert figs_mod.model_color(key).startswith("#")

    png_path, svg_path = figs_mod.generate_fig1_architecture(tmp_path / "figs", mirror_dir=None)
    assert png_path.is_file() and png_path.stat().st_size > 10_000
    assert svg_path.is_file() and svg_path.stat().st_size > 2_000
