#!/usr/bin/env python3
"""Reproducibly build and validate the OOD 53c1 stratified stress-panel manifest and exit taxonomy.

Documents:
  - Bucket A (``A_distress_bankruptcy``, N=23): severe distress / Ch.11 / delisted equities with
    Shumway (1997) / Shumway & Warther (1999) delisting haircuts (``-0.30`` NYSE/US, ``-0.55`` NASDAQ).
  - Bucket B (``B_ma_buyout``, N=12): M&A buyouts and mid-OOS exits (``0.0`` haircut).
  - Bucket C (``C_unseen_survivor``, N=30): unseen pre-2020 liquidity rank 301-400 survivors (``0.0`` haircut).
  - FNSPID ``2020-07-02`` truncation audit: 17 distress and 15 M&A tickers whose FNSPID CSVs
    terminate before 2021-01-01 due to merging a July-2020 Kaggle archive with a Dec-2023 scrape.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

MANIFEST_NAME = "ood_53c1_stratified_stress_panel"
MANIFEST_FILENAME = "manifest_ood_53c1.json"
TAXONOMY_FILENAME = "exit_taxonomy_53c1.json"
DEFAULT_OUT_DIR = Path("artifacts/runs/ood_53c1")

SHUMWAY_HAIRCUT_BY_EXCHANGE: dict[str, float] = {
    "NASDAQ": -0.55,
    "NYSE": -0.3,
    "US": -0.3,
}

TRUNCATION_AUDIT_NOTE = (
    "FNSPID CSVs for 2020-2023 delisted names (CHK, WLL, FRC, SBNY, BBBY, REV, RAD, ENDP, "
    "TWTR, ATVI, TIF, XLNX, CTXS, AGN, ALXN, CXO, NBL, MYL, CERN, HZNP, DRE, KSU, INFO) "
    "terminate at 2020-04-01 or 2020-07-02 (0 OOS bars in 2021-2023) due to FNSPID merging "
    "a July-2020 Kaggle archive with a Dec-2023 Yahoo Finance scrape."
)

TRUNCATED_DISTRESS_TICKERS: tuple[str, ...] = (
    "CHK", "WLL", "FRC", "SBNY", "BBBY", "REV", "FTR", "DNR", "OAS",
    "JCP", "GNC", "RAD", "ENDP", "PRTY", "MNK", "PEI", "QEP",
)

TRUNCATED_MA_TICKERS: tuple[str, ...] = (
    "TWTR", "ATVI", "TIF", "XLNX", "CTXS", "AGN", "ALXN", "CXO",
    "NBL", "MYL", "CERN", "HZNP", "DRE", "KSU", "INFO",
)

# Ordered (ticker, cause, exchange, haircut, note) preserving canonical exit_taxonomy_53c1.json order.
_PANEL_SPECS: tuple[tuple[str, str, str, float, str], ...] = (
    # Bucket A: distress / bankruptcy (N=23)
    ("PACW", "distress_bankruptcy", "NASDAQ", -0.55, "PacWest Bancorp 2023 regional bank crisis (-93.8% MDD, halted 2023-11-30)"),
    ("FTCH", "distress_bankruptcy", "NYSE", -0.3, "Farfetch insolvency collapse (-100% OOS)"),
    ("TUP", "distress_bankruptcy", "NYSE", -0.3, "Tupperware Ch.11 distress (-98.4% MDD)"),
    ("TWOU", "distress_bankruptcy", "NASDAQ", -0.55, "2U Inc. Ch.11 distress (-98.3% MDD)"),
    ("BIG", "distress_bankruptcy", "NYSE", -0.3, "Big Lots Ch.11 distress (-95.0% MDD)"),
    ("SPWR", "distress_bankruptcy", "NASDAQ", -0.55, "SunPower Ch.11 distress (-93.0% MDD)"),
    ("HTZ", "distress_bankruptcy", "NYSE", -0.3, "Hertz Ch.11 restructuring (628 OOS bars)"),
    ("CRC", "distress_bankruptcy", "NYSE", -0.3, "California Resources post-Ch.11"),
    ("VAL", "distress_bankruptcy", "NYSE", -0.3, "Valaris Ch.11 restructuring (670 OOS bars)"),
    ("CBL", "distress_bankruptcy", "NYSE", -0.3, "CBL Properties Ch.11 restructuring (542 OOS bars)"),
    ("NE", "distress_bankruptcy", "NYSE", -0.3, "Noble Corp Ch.11 restructuring (644 OOS bars)"),
    ("CVNA", "distress_bankruptcy", "NYSE", -0.3, "Carvana severe distress (-99.0% MDD)"),
    ("PTON", "distress_bankruptcy", "NASDAQ", -0.55, "Peloton severe distress (-97.4% MDD)"),
    ("BYND", "distress_bankruptcy", "NASDAQ", -0.55, "Beyond Meat severe distress (-97.0% MDD)"),
    ("QRTEA", "distress_bankruptcy", "NASDAQ", -0.55, "Qurate Retail severe distress (-97.2% MDD)"),
    ("BLUE", "distress_bankruptcy", "NASDAQ", -0.55, "bluebird bio severe distress (-96.1% MDD)"),
    ("NVAX", "distress_bankruptcy", "NASDAQ", -0.55, "Novavax severe distress (-98.5% MDD)"),
    ("NKTR", "distress_bankruptcy", "NASDAQ", -0.55, "Nektar Therapeutics severe distress (-98.4% MDD)"),
    ("TDOC", "distress_bankruptcy", "NYSE", -0.3, "Teladoc severe distress (-94.7% MDD)"),
    ("ATUS", "distress_bankruptcy", "NYSE", -0.3, "Altice USA severe distress (-95.0% MDD)"),
    ("COMM", "distress_bankruptcy", "NASDAQ", -0.55, "CommScope severe distress (-93.8% MDD)"),
    ("MPW", "distress_bankruptcy", "NYSE", -0.3, "Medical Properties Trust severe distress (-83.1% MDD)"),
    ("WMC", "distress_bankruptcy", "US", -0.3, "Mid-OOS distress exit (2023-12-05, MDD=-0.825)"),
    # Bucket B: M&A buyouts / mid-OOS non-distress exits (N=12)
    ("VMW", "ma_buyout", "NYSE", 0.0, "VMware / Broadcom buyout (exited 2023-11-21)"),
    ("GHL", "ma_buyout", "NYSE", 0.0, "Greenhill & Co. / Mizuho buyout (exited 2023-11-30)"),
    ("ARCE", "ma_buyout", "US", 0.0, "Mid-OOS exit/buyout (2023-12-15, ret=-0.59)"),
    ("RESI", "ma_buyout", "US", 0.0, "Mid-OOS exit/buyout (2023-12-13, ret=-0.35)"),
    ("HEP", "ma_buyout", "US", 0.0, "Mid-OOS exit/buyout (2023-11-30, ret=+0.49)"),
    ("VRTV", "ma_buyout", "US", 0.0, "Mid-OOS exit/buyout (2023-11-29, ret=+7.20)"),
    ("KMF", "ma_buyout", "US", 0.0, "Mid-OOS exit/buyout (2023-11-13, ret=+0.17)"),
    ("CCF", "ma_buyout", "US", 0.0, "Mid-OOS exit/buyout (2023-11-14, ret=+0.26)"),
    ("FDEU", "ma_buyout", "US", 0.0, "Mid-OOS exit/buyout (2023-11-20, ret=+0.06)"),
    ("NM", "ma_buyout", "US", 0.0, "Mid-OOS exit/buyout (2023-12-13, ret=+0.03)"),
    ("WIZ", "ma_buyout", "US", 0.0, "Mid-OOS exit/buyout (2023-12-13, ret=-0.19)"),
    ("IBML", "ma_buyout", "US", 0.0, "Mid-OOS exit/buyout (2023-12-13, ret=-0.03)"),
    # Bucket C: unseen pre-2020 liquidity rank 301-400 survivors (N=30)
    ("AEE", "unseen_survivor", "US", 0.0, "Unseen pre-2020 liquidity rank 301-400 survivor"),
    ("APH", "unseen_survivor", "US", 0.0, "Unseen pre-2020 liquidity rank 301-400 survivor"),
    ("BXP", "unseen_survivor", "US", 0.0, "Unseen pre-2020 liquidity rank 301-400 survivor"),
    ("CNQ", "unseen_survivor", "US", 0.0, "Unseen pre-2020 liquidity rank 301-400 survivor"),
    ("DGX", "unseen_survivor", "US", 0.0, "Unseen pre-2020 liquidity rank 301-400 survivor"),
    ("DVA", "unseen_survivor", "US", 0.0, "Unseen pre-2020 liquidity rank 301-400 survivor"),
    ("EFX", "unseen_survivor", "US", 0.0, "Unseen pre-2020 liquidity rank 301-400 survivor"),
    ("EMN", "unseen_survivor", "US", 0.0, "Unseen pre-2020 liquidity rank 301-400 survivor"),
    ("ENB", "unseen_survivor", "US", 0.0, "Unseen pre-2020 liquidity rank 301-400 survivor"),
    ("ESS", "unseen_survivor", "US", 0.0, "Unseen pre-2020 liquidity rank 301-400 survivor"),
    ("FSLR", "unseen_survivor", "US", 0.0, "Unseen pre-2020 liquidity rank 301-400 survivor"),
    ("GT", "unseen_survivor", "US", 0.0, "Unseen pre-2020 liquidity rank 301-400 survivor"),
    ("HBI", "unseen_survivor", "US", 0.0, "Unseen pre-2020 liquidity rank 301-400 survivor"),
    ("HOLX", "unseen_survivor", "US", 0.0, "Unseen pre-2020 liquidity rank 301-400 survivor"),
    ("HRL", "unseen_survivor", "US", 0.0, "Unseen pre-2020 liquidity rank 301-400 survivor"),
    ("IAC", "unseen_survivor", "US", 0.0, "Unseen pre-2020 liquidity rank 301-400 survivor"),
    ("INFY", "unseen_survivor", "US", 0.0, "Unseen pre-2020 liquidity rank 301-400 survivor"),
    ("JBHT", "unseen_survivor", "US", 0.0, "Unseen pre-2020 liquidity rank 301-400 survivor"),
    ("LEA", "unseen_survivor", "US", 0.0, "Unseen pre-2020 liquidity rank 301-400 survivor"),
    ("MTD", "unseen_survivor", "US", 0.0, "Unseen pre-2020 liquidity rank 301-400 survivor"),
    ("NCLH", "unseen_survivor", "US", 0.0, "Unseen pre-2020 liquidity rank 301-400 survivor"),
    ("NLY", "unseen_survivor", "US", 0.0, "Unseen pre-2020 liquidity rank 301-400 survivor"),
    ("ON", "unseen_survivor", "US", 0.0, "Unseen pre-2020 liquidity rank 301-400 survivor"),
    ("RH", "unseen_survivor", "US", 0.0, "Unseen pre-2020 liquidity rank 301-400 survivor"),
    ("TRGP", "unseen_survivor", "US", 0.0, "Unseen pre-2020 liquidity rank 301-400 survivor"),
    ("UHS", "unseen_survivor", "US", 0.0, "Unseen pre-2020 liquidity rank 301-400 survivor"),
    ("VRSN", "unseen_survivor", "US", 0.0, "Unseen pre-2020 liquidity rank 301-400 survivor"),
    ("W", "unseen_survivor", "US", 0.0, "Unseen pre-2020 liquidity rank 301-400 survivor"),
    ("WAT", "unseen_survivor", "US", 0.0, "Unseen pre-2020 liquidity rank 301-400 survivor"),
    ("XRAY", "unseen_survivor", "US", 0.0, "Unseen pre-2020 liquidity rank 301-400 survivor"),
)

_CAUSE_TO_BUCKET: dict[str, str] = {
    "distress_bankruptcy": "A_distress_bankruptcy",
    "ma_buyout": "B_ma_buyout",
    "unseen_survivor": "C_unseen_survivor",
}


def build_manifest_and_taxonomy() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Build canonical ``manifest_ood_53c1`` and ``exit_taxonomy_53c1`` dictionaries."""
    buckets: dict[str, list[str]] = {
        "A_distress_bankruptcy": [],
        "B_ma_buyout": [],
        "C_unseen_survivor": [],
    }
    details: dict[str, dict[str, Any]] = {}
    taxonomy: dict[str, dict[str, Any]] = {}

    for ticker, cause, exchange, haircut, note in _PANEL_SPECS:
        bucket = _CAUSE_TO_BUCKET[cause]
        buckets[bucket].append(ticker)
        details[ticker] = {
            "cause": cause,
            "exchange": exchange,
            "haircut": float(haircut),
            "note": note,
        }
        taxonomy[ticker] = {
            "cause": cause,
            "exchange": exchange,
            "haircut": float(haircut),
        }

    for bucket_list in buckets.values():
        bucket_list.sort()
    all_tickers = sorted(details.keys())

    manifest: dict[str, Any] = {
        "name": MANIFEST_NAME,
        "n_tickers": len(all_tickers),
        "tickers": all_tickers,
        "buckets": buckets,
        "fnspid_2020_07_02_truncation_audit": {
            "note": TRUNCATION_AUDIT_NOTE,
            "truncated_distress_tickers": list(TRUNCATED_DISTRESS_TICKERS),
            "truncated_ma_tickers": list(TRUNCATED_MA_TICKERS),
        },
        "details": details,
    }
    validate_manifest_and_taxonomy(manifest, taxonomy)
    return manifest, taxonomy


def validate_manifest_and_taxonomy(
    manifest: dict[str, Any],
    taxonomy: dict[str, dict[str, Any]],
) -> None:
    """Validate structural invariants, Shumway haircuts, and truncation audit disjointness."""
    tickers: list[str] = list(manifest["tickers"])
    if manifest["n_tickers"] != len(tickers) or len(tickers) != len(set(tickers)):
        raise ValueError("Manifest tickers must be unique and match n_tickers.")

    buckets: dict[str, list[str]] = manifest["buckets"]
    expected_counts = {"A_distress_bankruptcy": 23, "B_ma_buyout": 12, "C_unseen_survivor": 30}
    seen: set[str] = set()
    for b_name, expected_n in expected_counts.items():
        b_list = buckets[b_name]
        if len(b_list) != expected_n:
            raise ValueError(f"Bucket {b_name} has {len(b_list)} tickers, expected {expected_n}.")
        overlap = seen & set(b_list)
        if overlap:
            raise ValueError(f"Buckets overlap on tickers: {sorted(overlap)}")
        seen.update(b_list)
    if seen != set(tickers):
        raise ValueError("Union of buckets does not equal manifest tickers.")

    details: dict[str, dict[str, Any]] = manifest["details"]
    if set(details.keys()) != set(tickers) or set(taxonomy.keys()) != set(tickers):
        raise ValueError("Details/taxonomy keys must match manifest tickers exactly.")

    for ticker in tickers:
        det = details[ticker]
        tax = taxonomy[ticker]
        if (det["cause"], det["exchange"], det["haircut"]) != (tax["cause"], tax["exchange"], tax["haircut"]):
            raise ValueError(f"Taxonomy mismatch for ticker {ticker}.")
        if det["cause"] == "distress_bankruptcy":
            expected_hc = SHUMWAY_HAIRCUT_BY_EXCHANGE[det["exchange"]]
            if det["haircut"] != expected_hc:
                raise ValueError(f"Invalid Shumway haircut for {ticker}: {det['haircut']} != {expected_hc}")
        elif det["haircut"] != 0.0:
            raise ValueError(f"Non-distress ticker {ticker} must have haircut 0.0, got {det['haircut']}")

    audit = manifest["fnspid_2020_07_02_truncation_audit"]
    trunc_all = set(audit["truncated_distress_tickers"]) | set(audit["truncated_ma_tickers"])
    active_overlap = trunc_all & seen
    if active_overlap:
        raise ValueError(f"Truncated 2020-07-02 tickers overlap active OOS panel: {sorted(active_overlap)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build or validate OOD 53c1 stratified stress-panel manifest and exit taxonomy JSON files."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate existing JSON files in --out-dir against the canonical generated schema without writing.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    manifest, taxonomy = build_manifest_and_taxonomy()
    out_dir: Path = args.out_dir
    manifest_path = out_dir / MANIFEST_FILENAME
    taxonomy_path = out_dir / TAXONOMY_FILENAME

    if args.check:
        if not manifest_path.is_file() or not taxonomy_path.is_file():
            print(f"ERROR: Missing manifest or taxonomy JSON in {out_dir}", file=sys.stderr)
            return 1
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        existing_taxonomy = json.loads(taxonomy_path.read_text(encoding="utf-8"))
        validate_manifest_and_taxonomy(existing_manifest, existing_taxonomy)
        if existing_manifest != manifest or existing_taxonomy != taxonomy:
            print(f"ERROR: Existing JSON files in {out_dir} differ from canonical build.", file=sys.stderr)
            return 1
        print(f"OK: Verified {manifest_path} and {taxonomy_path} (N={manifest['n_tickers']})")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    taxonomy_path.write_text(json.dumps(taxonomy, indent=2), encoding="utf-8")
    print(f"OK: Wrote {manifest_path} and {taxonomy_path} (N={manifest['n_tickers']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
