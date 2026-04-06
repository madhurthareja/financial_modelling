#!/usr/bin/env python3
"""
Adapter: prepare a CausalStock-compatible CSV dataset from asset_events_df_v2.csv.

This creates:
  CausalStock/data/hypernorm_csv/all.csv

Usage:
  python causalstock_adapter.py --input asset_events_df_v2.csv --out-dir CausalStock/data/hypernorm_csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from direction_pipeline import DirectionConfig, TECH_FEATURES, _aggregate_daily, _add_technical_indicators, _ensure_price_col, _sort_df


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build CausalStock CSV dataset from hypernorm data.")
    parser.add_argument("--input", default="asset_events_df_v2.csv", help="Input asset CSV.")
    parser.add_argument("--out-dir", default="CausalStock/data/hypernorm_csv", help="Output dataset directory.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    input_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path, parse_dates=["date"], low_memory=False)
    cfg = DirectionConfig(
        price_col="ohlc_avg",
        company_col="company",
        date_col="date",
        use_technical_indicators=True,
        aggregate_daily=True,
    )

    df = _aggregate_daily(df, cfg)
    df = _ensure_price_col(df, cfg.price_col)
    df = _sort_df(df, cfg.company_col, cfg.date_col)
    df = _add_technical_indicators(df, cfg)

    df["company_id"] = df[cfg.company_col].astype("category").cat.codes
    df["time_idx"] = df[cfg.date_col].astype("datetime64[ns]").astype("int64") // 10**9

    feature_cols = [c for c in TECH_FEATURES if c in df.columns]
    keep_cols = ["time_idx", "company_id", cfg.price_col] + feature_cols
    out = df[keep_cols].replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

    out_path = out_dir / "all.csv"
    out.to_csv(out_path, index=False)
    print("Wrote", out_path)
    print("Rows:", len(out), "Cols:", len(out.columns))


if __name__ == "__main__":
    main()
