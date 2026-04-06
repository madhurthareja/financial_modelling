#!/usr/bin/env python3
"""
Diagnose event feature coverage and variability in asset_events_df_v2.csv.

Usage:
  python diagnose_event_features.py --input asset_events_df_v2.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose event feature coverage.")
    parser.add_argument("--input", default="asset_events_df_v2.csv", help="Input CSV path.")
    parser.add_argument(
        "--output",
        default="analysis_outputs/event_feature_diagnostics.csv",
        help="Output CSV path.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Missing input file: {input_path}")

    df = pd.read_csv(input_path, low_memory=False, parse_dates=["date"])
    df = df.sort_values(["company", "date"]).reset_index(drop=True)

    if "title" in df.columns:
        df["title_len"] = df["title"].fillna("").astype(str).str.len()
    if "summary" in df.columns:
        df["summary_len"] = df["summary"].fillna("").astype(str).str.len()

    for col in ("sentiment", "importance", "novelty"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    agg = df.groupby(["company", "date"], observed=True).agg(
        sentiment=("sentiment", "mean"),
        importance=("importance", "mean"),
        novelty=("novelty", "mean"),
        title_len=("title_len", "mean"),
        summary_len=("summary_len", "mean"),
        event_title_count=("title", lambda x: int(x.notna().sum())),
        event_count=("date", "size"),
    )

    stats = agg.groupby("company").agg(
        total_days=("event_count", "size"),
        event_days=("event_count", lambda x: int((x > 0).sum())),
        event_count_mean=("event_count", "mean"),
        event_count_median=("event_count", "median"),
        sentiment_nonnull_share=("sentiment", lambda x: float(np.mean(~x.isna()))),
        importance_nonnull_share=("importance", lambda x: float(np.mean(~x.isna()))),
        novelty_nonnull_share=("novelty", lambda x: float(np.mean(~x.isna()))),
        sentiment_std=("sentiment", "std"),
        importance_std=("importance", "std"),
        novelty_std=("novelty", "std"),
    ).reset_index()

    stats["event_day_share"] = stats["event_days"] / stats["total_days"]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stats.to_csv(out_path, index=False)

    print("Wrote", out_path)
    print(stats.sort_values("event_day_share", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
