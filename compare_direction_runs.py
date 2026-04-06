#!/usr/bin/env python3
"""
Compare baseline vs causal directional metrics.

Usage:
  python compare_direction_runs.py \
    --baseline analysis_outputs/final_direction_model_baseline \
    --causal analysis_outputs/final_direction_model_causal
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare baseline vs causal directional metrics.")
    parser.add_argument("--baseline", required=True, help="Baseline output directory.")
    parser.add_argument("--causal", required=True, help="Causal output directory.")
    parser.add_argument(
        "--output",
        default="analysis_outputs/direction_comparison.csv",
        help="CSV path for comparison output.",
    )
    return parser.parse_args()


def _load_metrics(out_dir: Path) -> pd.DataFrame:
    metrics_path = out_dir / "direction_classification_metrics.csv"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing metrics file: {metrics_path}")
    df = pd.read_csv(metrics_path)
    df["horizon"] = pd.to_numeric(df["horizon"], errors="coerce")
    df["acc_test"] = pd.to_numeric(df["acc_test"], errors="coerce")
    df["f1_macro_test"] = pd.to_numeric(df["f1_macro_test"], errors="coerce")
    return df


def _summarize(df: pd.DataFrame, label: str) -> pd.DataFrame:
    agg = (
        df.groupby("horizon", as_index=False)
        .agg(
            acc_test=("acc_test", "mean"),
            f1_macro_test=("f1_macro_test", "mean"),
            n_test_mean=("n_test", "mean"),
            company_count=("company", "nunique"),
        )
    )
    agg["run"] = label
    return agg


def main() -> None:
    args = _parse_args()
    baseline_dir = Path(args.baseline)
    causal_dir = Path(args.causal)

    base_df = _load_metrics(baseline_dir)
    causal_df = _load_metrics(causal_dir)

    base_sum = _summarize(base_df, "baseline")
    causal_sum = _summarize(causal_df, "causal")

    merged = base_sum.merge(causal_sum, on="horizon", suffixes=("_baseline", "_causal"))
    merged["acc_delta"] = merged["acc_test_causal"] - merged["acc_test_baseline"]
    merged["f1_macro_delta"] = merged["f1_macro_test_causal"] - merged["f1_macro_test_baseline"]

    coverage_mismatch = (
        (merged["company_count_baseline"] != merged["company_count_causal"]) |
        (merged["n_test_mean_baseline"].round(2) != merged["n_test_mean_causal"].round(2))
    )
    if coverage_mismatch.any():
        bad = merged.loc[coverage_mismatch, [
            "horizon",
            "company_count_baseline",
            "company_count_causal",
            "n_test_mean_baseline",
            "n_test_mean_causal",
        ]]
        print("Warning: Baseline vs causal coverage mismatch detected. Results may be non-comparable.")
        print(bad.to_string(index=False))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_path, index=False)

    print("Comparison written to", out_path)
    print(merged.to_string(index=False))


if __name__ == "__main__":
    main()
