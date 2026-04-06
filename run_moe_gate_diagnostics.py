import argparse
from pathlib import Path

import pandas as pd
import numpy as np


def _parse_args():
    parser = argparse.ArgumentParser(description="Diagnose MoE soft-gate weights from volatility buckets.")
    parser.add_argument("--data-file", required=True, help="CSV data file (e.g., nasdaq100_prices.csv).")
    parser.add_argument("--output-dir", required=True, help="Output directory for diagnostics.")
    parser.add_argument("--temperature", type=float, default=1.0, help="Soft-gate temperature.")
    parser.add_argument("--vol-window", type=int, default=20, help="Rolling volatility window.")
    parser.add_argument("--vol-stat", choices=["mean", "median"], default="median", help="Company vol stat.")
    parser.add_argument("--cap-bins", type=int, default=3, help="Number of volatility buckets.")
    return parser.parse_args()


def _load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "date" not in df.columns and "timestamp" in df.columns:
        df = df.rename(columns={"timestamp": "date"})
    if "company" not in df.columns and "symbol" in df.columns:
        df = df.rename(columns={"symbol": "company"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["company"] = df["company"].astype("category")
    return df


def _compute_company_vol(df: pd.DataFrame, window: int, stat: str) -> pd.Series:
    pct = df.groupby("company", observed=True)["close"].pct_change(fill_method=None)
    rolling = (
        pct.groupby(df["company"]).rolling(window=window, min_periods=window).std().reset_index(level=0, drop=True)
    )
    df = df.copy()
    df["rolling_vol"] = rolling
    if stat == "mean":
        company_vol = df.groupby("company")["rolling_vol"].mean()
    else:
        company_vol = df.groupby("company")["rolling_vol"].median()
    return company_vol


def _assign_buckets(company_vol: pd.Series, cap_bins: int) -> pd.Series:
    ranks = company_vol.rank(method="first")
    labels = [f"bin_{i+1}" for i in range(int(cap_bins))]
    if int(cap_bins) == 3:
        labels = ["low_vol", "mid_vol", "high_vol"]
    buckets = pd.qcut(ranks, q=int(cap_bins), labels=labels)
    return buckets.astype(str)


def main():
    args = _parse_args()
    data_file = Path(args.data_file)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = _load_dataset(data_file)
    if "close" not in df.columns:
        raise ValueError("Expected 'close' column for volatility diagnostics.")

    company_vol = _compute_company_vol(df, args.vol_window, args.vol_stat)
    company_vol = pd.to_numeric(company_vol, errors="coerce").dropna()
    bucket_map = _assign_buckets(company_vol, args.cap_bins)

    bucket_centroids = (
        pd.DataFrame({"company": company_vol.index, "vol": company_vol.values, "bucket": bucket_map.values})
        .groupby("bucket")["vol"]
        .mean()
        .to_dict()
    )

    temp = max(1e-6, float(args.temperature))
    rows = []
    for company, vol in company_vol.items():
        distances = {b: abs(float(vol) - float(center)) for b, center in bucket_centroids.items()}
        scores = {b: -d / temp for b, d in distances.items()}
        max_score = max(scores.values()) if scores else 0.0
        exp_scores = {b: np.exp(s - max_score) for b, s in scores.items()}
        total = sum(exp_scores.values()) if exp_scores else 1.0
        weights = {b: v / total for b, v in exp_scores.items()}
        top_bucket = max(weights, key=weights.get)
        rows.append({
            "company": company,
            "vol_stat": float(vol),
            "bucket": bucket_map.get(company, "unknown"),
            "top_bucket": top_bucket,
            "top_weight": float(weights[top_bucket]),
            **{f"w_{b}": float(w) for b, w in weights.items()},
        })

    weights_df = pd.DataFrame(rows)
    weights_df.to_csv(output_dir / "moe_gate_weights_by_company.csv", index=False)

    summary = {
        "temperature": float(args.temperature),
        "cap_bins": int(args.cap_bins),
        "vol_window": int(args.vol_window),
        "vol_stat": args.vol_stat,
        "mean_top_weight": float(weights_df["top_weight"].mean()),
        "p90_top_weight": float(weights_df["top_weight"].quantile(0.9)),
        "p10_top_weight": float(weights_df["top_weight"].quantile(0.1)),
        "min_top_weight": float(weights_df["top_weight"].min()),
        "max_top_weight": float(weights_df["top_weight"].max()),
    }
    summary_df = pd.DataFrame([summary])
    summary_df.to_csv(output_dir / "moe_gate_weights_summary.csv", index=False)

    print("Wrote:", output_dir / "moe_gate_weights_by_company.csv")
    print("Wrote:", output_dir / "moe_gate_weights_summary.csv")


if __name__ == "__main__":
    main()
