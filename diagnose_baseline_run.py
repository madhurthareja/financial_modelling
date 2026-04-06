#!/usr/bin/env python3
"""
Summarize baseline directional performance and label balance.

Usage:
  python diagnose_baseline_run.py --output-dir analysis_outputs/final_direction_model_baseline
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose baseline run outputs.")
    parser.add_argument(
        "--output-dir",
        default="analysis_outputs/final_direction_model_baseline",
        help="Baseline output directory.",
    )
    return parser.parse_args()


def _majority_accuracy(labels: pd.Series) -> float:
    if labels.empty:
        return float("nan")
    counts = labels.value_counts()
    return float(counts.max() / counts.sum())


def main() -> None:
    args = _parse_args()
    out_dir = Path(args.output_dir)
    if not out_dir.exists():
        raise FileNotFoundError(f"Missing output dir: {out_dir}")

    rows = []
    for preds_path in sorted(out_dir.glob("direction_preds_h*.csv")):
        horizon = int(preds_path.stem.split("h")[-1])
        preds = pd.read_csv(preds_path)
        true_labels = preds["true_label"].astype(str)
        pred_labels = preds["pred_label"].astype(str)

        acc = float((true_labels == pred_labels).mean()) if len(preds) else float("nan")
        majority_acc = _majority_accuracy(true_labels)
        label_dist = true_labels.value_counts(normalize=True).to_dict()
        operable_share = float(preds["operable"].mean()) if "operable" in preds.columns else float("nan")

        rows.append({
            "horizon": horizon,
            "acc": acc,
            "majority_acc": majority_acc,
            "operable_share": operable_share,
            "label_share_down": float(label_dist.get("down", 0.0)),
            "label_share_flat": float(label_dist.get("flat", 0.0)),
            "label_share_up": float(label_dist.get("up", 0.0)),
        })

    summary = pd.DataFrame(rows).sort_values("horizon")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
