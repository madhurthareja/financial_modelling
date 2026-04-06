import argparse
from pathlib import Path

import pandas as pd


def _parse_args():
    parser = argparse.ArgumentParser(description="Analyze MoE bucket confusion and class balance.")
    parser.add_argument(
        "--output-dir",
        required=True,
        help="MoE run output directory containing direction_preds_h*.csv files.",
    )
    return parser.parse_args()


def _load_preds(output_dir: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(output_dir.glob("direction_preds_h*.csv")):
        df = pd.read_csv(path)
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No direction_preds_h*.csv found in {output_dir}")
    return pd.concat(frames, ignore_index=True)


def _confusion_matrix(df: pd.DataFrame) -> pd.DataFrame:
    labels = ["down", "flat", "up"]
    piv = (
        df.groupby(["true_label", "pred_label"]).size().unstack(fill_value=0).reindex(index=labels, columns=labels, fill_value=0)
    )
    return piv


def main():
    args = _parse_args()
    output_dir = Path(args.output_dir)
    preds = _load_preds(output_dir)

    if "cap_bucket" not in preds.columns:
        raise ValueError("cap_bucket column not found in predictions; ensure MoE outputs are used.")

    confusion_rows = []
    balance_rows = []

    for (bucket, horizon), group in preds.groupby(["cap_bucket", "horizon"], dropna=False):
        cm = _confusion_matrix(group)
        total = cm.values.sum()
        cm_norm = cm / total if total > 0 else cm
        for true_label in cm_norm.index:
            for pred_label in cm_norm.columns:
                confusion_rows.append({
                    "cap_bucket": bucket,
                    "horizon": int(horizon),
                    "true_label": true_label,
                    "pred_label": pred_label,
                    "count": int(cm.loc[true_label, pred_label]),
                    "share": float(cm_norm.loc[true_label, pred_label]) if total > 0 else 0.0,
                })

        label_counts = group["true_label"].value_counts(normalize=True)
        for label, share in label_counts.items():
            balance_rows.append({
                "cap_bucket": bucket,
                "horizon": int(horizon),
                "true_label": label,
                "share": float(share),
            })

    conf_df = pd.DataFrame(confusion_rows)
    balance_df = pd.DataFrame(balance_rows)

    conf_df.to_csv(output_dir / "moe_bucket_confusion_summary.csv", index=False)
    balance_df.to_csv(output_dir / "moe_bucket_label_balance.csv", index=False)

    print("Wrote:", output_dir / "moe_bucket_confusion_summary.csv")
    print("Wrote:", output_dir / "moe_bucket_label_balance.csv")


if __name__ == "__main__":
    main()
