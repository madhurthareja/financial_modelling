from __future__ import annotations

from pathlib import Path
import argparse
import json
import pandas as pd

from direction_pipeline import run_direction_pipeline


def _parse_args():
    parser = argparse.ArgumentParser(description="Sweep binary configs to maximize accuracy.")
    parser.add_argument("--data-file", default="nasdaq100_prices.csv", help="CSV file to load.")
    parser.add_argument(
        "--output-root",
        default="analysis_outputs/binary_accuracy_sweep",
        help="Root folder for sweep outputs.",
    )
    return parser.parse_args()


def _load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "date" not in df.columns and "timestamp" in df.columns:
        df = df.rename(columns={"timestamp": "date"})
    if "company" not in df.columns and "symbol" in df.columns:
        df = df.rename(columns={"symbol": "company"})
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if "company" in df.columns:
        df["company"] = df["company"].astype("category")
    return df


def _load_summary(output_dir: Path) -> dict:
    summary_path = output_dir / "run_summary.json"
    if not summary_path.exists():
        return {}
    with open(summary_path, "r") as fh:
        return json.load(fh)


def main():
    args = _parse_args()
    df = _load_data(args.data_file)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    base_kwargs = dict(
        horizons=(1, 5, 21, 63),
        n_lags=10,
        flat_threshold_strategy="atr_sqrt",
        flat_threshold_pct=0.1,
        atr_up_multiplier=0.6,
        atr_down_multiplier=0.5,
        prediction_margin_threshold=0.0,
        use_technical_indicators=True,
        use_event_features=False,
        aggregate_daily=True,
        binary_direction_only=True,
        binary_threshold_min=0.35,
        binary_threshold_max=0.65,
        binary_threshold_step=0.02,
        balance_classes=True,
    )

    sweep_configs = [
        {
            "name": "ens_sign_fixed",
            "model_type": "ensemble",
            "binary_zero_threshold": True,
            "binary_threshold_strategy": "fixed",
            "binary_decision_threshold": 0.5,
        },
        {
            "name": "ens_sign_opt",
            "model_type": "ensemble",
            "binary_zero_threshold": True,
            "binary_threshold_strategy": "optimize",
        },
        {
            "name": "ens_thresh_opt",
            "model_type": "ensemble",
            "binary_zero_threshold": False,
            "binary_threshold_strategy": "optimize",
        },
        {
            "name": "xgb_default_opt",
            "model_type": "xgboost",
            "binary_zero_threshold": True,
            "binary_threshold_strategy": "optimize",
        },
        {
            "name": "xgb_shallow_opt",
            "model_type": "xgboost",
            "binary_zero_threshold": True,
            "binary_threshold_strategy": "optimize",
            "xgb_learning_rate": 0.03,
            "xgb_n_estimators": 400,
            "xgb_max_depth": 4,
            "xgb_subsample": 0.8,
            "xgb_colsample_bytree": 0.8,
        },
        {
            "name": "xgb_default_unbalanced_opt",
            "model_type": "xgboost",
            "binary_zero_threshold": True,
            "binary_threshold_strategy": "optimize",
            "balance_classes": False,
        },
        {
            "name": "xgb_thresh_opt",
            "model_type": "xgboost",
            "binary_zero_threshold": False,
            "binary_threshold_strategy": "optimize",
        },
    ]

    summary_rows = []
    for cfg in sweep_configs:
        name = cfg["name"]
        output_dir = output_root / name
        output_dir.mkdir(parents=True, exist_ok=True)
        run_args = {k: v for k, v in cfg.items() if k != "name"}
        run_direction_pipeline(
            df,
            output_dir,
            **base_kwargs,
            **run_args,
        )
        summary = _load_summary(output_dir)
        metrics_summary = summary.get("metrics_summary", [])
        row = {
            "name": name,
            "model_type": cfg["model_type"],
            "binary_zero_threshold": cfg.get("binary_zero_threshold"),
            "binary_threshold_strategy": cfg.get("binary_threshold_strategy"),
            "balance_classes": cfg.get("balance_classes", base_kwargs["balance_classes"]),
        }
        for item in metrics_summary:
            horizon = int(item.get("horizon", 0))
            row[f"acc_h{horizon}"] = item.get("acc_test")
            row[f"f1_h{horizon}"] = item.get("f1_macro_test")
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_root / "binary_accuracy_sweep_summary.csv", index=False)
    print(f"Sweep complete. Summary written to {output_root / 'binary_accuracy_sweep_summary.csv'}")


if __name__ == "__main__":
    main()
