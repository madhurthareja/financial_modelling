import argparse
from pathlib import Path

import pandas as pd

from direction_pipeline import run_direction_pipeline


def _parse_args():
    parser = argparse.ArgumentParser(description="Run a MoE margin-threshold sweep from YAML config.")
    parser.add_argument(
        "--config",
        default="experiments/configs/moe_margin_sweep.yaml",
        help="Path to YAML config file.",
    )
    return parser.parse_args()


def _load_yaml(path: Path) -> dict:
    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            "PyYAML is required to run this sweep. Install with 'pip install pyyaml'."
        ) from exc
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _load_dataset(path: Path) -> pd.DataFrame:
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


def _format_delta(delta: float) -> str:
    return f"delta_{delta:.2f}".replace(".", "p")


def main():
    args = _parse_args()
    config_path = Path(args.config)
    cfg = _load_yaml(config_path)

    data_file = Path(cfg.get("data_file", ""))
    if not data_file.exists():
        raise FileNotFoundError(f"Data file not found: {data_file}")

    output_root = Path(cfg.get("output_root", "analysis_outputs/moe_margin_sweep"))
    output_root.mkdir(parents=True, exist_ok=True)

    base = cfg.get("base", {})
    sweep = cfg.get("sweep", {})
    deltas = sweep.get("prediction_margin_threshold", [])
    if not deltas:
        raise ValueError("No prediction_margin_threshold values found in sweep config.")

    df = _load_dataset(data_file)

    for delta in deltas:
        run_dir = output_root / _format_delta(float(delta))
        run_dir.mkdir(parents=True, exist_ok=True)
        pipeline_kwargs = dict(base)
        pipeline_kwargs["prediction_margin_threshold"] = float(delta)
        print(f"\nRunning delta={delta} -> {run_dir}...")
        run_direction_pipeline(
            df,
            run_dir,
            **pipeline_kwargs,
        )

    print("\nSweep complete.")


if __name__ == "__main__":
    main()
