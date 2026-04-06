import argparse
from pathlib import Path
import json

import pandas as pd


def _parse_args():
    parser = argparse.ArgumentParser(description="Compare hard vs soft MoE runs.")
    parser.add_argument(
        "--hard-run",
        required=True,
        help="Path to hard-gated MoE run_summary.json.",
    )
    parser.add_argument(
        "--soft-run",
        required=True,
        help="Path to soft-gated MoE run_summary.json.",
    )
    parser.add_argument(
        "--output",
        default="analysis_outputs/moe_hard_vs_soft_compare.csv",
        help="Output CSV path.",
    )
    return parser.parse_args()


def _load_summary(path: Path) -> pd.DataFrame:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    metrics = pd.DataFrame(data.get("metrics_summary", []))
    metrics = metrics.set_index("horizon")

    oper = pd.DataFrame(data.get("operability_summary", []))
    oper = oper.set_index("horizon")

    merged = metrics.join(oper, how="outer")
    return merged


def main():
    args = _parse_args()
    hard_path = Path(args.hard_run)
    soft_path = Path(args.soft_run)

    hard = _load_summary(hard_path)
    soft = _load_summary(soft_path)

    hard = hard.add_prefix("hard_")
    soft = soft.add_prefix("soft_")

    compare = hard.join(soft, how="outer")
    compare["acc_delta"] = compare["soft_acc_test"] - compare["hard_acc_test"]
    compare["f1_delta"] = compare["soft_f1_macro_test"] - compare["hard_f1_macro_test"]
    compare["operable_share_delta"] = compare["soft_operable_share"] - compare["hard_operable_share"]
    compare["operable_accuracy_delta"] = compare["soft_operable_accuracy"] - compare["hard_operable_accuracy"]

    compare = compare.reset_index().rename(columns={"index": "horizon"})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    compare.to_csv(output, index=False)

    print("Wrote:", output)


if __name__ == "__main__":
    main()
