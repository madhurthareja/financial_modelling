import argparse
from pathlib import Path
import json

import pandas as pd


def _parse_args():
    parser = argparse.ArgumentParser(description="Compare binary vs multi-class MoE runs.")
    parser.add_argument("--binary", required=True, help="Path to binary run_summary.json.")
    parser.add_argument("--multiclass", required=True, help="Path to multi-class run_summary.json.")
    parser.add_argument(
        "--output",
        default="analysis_outputs/moe_binary_vs_multiclass_compare.csv",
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
    binary = _load_summary(Path(args.binary)).add_prefix("binary_")
    multi = _load_summary(Path(args.multiclass)).add_prefix("multiclass_")

    compare = multi.join(binary, how="outer")
    compare["acc_delta"] = compare["binary_acc_test"] - compare["multiclass_acc_test"]
    compare["f1_delta"] = compare["binary_f1_macro_test"] - compare["multiclass_f1_macro_test"]
    compare["operable_share_delta"] = compare["binary_operable_share"] - compare["multiclass_operable_share"]
    compare["operable_accuracy_delta"] = compare["binary_operable_accuracy"] - compare["multiclass_operable_accuracy"]

    compare = compare.reset_index().rename(columns={"index": "horizon"})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    compare.to_csv(output, index=False)
    print("Wrote:", output)


if __name__ == "__main__":
    main()
