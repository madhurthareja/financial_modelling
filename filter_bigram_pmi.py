#!/usr/bin/env python3
"""
Filter and rank global bigram PMI/NPMI outputs.

Usage:
  python filter_bigram_pmi.py \
    --input rg_global_bigram_pmi.csv \
    --min-count 10 \
    --min-npmi 0.1 \
    --output rg_global_bigram_pmi_filtered.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filter bigram PMI/NPMI outputs.")
    parser.add_argument("--input", default="rg_global_bigram_pmi.csv", help="Input CSV path.")
    parser.add_argument("--output", default="rg_global_bigram_pmi_filtered.csv", help="Output CSV path.")
    parser.add_argument("--min-count", type=int, default=10, help="Minimum bigram count.")
    parser.add_argument("--min-npmi", type=float, default=0.1, help="Minimum NPMI threshold.")
    parser.add_argument("--top", type=int, default=5000, help="Keep top-N rows by score.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Missing input file: {input_path}")

    chunks = []
    for chunk in pd.read_csv(input_path, chunksize=200000):
        chunk["count"] = pd.to_numeric(chunk.get("count"), errors="coerce")
        chunk["npmi"] = pd.to_numeric(chunk.get("npmi"), errors="coerce")
        chunk = chunk.dropna(subset=["count", "npmi"])
        chunk = chunk[(chunk["count"] >= args.min_count) & (chunk["npmi"] >= args.min_npmi)]
        if chunk.empty:
            continue
        chunk["score"] = chunk["npmi"] * chunk["count"]
        chunks.append(chunk)

    if not chunks:
        raise RuntimeError("No rows matched the filters. Try lowering thresholds.")

    df = pd.concat(chunks, ignore_index=True)
    df = df.sort_values(["score", "npmi", "count"], ascending=[False, False, False])
    if args.top > 0:
        df = df.head(args.top)

    out_path = Path(args.output)
    df.to_csv(out_path, index=False)
    print("Wrote", out_path)
    print(df.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
