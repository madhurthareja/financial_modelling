#!/usr/bin/env python3
"""
Estimate causal effect of bigram spikes on directional outcomes using DoWhy.

Workflow:
- Load asset_events_df_v2.csv (price + company/date)
- Aggregate to daily OHLCV and add technical indicators
- Build directional labels for horizons (1,5,21,63) using ATR-based thresholds
- Load top-N bigrams from rg_global_bigram_pmi_filtered.csv
- Parse events_data.csv and count bigram occurrences per company/date
- Create treatment = (bigram_count_lag1 > company-specific median)
- Estimate causal effect with DoWhy (backdoor linear regression)

Usage:
  python scm_dowhy_bigrams.py \
    --asset asset_events_df_v2.csv \
    --events events_data.csv \
    --bigrams rg_global_bigram_pmi_filtered.csv \
    --top-n 50
"""

from __future__ import annotations

import argparse
import ast
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

try:
    from dowhy import CausalModel
except Exception:
    CausalModel = None

from direction_pipeline import (
    DirectionConfig,
    TECH_FEATURES,
    _aggregate_daily,
    _add_technical_indicators,
    _compute_flat_threshold_series,
    _ensure_price_col,
    _label_direction,
    _sort_df,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DoWhy SCM for bigram spike treatment.")
    parser.add_argument("--asset", default="asset_events_df_v2.csv", help="Asset data CSV.")
    parser.add_argument("--events", default="events_data.csv", help="Events data CSV.")
    parser.add_argument("--bigrams", default="rg_global_bigram_pmi_filtered.csv", help="Filtered bigram list.")
    parser.add_argument("--top-n", type=int, default=50, help="Top-N bigrams to use.")
    parser.add_argument(
        "--treat-quantile",
        type=float,
        default=0.8,
        help="Per-company quantile for spike threshold (0-1).",
    )
    parser.add_argument("--output", default="analysis_outputs/scm_bigrams_effects.csv", help="Output CSV.")
    parser.add_argument(
        "--method",
        default="backdoor.propensity_score_weighting",
        help="DoWhy estimation method (e.g., backdoor.linear_regression).",
    )
    parser.add_argument(
        "--bootstrap",
        action="store_true",
        help="Run bootstrap refuter to get uncertainty estimates.",
    )
    parser.add_argument(
        "--bootstrap-iters",
        type=int,
        default=200,
        help="Number of bootstrap simulations (if enabled).",
    )
    parser.add_argument("--debug", action="store_true", help="Print debug stats for bigram coverage.")
    return parser.parse_args()


def _normalize_company(name: str) -> str:
    if not isinstance(name, str):
        return ""
    s = name.lower().strip()
    s = re.sub(r"[.,]", "", s)
    s = re.sub(r"\s+", " ", s)
    for suffix in ("inc", "incorporated", "corp", "corporation", "ltd", "limited", "plc"):
        s = re.sub(rf"\b{suffix}\b", "", s).strip()
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _parse_companies(cell: str) -> List[str]:
    if pd.isna(cell):
        return []
    if isinstance(cell, list):
        return cell
    try:
        parsed = ast.literal_eval(cell)
        if isinstance(parsed, (list, tuple)):
            return list(parsed)
        return [str(parsed)]
    except Exception:
        s = str(cell).strip("[]() ")
        parts = [p.strip(" '\"") for p in re.split(r",\s*(?![^()]*\))", s) if p.strip()]
        return parts


def _count_bigrams(text: str, bigrams: List[str]) -> Dict[str, int]:
    t = str(text).lower()
    return {bg: t.count(bg) for bg in bigrams}


def _build_bigram_daily(events_path: Path, bigrams: List[str]) -> pd.DataFrame:
    df = pd.read_csv(events_path)
    df["published_date"] = pd.to_datetime(df.get("published_date"), errors="coerce")
    df["date"] = df["published_date"].dt.floor("D")
    df["text"] = df.get("title", "").fillna("").astype(str) + ". " + df.get("summary", "").fillna("").astype(str)
    df["companies_list"] = df.get("companies").apply(_parse_companies)

    counts = df["text"].apply(lambda t: _count_bigrams(t, bigrams))
    counts_df = pd.DataFrame(list(counts))
    counts_df = counts_df.fillna(0).astype(int)
    counts_df["bigram_total"] = counts_df.sum(axis=1)

    df = pd.concat([df[["date", "companies_list"]], counts_df[["bigram_total"]]], axis=1)
    df = df.explode("companies_list").rename(columns={"companies_list": "company"})
    df = df.dropna(subset=["company", "date"])
    df["company_norm"] = df["company"].astype(str).apply(_normalize_company)

    daily = (
        df.groupby(["company_norm", "date"], observed=True)["bigram_total"]
        .sum()
        .reset_index()
    )
    return daily


def _build_bigram_daily_from_asset(asset_path: Path, bigrams: List[str]) -> pd.DataFrame:
    df = pd.read_csv(asset_path, low_memory=False)
    df["date"] = pd.to_datetime(df.get("date"), errors="coerce").dt.floor("D")
    df["text"] = df.get("title", "").fillna("").astype(str) + ". " + df.get("summary", "").fillna("").astype(str)
    df["company_norm"] = df.get("company").astype(str).apply(_normalize_company)

    counts = df["text"].apply(lambda t: _count_bigrams(t, bigrams))
    counts_df = pd.DataFrame(list(counts))
    counts_df = counts_df.fillna(0).astype(int)
    counts_df["bigram_total"] = counts_df.sum(axis=1)

    df = pd.concat([df[["date", "company_norm"]], counts_df[["bigram_total"]]], axis=1)
    df = df.dropna(subset=["company_norm", "date"])

    daily = (
        df.groupby(["company_norm", "date"], observed=True)["bigram_total"]
        .sum()
        .reset_index()
    )
    return daily


def _build_direction_labels(df: pd.DataFrame, horizons: List[int], company_col: str) -> Dict[int, pd.DataFrame]:
    cfg = DirectionConfig(
        horizons=tuple(horizons),
        price_col="ohlc_avg",
        company_col=company_col,
        date_col="date",
        flat_threshold_pct=0.1,
        flat_threshold_strategy="atr_sqrt",
        atr_threshold_multiplier=0.5,
        atr_up_multiplier=0.6,
        atr_down_multiplier=0.5,
        use_technical_indicators=True,
    )

    working = _aggregate_daily(df, cfg)
    working = _ensure_price_col(working, cfg.price_col)
    working = _sort_df(working, cfg.company_col, cfg.date_col)
    working = _add_technical_indicators(working, cfg)

    out = {}
    for h in horizons:
        frames = []
        for comp in working[cfg.company_col].dropna().unique():
            cdf = working[working[cfg.company_col] == comp].reset_index(drop=True)
            if len(cdf) < h + 30:
                continue
            s = cdf[cfg.price_col].astype(float)
            target = s.shift(-h)
            thresholds = _compute_flat_threshold_series(cdf, cfg, h)
            y = _label_direction(base=s, future=target, thresholds=thresholds, min_threshold=cfg.flat_threshold_pct)
            tmp = cdf[[cfg.company_col, cfg.date_col] + [c for c in TECH_FEATURES if c in cdf.columns]].copy()
            tmp["y"] = y
            frames.append(tmp)
        out[h] = pd.concat(frames, ignore_index=True).dropna()
    return out


def _company_threshold(series: pd.Series, quantile: float) -> float:
    q = float(np.clip(quantile, 0.0, 1.0))
    val = series.quantile(q)
    if np.isnan(val):
        return 0.0
    return float(val)


def _build_treatment(series: pd.Series, quantile: float) -> pd.Series:
    thr = _company_threshold(series, quantile)
    treat = (series > thr).astype(int)
    if treat.nunique() >= 2:
        return treat
    for q in (0.9, 0.95):
        thr = _company_threshold(series, q)
        treat = (series > thr).astype(int)
        if treat.nunique() >= 2:
            return treat
    return pd.Series(0, index=series.index, dtype=int)


def _estimate_effect(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    confounders: List[str],
    method_name: str,
    run_bootstrap: bool,
    n_bootstrap: int,
) -> Dict[str, float]:
    if CausalModel is None:
        raise ImportError("dowhy is not installed. Install with 'pip install dowhy'.")

    graph = "digraph{" + ";".join([f"{c} -> {treatment};{c} -> {outcome}" for c in confounders]) + f";{treatment} -> {outcome}" + "}"

    model = CausalModel(
        data=df,
        treatment=treatment,
        outcome=outcome,
        graph=graph,
    )
    estimand = model.identify_effect(proceed_when_unidentifiable=True)
    estimate = model.estimate_effect(estimand, method_name=method_name)

    stderr = float(getattr(estimate, "stderr", np.nan))
    p_value = float(getattr(estimate, "p_value", np.nan))

    if run_bootstrap:
        try:
            refute = model.refute_estimate(
                estimand,
                estimate,
                method_name="bootstrap_refuter",
                num_simulations=int(n_bootstrap),
            )
            stderr = float(getattr(refute, "stderr", stderr))
            p_value = float(getattr(refute, "p_value", p_value))
        except Exception as exc:
            print("Bootstrap refuter failed:", exc)

    return {
        "ate": float(estimate.value),
        "stderr": stderr,
        "p_value": p_value,
    }


def main() -> None:
    args = _parse_args()
    asset_path = Path(args.asset)
    events_path = Path(args.events)
    bigram_path = Path(args.bigrams)

    asset_df = pd.read_csv(asset_path, parse_dates=["date"], low_memory=False)
    asset_df["company_norm"] = asset_df["company"].astype(str).apply(_normalize_company)
    asset_df["company_norm"] = asset_df["company_norm"].astype("category")

    bigrams_df = pd.read_csv(bigram_path)
    bigrams = bigrams_df["bigram"].astype(str).str.lower().head(args.top_n).tolist()

    bigram_daily = _build_bigram_daily(events_path, bigrams)
    if bigram_daily["bigram_total"].sum() == 0:
        print("Bigram counts from events_data.csv are all zero; falling back to asset_events_df_v2.csv text.")
        bigram_daily = _build_bigram_daily_from_asset(asset_path, bigrams)
    if args.debug:
        total = float(bigram_daily["bigram_total"].sum())
        nonzero_share = float((bigram_daily["bigram_total"] > 0).mean()) if len(bigram_daily) else 0.0
        print("Debug bigram_total sum:", total)
        print("Debug bigram_total nonzero share:", nonzero_share)
        print("Debug top bigram_total rows:\n", bigram_daily.sort_values("bigram_total", ascending=False).head(5).to_string(index=False))

    horizons = [1, 5, 21, 63]
    labeled = _build_direction_labels(asset_df, horizons, company_col="company_norm")

    results = []
    for h in horizons:
        df_h = labeled[h].merge(bigram_daily, on=["company_norm", "date"], how="left")
        if args.debug:
            merge_nonnull = float(df_h["bigram_total"].notna().mean()) if len(df_h) else 0.0
            print(f"Debug H{h} merge non-null share: {merge_nonnull:.4f}")
            if merge_nonnull == 0.0:
                labeled_companies = sorted(df_h["company_norm"].dropna().unique().tolist())
                bigram_companies = sorted(bigram_daily["company_norm"].dropna().unique().tolist())
                labeled_dates = df_h["date"].dropna()
                bigram_dates = bigram_daily["date"].dropna()
                print("Debug labeled companies:", labeled_companies)
                print("Debug bigram companies:", bigram_companies)
                if not labeled_dates.empty and not bigram_dates.empty:
                    print("Debug labeled date range:", labeled_dates.min(), "to", labeled_dates.max())
                    print("Debug bigram date range:", bigram_dates.min(), "to", bigram_dates.max())
        df_h["bigram_total"] = df_h["bigram_total"].fillna(0.0)

        df_h["bigram_total_lag1"] = df_h.groupby("company_norm")["bigram_total"].shift(1).fillna(0.0)
        df_h["treat"] = (
            df_h.groupby("company_norm")["bigram_total_lag1"]
            .transform(lambda s: _build_treatment(s, args.treat_quantile))
            .astype(int)
        )
        if args.debug:
            treat_rate_dbg = float(df_h["treat"].mean()) if len(df_h) else np.nan
            lag_nonzero = float((df_h["bigram_total_lag1"] > 0).mean()) if len(df_h) else np.nan
            print(f"Debug H{h} treat_rate={treat_rate_dbg:.4f}, lag_nonzero={lag_nonzero:.4f}")

        df_h["outcome_up"] = (df_h["y"] == 1).astype(int)

        confounders = [c for c in TECH_FEATURES if c in df_h.columns]
        df_clean = df_h.dropna(subset=confounders + ["treat", "outcome_up"]).copy()
        treat_rate = float(df_clean["treat"].mean()) if len(df_clean) else np.nan
        outcome_rate = float(df_clean["outcome_up"].mean()) if len(df_clean) else np.nan
        if df_clean["treat"].nunique() < 2:
            effect = {"ate": np.nan, "stderr": np.nan, "p_value": np.nan}
        else:
            effect = _estimate_effect(
                df_clean,
                "treat",
                "outcome_up",
                confounders,
                args.method,
                args.bootstrap,
                args.bootstrap_iters,
            )
        results.append({
            "horizon": h,
            "treatment": "bigram_spike_lag1",
            "outcome": "up_direction",
            "n_rows": int(len(df_clean)),
            "treat_rate": treat_rate,
            "outcome_rate": outcome_rate,
            **effect,
        })

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(out_path, index=False)
    print("Wrote", out_path)
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    main()
