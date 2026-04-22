#!/usr/bin/env python3
"""Ground stock-pair relations from numeric price data.

This experiment asks a narrow question: can features derived only from market
data recover relation labels already present in the KG CSV?

It reports three tasks on ordered stock pairs:
- KG edge existence: can the model tell linked pairs from non-linked pairs?
- Competitor recovery: can it separate Competitor pairs from everything else?
- Relation-type recovery: can it classify the KG relation type, including NONE?

The script builds pairwise features from overlapping return histories and
evaluates a simple balanced logistic regression classifier.
"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PRICE_FILE = REPO_ROOT / "nasdaq100_prices.csv"
DEFAULT_RELATION_FILE = REPO_ROOT / "hn_entity_relation_kb_nasdaq.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "analysis_outputs" / "relation_grounding"
DEFAULT_WINDOWS = (63, 126, 252)


def _safe_float(value: Any) -> float:
    if value is None:
        return 0.0
    try:
        if pd.isna(value):
            return 0.0
    except Exception:
        pass
    try:
        return float(value)
    except Exception:
        return 0.0


def _safe_corr(left: pd.Series, right: pd.Series) -> float:
    if len(left) < 2 or len(right) < 2:
        return 0.0
    value = left.corr(right)
    return _safe_float(value)


def _safe_beta(x: pd.Series, y: pd.Series) -> float:
    if len(x) < 2 or len(y) < 2:
        return 0.0
    variance = float(np.var(x.to_numpy(dtype=float), ddof=0))
    if variance == 0.0:
        return 0.0
    covariance = float(np.cov(x.to_numpy(dtype=float), y.to_numpy(dtype=float), ddof=0)[0, 1])
    return covariance / variance


def _load_prices(price_file: Path) -> pd.DataFrame:
    df = pd.read_csv(price_file)
    required = {"timestamp", "open", "high", "low", "close", "volume", "symbol"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Price file is missing columns: {sorted(missing)}")

    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True, errors="coerce")
    out = out.dropna(subset=["timestamp", "symbol"])
    out["symbol"] = out["symbol"].astype(str)
    out["mid_price"] = out[["open", "high", "low", "close"]].mean(axis=1)
    out = out.sort_values(["symbol", "timestamp"]).reset_index(drop=True)
    out["log_return"] = out.groupby("symbol", observed=True)["mid_price"].transform(
        lambda series: np.log(series.replace(0, np.nan)).diff()
    )
    return out


def _load_relations(relation_file: Path, allowed_symbols: set[str]) -> pd.DataFrame:
    df = pd.read_csv(relation_file)
    required = {
        "from_company_name",
        "from_company_symbol",
        "relationship",
        "to_company_name",
        "to_company_symbol",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Relation file is missing columns: {sorted(missing)}")

    out = df.copy()
    out["from_company_symbol"] = out["from_company_symbol"].astype(str)
    out["to_company_symbol"] = out["to_company_symbol"].astype(str)
    out["relationship"] = out["relationship"].astype(str)
    out = out[
        out["from_company_symbol"].isin(allowed_symbols)
        & out["to_company_symbol"].isin(allowed_symbols)
    ].copy()
    out = out[out["from_company_symbol"] != out["to_company_symbol"]].copy()
    if out.empty:
        raise ValueError("No relation rows overlap with the price universe.")

    out["weight"] = pd.to_numeric(out["weight"], errors="coerce").fillna(0.0)
    out = out.sort_values(["weight"], ascending=False)
    out = out.drop_duplicates(["from_company_symbol", "to_company_symbol"], keep="first")
    return out.reset_index(drop=True)


def _build_price_pivot(prices: pd.DataFrame, cutoff_timestamp: pd.Timestamp) -> pd.DataFrame:
    history = prices[prices["timestamp"] <= cutoff_timestamp].copy()
    if history.empty:
        raise ValueError("No price history remains after applying the cutoff date.")

    pivot = history.pivot(index="timestamp", columns="symbol", values="log_return").sort_index()
    pivot = pivot.dropna(axis=1, how="all")
    return pivot


def _pair_feature_block(window_frame: pd.DataFrame, symbol_left: str, symbol_right: str, window: int) -> dict[str, float]:
    aligned = window_frame[[symbol_left, symbol_right]].dropna()

    if len(aligned) < 5:
        return {f"w{window}_n_obs": float(len(aligned))}

    left_aligned = aligned[symbol_left]
    right_aligned = aligned[symbol_right]
    spread = left_aligned - right_aligned
    normalized_price = aligned.copy()
    normalized_price[symbol_left] = normalized_price[symbol_left].cumsum()
    normalized_price[symbol_right] = normalized_price[symbol_right].cumsum()
    normalized_price = normalized_price.subtract(normalized_price.iloc[0])

    lead_1 = _safe_corr(left_aligned.shift(1), right_aligned)
    lag_1 = _safe_corr(left_aligned, right_aligned.shift(1))
    lead_5 = _safe_corr(left_aligned.shift(5), right_aligned)
    lag_5 = _safe_corr(left_aligned, right_aligned.shift(5))

    return {
        f"w{window}_n_obs": float(len(aligned)),
        f"w{window}_return_corr": _safe_corr(left_aligned, right_aligned),
        f"w{window}_abs_return_corr": _safe_corr(left_aligned.abs(), right_aligned.abs()),
        f"w{window}_same_sign_rate": float((np.sign(left_aligned) == np.sign(right_aligned)).mean()),
        f"w{window}_mean_ret_gap": float(left_aligned.mean() - right_aligned.mean()),
        f"w{window}_spread_mean": float(spread.mean()),
        f"w{window}_spread_std": float(spread.std(ddof=0)),
        f"w{window}_vol_ratio": float(left_aligned.std(ddof=0) / (right_aligned.std(ddof=0) + 1e-9)),
        f"w{window}_beta_left_on_right": _safe_beta(left_aligned, right_aligned),
        f"w{window}_beta_right_on_left": _safe_beta(right_aligned, left_aligned),
        f"w{window}_lead_corr_1": lead_1,
        f"w{window}_lag_corr_1": lag_1,
        f"w{window}_lead_lag_asym_1": lead_1 - lag_1,
        f"w{window}_lead_corr_5": lead_5,
        f"w{window}_lag_corr_5": lag_5,
        f"w{window}_lead_lag_asym_5": lead_5 - lag_5,
        f"w{window}_level_corr": _safe_corr(normalized_price[symbol_left], normalized_price[symbol_right]),
        f"w{window}_cum_return_gap": float(
            normalized_price[symbol_left].iloc[-1] - normalized_price[symbol_right].iloc[-1]
        ),
    }


def _build_pair_feature_row(
    pivot: pd.DataFrame,
    symbol_left: str,
    symbol_right: str,
    windows: tuple[int, ...],
) -> dict[str, float]:
    if symbol_left not in pivot.columns or symbol_right not in pivot.columns:
        return {}

    aligned = pivot[[symbol_left, symbol_right]].dropna()
    if len(aligned) < 20:
        return {}

    features: dict[str, float] = {
        "pair_overlap_days": float(len(aligned)),
        "pair_first_last_gap": float(aligned.index[-1].value - aligned.index[0].value),
    }

    for window in windows:
        window_frame = aligned.tail(window)
        features.update(_pair_feature_block(window_frame, symbol_left, symbol_right, window))

    return features


def _build_pair_frame(
    pivot: pd.DataFrame,
    relation_lookup: dict[tuple[str, str], str],
    windows: tuple[int, ...],
) -> pd.DataFrame:
    symbols = list(pivot.columns)
    rows: list[dict[str, Any]] = []

    for symbol_left, symbol_right in product(symbols, repeat=2):
        if symbol_left == symbol_right:
            continue
        features = _build_pair_feature_row(pivot, symbol_left, symbol_right, windows)
        if not features:
            continue
        label = relation_lookup.get((symbol_left, symbol_right), "NONE")
        row = {
            "from_symbol": symbol_left,
            "to_symbol": symbol_right,
            "relation_label": label,
            "is_edge": int(label != "NONE"),
            "is_competitor": int(label == "Competitor"),
        }
        row.update(features)
        rows.append(row)

    if not rows:
        raise ValueError("No pair rows could be built from the price pivot.")

    frame = pd.DataFrame(rows)
    feature_cols = [column for column in frame.columns if column.startswith("w") or column.startswith("pair_")]
    frame[feature_cols] = frame[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return frame


def _fit_binary_task(
    frame: pd.DataFrame,
    label_column: str,
    positive_value: int | str,
    random_state: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    y = (frame[label_column] == positive_value).astype(int)
    if y.nunique() < 2:
        raise ValueError(f"Binary task '{label_column}' has only one class after filtering.")

    feature_columns = [column for column in frame.columns if column.startswith("w") or column.startswith("pair_")]
    X = frame[feature_columns]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=random_state,
        stratify=y,
    )

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=4000,
                    class_weight="balanced",
                    solver="lbfgs",
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    metrics: dict[str, Any] = {
        "task": label_column,
        "positive_value": positive_value,
        "n_samples": int(len(frame)),
        "positive_rate": float(y.mean()),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "f1_macro": float(f1_score(y_test, predictions, average="macro")),
        "f1_positive": float(f1_score(y_test, predictions, pos_label=1)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "average_precision": float(average_precision_score(y_test, probabilities)),
    }

    preview = X_test.copy().reset_index(drop=True)
    preview["truth"] = y_test.to_numpy()
    preview["pred"] = predictions
    preview["probability"] = probabilities
    return metrics, preview


def _fit_multiclass_task(
    frame: pd.DataFrame,
    random_state: int,
    min_type_support: int,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    relation_counts = frame[frame["relation_label"] != "NONE"]["relation_label"].value_counts()
    frequent_labels = relation_counts[relation_counts >= min_type_support].index.tolist()
    if not frequent_labels:
        raise ValueError("No relation types meet the minimum support threshold.")

    multiclass_frame = frame.copy()
    multiclass_frame["multiclass_label"] = multiclass_frame["relation_label"].where(
        multiclass_frame["relation_label"].isin(frequent_labels),
        other="OTHER_KG_RELATION",
    )

    label_counts = multiclass_frame["multiclass_label"].value_counts()
    if label_counts.min() < 2:
        raise ValueError("Multiclass task became too small after collapsing rare labels.")

    feature_columns = [column for column in frame.columns if column.startswith("w") or column.startswith("pair_")]
    X = multiclass_frame[feature_columns]
    y = multiclass_frame["multiclass_label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=random_state,
        stratify=y,
    )

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=6000,
                    class_weight="balanced",
                    solver="lbfgs",
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)
    classes = list(model.named_steps["clf"].classes_)

    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
    report_rows: list[dict[str, Any]] = []
    for label, values in report.items():
        if isinstance(values, dict):
            report_rows.append(
                {
                    "label": label,
                    "precision": values.get("precision", 0.0),
                    "recall": values.get("recall", 0.0),
                    "f1_score": values.get("f1-score", 0.0),
                    "support": values.get("support", 0.0),
                }
            )

    score_frame = multiclass_frame.loc[X_test.index, ["from_symbol", "to_symbol"]].copy().reset_index(drop=True)
    score_frame["truth"] = y_test.to_numpy()
    score_frame["pred"] = predictions
    score_frame["pred_probability"] = probabilities.max(axis=1)
    for idx, label in enumerate(classes):
        score_frame[f"prob_{label}"] = probabilities[:, idx]

    metrics: dict[str, Any] = {
        "task": "multiclass_relation_type",
        "n_samples": int(len(multiclass_frame)),
        "n_classes": int(len(classes)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "f1_macro": float(f1_score(y_test, predictions, average="macro")),
        "f1_weighted": float(f1_score(y_test, predictions, average="weighted")),
        "relation_type_support_threshold": int(min_type_support),
        "classes": ",".join(classes),
    }

    return metrics, pd.DataFrame(report_rows), score_frame


def _write_markdown_report(
    output_dir: Path,
    metrics_rows: list[dict[str, Any]],
    pair_frame: pd.DataFrame,
    competitor_scores: pd.DataFrame,
) -> None:
    edge_row = next(row for row in metrics_rows if row["task"] == "is_edge")
    competitor_row = next(row for row in metrics_rows if row["task"] == "is_competitor")
    multiclass_row = next(row for row in metrics_rows if row["task"] == "multiclass_relation_type")

    top_competitor_hits = competitor_scores.sort_values("prob_Competitor", ascending=False).head(10)
    top_competitor_hits = top_competitor_hits[["from_symbol", "to_symbol", "truth", "pred", "prob_Competitor"]]

    table_header = "| from_symbol | to_symbol | truth | pred | prob_Competitor |"
    table_separator = "| --- | --- | --- | --- | --- |"
    table_rows = [table_header, table_separator]
    for _, row in top_competitor_hits.iterrows():
        table_rows.append(
            "| "
            + " | ".join(
                [
                    str(row["from_symbol"]),
                    str(row["to_symbol"]),
                    str(row["truth"]),
                    str(row["pred"]),
                    f"{float(row['prob_Competitor']):.6f}",
                ]
            )
            + " |"
        )

    lines = [
        "# Relation Grounding Report",
        "",
        "This experiment checks whether price-derived features can recover KG edges and relation types.",
        "",
        f"- Ordered pairs evaluated: {len(pair_frame):,}",
        f"- Positive KG edges in sample: {int(pair_frame['is_edge'].sum()):,}",
        f"- Competitor pairs in sample: {int(pair_frame['is_competitor'].sum()):,}",
        "",
        "## Binary edge recovery",
        f"- Accuracy: {edge_row['accuracy']:.4f}",
        f"- Macro F1: {edge_row['f1_macro']:.4f}",
        f"- ROC AUC: {edge_row['roc_auc']:.4f}",
        f"- Average precision: {edge_row['average_precision']:.4f}",
        "",
        "## Competitor recovery",
        f"- Accuracy: {competitor_row['accuracy']:.4f}",
        f"- Macro F1: {competitor_row['f1_macro']:.4f}",
        f"- ROC AUC: {competitor_row['roc_auc']:.4f}",
        f"- Average precision: {competitor_row['average_precision']:.4f}",
        "",
        "## Relation-type recovery",
        f"- Accuracy: {multiclass_row['accuracy']:.4f}",
        f"- Macro F1: {multiclass_row['f1_macro']:.4f}",
        f"- Weighted F1: {multiclass_row['f1_weighted']:.4f}",
        f"- Classes: {multiclass_row['classes']}",
        "",
        "## Top competitor predictions",
        *table_rows,
        "",
    ]

    (output_dir / "relation_grounding_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Ground KG relations from numeric stock-pair features.")
    parser.add_argument("--price-file", type=Path, default=DEFAULT_PRICE_FILE)
    parser.add_argument("--relation-file", type=Path, default=DEFAULT_RELATION_FILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--train-fraction", type=float, default=0.7, help="Fraction of dates used to define the feature cutoff.")
    parser.add_argument("--windows", default=",".join(str(window) for window in DEFAULT_WINDOWS), help="Comma-separated trailing windows for pair features.")
    parser.add_argument("--min-type-support", type=int, default=20, help="Minimum positive support required for a relation type in the multiclass task.")
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    windows = tuple(sorted({int(value) for value in args.windows.split(",") if value.strip()}))
    if not windows:
        raise ValueError("At least one trailing window must be provided.")

    prices = _load_prices(args.price_file)
    relation_symbols = set(prices["symbol"].astype(str).unique())
    relations = _load_relations(args.relation_file, relation_symbols)

    date_values = sorted(prices["timestamp"].dropna().unique())
    if len(date_values) < 10:
        raise ValueError("Not enough trading dates to run the grounding experiment.")
    cutoff_index = max(1, min(len(date_values) - 1, int(len(date_values) * float(args.train_fraction))))
    cutoff_timestamp = pd.Timestamp(date_values[cutoff_index - 1])

    pivot = _build_price_pivot(prices, cutoff_timestamp)
    relation_lookup = {
        (row.from_company_symbol, row.to_company_symbol): row.relationship for row in relations.itertuples(index=False)
    }

    pair_frame = _build_pair_frame(pivot, relation_lookup, windows)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    pair_frame.to_csv(output_dir / "relation_grounding_pair_features.csv", index=False)

    edge_metrics, edge_preview = _fit_binary_task(pair_frame, "is_edge", 1, args.random_state)
    competitor_metrics, competitor_preview = _fit_binary_task(pair_frame, "is_competitor", 1, args.random_state)
    multiclass_metrics, multiclass_report, multiclass_scores = _fit_multiclass_task(
        pair_frame,
        random_state=args.random_state,
        min_type_support=args.min_type_support,
    )

    metrics_rows = [edge_metrics, competitor_metrics, multiclass_metrics]
    pd.DataFrame(metrics_rows).to_csv(output_dir / "relation_grounding_metrics.csv", index=False)
    multiclass_report.to_csv(output_dir / "relation_grounding_multiclass_report.csv", index=False)
    multiclass_scores.to_csv(output_dir / "relation_grounding_multiclass_test_scores.csv", index=False)

    edge_preview.to_csv(output_dir / "relation_grounding_edge_test_preview.csv", index=False)
    competitor_preview.to_csv(output_dir / "relation_grounding_competitor_test_preview.csv", index=False)

    competitor_scores = multiclass_scores.copy()
    if "prob_Competitor" in competitor_scores.columns:
        competitor_scores = competitor_scores.sort_values("prob_Competitor", ascending=False)
    competitor_scores.to_csv(output_dir / "relation_grounding_competitor_scores.csv", index=False)

    _write_markdown_report(output_dir, metrics_rows, pair_frame, competitor_scores)

    print("Relation grounding summary")
    for row in metrics_rows:
        print(
            f"- {row['task']}: accuracy={row['accuracy']:.4f}, macro_f1={row['f1_macro']:.4f}"
            + (f", roc_auc={row['roc_auc']:.4f}" if 'roc_auc' in row else "")
        )
    print(f"Outputs written to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())