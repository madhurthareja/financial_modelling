from pathlib import Path
import argparse
import os
import pandas as pd
from direction_pipeline import run_direction_pipeline


def _parse_args():
    parser = argparse.ArgumentParser(description="Run the directional forecasting pipeline.")
    parser.add_argument(
        "--data-file",
        default="asset_events_df_v2.csv",
        help="CSV file to load (default: asset_events_df_v2.csv).",
    )
    parser.add_argument(
        "--model-type",
        default="ensemble",
        choices=["logistic", "random_forest", "ensemble", "xgboost", "tcn", "moe"],
        help="Which classifier to train. TCN requires PyTorch to be installed.",
    )
    parser.add_argument(
        "--moe-expert-model",
        default="ensemble",
        choices=["logistic", "random_forest", "ensemble", "xgboost", "tcn"],
        help="Base model for MoE experts (used when model_type='moe').",
    )
    parser.add_argument(
        "--moe-cap-map-path",
        default=None,
        help="CSV path with company->market cap or cap bucket mapping.",
    )
    parser.add_argument(
        "--moe-cap-bucket-col",
        default="cap_bucket",
        help="Column name for cap buckets in the mapping CSV or dataset.",
    )
    parser.add_argument(
        "--moe-cap-value-col",
        default="market_cap",
        help="Column name for numeric market cap values in the mapping CSV.",
    )
    parser.add_argument(
        "--moe-cap-bins",
        type=int,
        default=3,
        help="Number of cap buckets to build when using numeric market cap values.",
    )
    parser.add_argument(
        "--moe-bucket-type",
        default="cap",
        choices=["cap", "volatility"],
        help="Bucket type for MoE: cap or volatility.",
    )
    parser.add_argument(
        "--moe-volatility-col",
        default="rolling_vol_20",
        help="Volatility column name used for volatility-based buckets.",
    )
    parser.add_argument(
        "--moe-volatility-window",
        type=int,
        default=20,
        help="Rolling window (days) for volatility if column is not present.",
    )
    parser.add_argument(
        "--moe-volatility-stat",
        default="median",
        choices=["mean", "median"],
        help="Company-level statistic used for volatility buckets.",
    )
    parser.add_argument(
        "--moe-gate-type",
        default="hard",
        choices=["hard", "soft"],
        help="MoE gating: hard (single bucket) or soft (blend experts).",
    )
    parser.add_argument(
        "--moe-gate-temperature",
        type=float,
        default=1.0,
        help="Soft-gating temperature; smaller = sharper bucket preference.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional override for the output directory.",
    )
    parser.add_argument(
        "--n-lags",
        type=int,
        default=None,
        help="Override the number of lag features (default 10, 30 for TCN).",
    )
    parser.add_argument("--tcn-hidden-channels", type=int, default=None, help="Hidden channels for the TCN backbone.")
    parser.add_argument("--tcn-num-layers", type=int, default=None, help="Number of temporal convolution blocks.")
    parser.add_argument("--tcn-kernel-size", type=int, default=None, help="Kernel size for temporal convolutions.")
    parser.add_argument("--tcn-dropout", type=float, default=None, help="Dropout applied after each temporal block.")
    parser.add_argument("--tcn-lr", type=float, default=None, help="Learning rate for the TCN optimizer.")
    parser.add_argument("--tcn-batch-size", type=int, default=None, help="Batch size for TCN training.")
    parser.add_argument("--tcn-max-epochs", type=int, default=None, help="Maximum training epochs for the TCN.")
    parser.add_argument("--tcn-patience", type=int, default=None, help="Early-stopping patience for the TCN.")
    parser.add_argument(
        "--tcn-device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Device for TCN training: auto, cuda, or cpu.",
    )
    parser.add_argument(
        "--use-event-features",
        action="store_true",
        help="Include event-derived features (sentiment/importance/novelty/title length).",
    )
    parser.add_argument(
        "--event-feature-lags",
        default="1,2,3",
        help="Comma-separated lags for event features (e.g., '1,2,3').",
    )
    parser.add_argument(
        "--event-feature-set",
        default="dense_only",
        choices=["all", "dense_only", "dense_plus_sentiment"],
        help="Which event features to include when enabled.",
    )
    parser.add_argument(
        "--use-kg-features",
        action="store_true",
        help="Include Neo4j knowledge-graph structural features.",
    )
    parser.add_argument(
        "--kg-uri",
        default="neo4j://127.0.0.1:7687",
        help="Neo4j URI for KG feature extraction.",
    )
    parser.add_argument(
        "--kg-user",
        default=os.getenv("NEO4J_USER") or os.getenv("NEO4J_USERNAME"),
        help="Neo4j username (or set NEO4J_USER).",
    )
    parser.add_argument(
        "--kg-password",
        default=os.getenv("NEO4J_PASSWORD"),
        help="Neo4j password (or set NEO4J_PASSWORD).",
    )
    parser.add_argument(
        "--kg-database",
        default="neo4j",
        help="Neo4j database name.",
    )
    parser.add_argument(
        "--kg-timeout-s",
        type=float,
        default=30.0,
        help="Neo4j connection timeout in seconds.",
    )
    parser.add_argument(
        "--kg-fill-value",
        type=float,
        default=0.0,
        help="Fill value for missing KG features.",
    )
    parser.add_argument(
        "--binary-direction-only",
        action="store_true",
        help="Train a binary up/down model by removing the flat class.",
    )
    parser.add_argument(
        "--binary-thresholded-labels",
        action="store_true",
        help="Use ATR/flat thresholds for binary labels and drop neutral cases.",
    )
    parser.add_argument(
        "--binary-threshold-strategy",
        default="fixed",
        choices=["fixed", "optimize"],
        help="Binary decision threshold strategy: fixed or optimize on train data.",
    )
    parser.add_argument(
        "--binary-decision-threshold",
        type=float,
        default=0.5,
        help="Fixed binary decision threshold on P(up) when strategy is fixed.",
    )
    parser.add_argument(
        "--binary-threshold-min",
        type=float,
        default=0.4,
        help="Minimum threshold for binary threshold optimization sweep.",
    )
    parser.add_argument(
        "--binary-threshold-max",
        type=float,
        default=0.6,
        help="Maximum threshold for binary threshold optimization sweep.",
    )
    parser.add_argument(
        "--binary-threshold-step",
        type=float,
        default=0.02,
        help="Step size for binary threshold optimization sweep.",
    )
    parser.add_argument(
        "--balance-classes",
        dest="balance_classes",
        action="store_true",
        default=True,
        help="Use class-balanced sample weights (default).",
    )
    parser.add_argument(
        "--no-balance-classes",
        dest="balance_classes",
        action="store_false",
        help="Disable class-balanced sample weights.",
    )
    parser.add_argument("--rf-n-estimators", type=int, default=400, help="RandomForest n_estimators.")
    parser.add_argument("--rf-max-depth", type=int, default=None, help="RandomForest max_depth.")
    parser.add_argument("--rf-min-samples-leaf", type=int, default=2, help="RandomForest min_samples_leaf.")
    parser.add_argument("--xgb-learning-rate", type=float, default=0.05, help="XGBoost learning rate.")
    parser.add_argument("--xgb-n-estimators", type=int, default=600, help="XGBoost n_estimators.")
    parser.add_argument("--xgb-max-depth", type=int, default=6, help="XGBoost max_depth.")
    parser.add_argument("--xgb-subsample", type=float, default=0.9, help="XGBoost subsample.")
    parser.add_argument("--xgb-colsample-bytree", type=float, default=0.9, help="XGBoost colsample_bytree.")
    parser.add_argument("--xgb-min-child-weight", type=float, default=1.0, help="XGBoost min_child_weight.")
    return parser.parse_args()


def _default_output_dir(model_type: str) -> str:
    base = "analysis_outputs/final_direction_model"
    model_type = (model_type or "").lower()
    if model_type in {"", "ensemble"}:
        return base
    return f"{base}_{model_type}"


def _resolve_output_dir(model_type: str, use_event_features: bool, use_kg_features: bool, override: str | None) -> str:
    base = _default_output_dir(model_type)
    if override:
        return override
    if use_event_features and use_kg_features:
        return f"{base}_events_kg"
    if use_event_features:
        return f"{base}_events"
    if use_kg_features:
        return f"{base}_kg"
    return f"{base}_baseline"

def main():
    args = _parse_args()
    DATA_FILE = args.data_file
    OUTPUT_DIR = _resolve_output_dir(args.model_type, args.use_event_features, args.use_kg_features, args.output_dir)

    is_tcn = args.model_type == "tcn"
    default_n_lags = 30 if is_tcn else 10
    effective_n_lags = args.n_lags if args.n_lags is not None else default_n_lags

    tcn_defaults = dict(
        hidden_channels=128,
        num_layers=4,
        kernel_size=5,
        dropout=0.2,
        lr=5e-4,
        batch_size=128,
        max_epochs=80,
        patience=10,
    )

    def _tcn_value(arg_name: str, key: str):
        val = getattr(args, arg_name)
        return val if val is not None else tcn_defaults[key]

    tcn_kwargs = dict(
        tcn_hidden_channels=_tcn_value("tcn_hidden_channels", "hidden_channels") if is_tcn else 64,
        tcn_num_layers=_tcn_value("tcn_num_layers", "num_layers") if is_tcn else 3,
        tcn_kernel_size=_tcn_value("tcn_kernel_size", "kernel_size") if is_tcn else 3,
        tcn_dropout=_tcn_value("tcn_dropout", "dropout") if is_tcn else 0.1,
        tcn_lr=_tcn_value("tcn_lr", "lr") if is_tcn else 1e-3,
        tcn_batch_size=_tcn_value("tcn_batch_size", "batch_size") if is_tcn else 256,
        tcn_max_epochs=_tcn_value("tcn_max_epochs", "max_epochs") if is_tcn else 50,
        tcn_patience=_tcn_value("tcn_patience", "patience") if is_tcn else 6,
        tcn_device=args.tcn_device if is_tcn else "auto",
    )
    
    prediction_margin = 0.05 if args.model_type == "moe" else 0.15

    binary_zero_threshold = not args.binary_thresholded_labels

    pipeline_kwargs = dict(
        horizons=(1, 5, 21, 63),
        n_lags=effective_n_lags,
        
        # Threshold Strategy: Tight ATR limits to distinguish real moves from noise
        flat_threshold_strategy="atr_sqrt",
        flat_threshold_pct=0.1,          # Base threshold
        atr_threshold_multiplier=0.5,    # kept for compatibility; up/down override it
        atr_up_multiplier=0.6,           # Best-performing Up threshold per sweep
        atr_down_multiplier=0.5,         # Best-performing Down threshold per sweep
        prediction_margin_threshold=prediction_margin, # Require margin for operability tagging
        
        # Feature Engineering
        use_technical_indicators=True,    # Includes RSI, MACD, BB, and Relative Volume
        use_event_features=args.use_event_features,
        event_feature_lags=[int(x) for x in args.event_feature_lags.split(',') if x.strip()],
        event_feature_set=args.event_feature_set,
        use_kg_features=args.use_kg_features,
        kg_uri=args.kg_uri,
        kg_user=args.kg_user,
        kg_password=args.kg_password,
        kg_database=args.kg_database,
        kg_timeout_s=args.kg_timeout_s,
        kg_fill_value=args.kg_fill_value,
        aggregate_daily=True,             # Ensure one row per company/day
        
        # Model Configuration
        model_type=args.model_type,
        ensemble_logistic_weight=0.5,     # Equal weight to linear and tree models
        
        # Training Validation
        balance_classes=args.balance_classes,
        test_size=0.2,
        n_splits_cv=5,
        moe_expert_model=args.moe_expert_model,
        moe_cap_map_path=args.moe_cap_map_path,
        moe_cap_bucket_col=args.moe_cap_bucket_col,
        moe_cap_value_col=args.moe_cap_value_col,
        moe_cap_bins=args.moe_cap_bins,
        moe_bucket_type=args.moe_bucket_type,
        moe_volatility_col=args.moe_volatility_col,
        moe_volatility_window=args.moe_volatility_window,
        moe_volatility_stat=args.moe_volatility_stat,
        moe_gate_type=args.moe_gate_type,
        moe_gate_temperature=args.moe_gate_temperature,
        binary_direction_only=args.binary_direction_only,
        binary_zero_threshold=binary_zero_threshold,
        binary_threshold_strategy=args.binary_threshold_strategy,
        binary_decision_threshold=args.binary_decision_threshold,
        binary_threshold_min=args.binary_threshold_min,
        binary_threshold_max=args.binary_threshold_max,
        binary_threshold_step=args.binary_threshold_step,
        rf_n_estimators=args.rf_n_estimators,
        rf_max_depth=args.rf_max_depth,
        rf_min_samples_leaf=args.rf_min_samples_leaf,
        xgb_learning_rate=args.xgb_learning_rate,
        xgb_n_estimators=args.xgb_n_estimators,
        xgb_max_depth=args.xgb_max_depth,
        xgb_subsample=args.xgb_subsample,
        xgb_colsample_bytree=args.xgb_colsample_bytree,
        xgb_min_child_weight=args.xgb_min_child_weight,
        **tcn_kwargs,
    )

    print(f"Loading data from {DATA_FILE}...")
    try:
        df = pd.read_csv(DATA_FILE)
    except FileNotFoundError:
        print(f"Error: Could not find {DATA_FILE}. Please ensure it is in the root directory.")
        return

    if "date" not in df.columns and "timestamp" in df.columns:
        df = df.rename(columns={"timestamp": "date"})
    if "company" not in df.columns and "symbol" in df.columns:
        df = df.rename(columns={"symbol": "company"})
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if "company" in df.columns:
        df["company"] = df["company"].astype("category")

    print(f"Starting model run with model_type='{args.model_type}' (ATR thresholds + vol features)...")
    print(f"Saving outputs to: {OUTPUT_DIR}")
    
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    
    run_direction_pipeline(
        df, 
        OUTPUT_DIR, 
        **pipeline_kwargs
    )
    
    print("\nRun Complete.")
    print(f"Check {OUTPUT_DIR}/direction_classification_metrics.csv for results.")

if __name__ == "__main__":
    main()
