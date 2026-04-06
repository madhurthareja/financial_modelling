# 2026-02-26: Baseline Ensemble with Event Features

## Goal
Establish a stable ensemble baseline with ATR-based thresholds and event features before adding macro/text signals.

## Dataset
- Source: asset_events_df_v2.csv
- Granularity: aggregated daily by company

## Configuration
- Model: ensemble (logistic + random forest)
- Horizons: 1, 5, 21, 63
- Lags: 10
- Thresholds: flat 0.10, atr_sqrt with up 0.60 and down 0.50
- Features: technical indicators + event features
- Confidence gating: prediction margin threshold 0.15

## Summary metrics (test)
- H1 acc 0.4265, macro-F1 0.2830
- H5 acc 0.2463, macro-F1 0.1608
- H21 acc 0.3980, macro-F1 0.2526
- H63 acc 0.2667, macro-F1 0.1473

## Operability
- H1 operable share 0.5333, operable accuracy 0.0938
- H5 operable share 0.5667, operable accuracy 0.1176
- H21 operable share 0.4000, operable accuracy 0.1250
- H63 operable share 0.2833, operable accuracy 0.0588

## Artifacts
- Run summary: [analysis_outputs/final_direction_model/run_summary.json](../../analysis_outputs/final_direction_model/run_summary.json)
- Metrics: [analysis_outputs/final_direction_model/direction_classification_metrics.csv](../../analysis_outputs/final_direction_model/direction_classification_metrics.csv)
- Confusion matrices: [analysis_outputs/final_direction_model](../../analysis_outputs/final_direction_model)
