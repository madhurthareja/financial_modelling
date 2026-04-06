# 2026-03-12: Nasdaq-100 Baseline (Price-Only)

## Goal
Test the directional pipeline on a broader universe (Nasdaq-100) to assess scale and cross-section robustness.

## Dataset
- Source: nasdaq100_prices.csv
- Columns: open, high, low, close, volume, symbol, timestamp
- Mapping: symbol -> company, timestamp -> date

## Configuration
- Model: ensemble (logistic + random forest)
- Horizons: 1, 5, 21, 63
- Lags: 10
- Thresholds: flat 0.10, atr_sqrt with up 0.60 and down 0.50
- Features: technical indicators only (no event features)
- Confidence gating: prediction margin threshold 0.15

## Summary metrics (test)
- H1 acc 0.7108, macro-F1 0.3376
- H5 acc 0.5271, macro-F1 0.2986
- H21 acc 0.4504, macro-F1 0.3005
- H63 acc 0.4305, macro-F1 0.2808

## Operability
- H1 operable share 0.0596, operable accuracy 0.2897
- H5 operable share 0.2229, operable accuracy 0.2029
- H21 operable share 0.3510, operable accuracy 0.2214
- H63 operable share 0.3538, operable accuracy 0.2217

## Notes
- MINT was skipped at horizon 63 due to single-class training data.

## Artifacts
- Run summary: [analysis_outputs/final_direction_model_nasdaq100_baseline/run_summary.json](../../analysis_outputs/final_direction_model_nasdaq100_baseline/run_summary.json)
- Metrics: [analysis_outputs/final_direction_model_nasdaq100_baseline/direction_classification_metrics.csv](../../analysis_outputs/final_direction_model_nasdaq100_baseline/direction_classification_metrics.csv)
- Confusion matrices: [analysis_outputs/final_direction_model_nasdaq100_baseline](../../analysis_outputs/final_direction_model_nasdaq100_baseline)
