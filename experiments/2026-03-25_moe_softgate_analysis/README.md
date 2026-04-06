# 2026-03-25: MoE Soft-Gate Run + Bucket Analysis

## Goal
Evaluate soft-gated MoE on Nasdaq-100 volatility buckets and summarize per-bucket confusion and class balance.

## Configuration
- model_type: moe
- moe_bucket_type: volatility
- moe_gate_type: soft
- moe_gate_temperature: 1.0
- delta (prediction_margin_threshold): 0.05
- horizons: 1, 5, 21, 63

## Summary Metrics (test)
- H1 acc 0.712, macro-F1 0.384
- H5 acc 0.588, macro-F1 0.281
- H21 acc 0.502, macro-F1 0.301
- H63 acc 0.473, macro-F1 0.300

## Per-Bucket Analysis Outputs
- Confusion summary: [analysis_outputs/moe_bucket_analysis_softgate_2026-03-25/moe_bucket_confusion_summary.csv](../../analysis_outputs/moe_bucket_analysis_softgate_2026-03-25/moe_bucket_confusion_summary.csv)
- Label balance: [analysis_outputs/moe_bucket_analysis_softgate_2026-03-25/moe_bucket_label_balance.csv](../../analysis_outputs/moe_bucket_analysis_softgate_2026-03-25/moe_bucket_label_balance.csv)

## Artifacts
- Run summary: [analysis_outputs/final_direction_model_moe_baseline/run_summary.json](../../analysis_outputs/final_direction_model_moe_baseline/run_summary.json)
- Bucket metrics: [analysis_outputs/final_direction_model_moe_baseline/moe_bucket_metrics.csv](../../analysis_outputs/final_direction_model_moe_baseline/moe_bucket_metrics.csv)
