# Experiment History and Model Evolution

This timeline records the major directional-model milestones and the rationale behind changes.

## 2026-02-26: Baseline ensemble with event features
- Locked asymmetric ATR thresholds (flat 0.10, up 0.60, down 0.50) and ensemble blending.
- Adopted volatility and volume features (RSI, ATR, Bollinger bands, relative volume, log volume change).
- Enabled event-derived features while aggregating to daily company rows.
- Outputs: [analysis_outputs/final_direction_model/run_summary.json](../analysis_outputs/final_direction_model/run_summary.json)
- Related sweeps: [analysis_outputs/threshold_sweep/threshold_sweep_summary.csv](../analysis_outputs/threshold_sweep/threshold_sweep_summary.csv), [analysis_outputs/operability_sweep/operability_sweep_summary.csv](../analysis_outputs/operability_sweep/operability_sweep_summary.csv)
- Published status snapshot: [PROJECT_STATUS_REPORT.md](../PROJECT_STATUS_REPORT.md)

## 2026-03-12: Nasdaq-100 baseline (price-only)
- Ran the same ensemble configuration on the Nasdaq-100 dataset with technical indicators only.
- Kept ATR thresholds and confidence gating to compare scale effects across 100 tickers.
- Outputs: [analysis_outputs/final_direction_model_nasdaq100_baseline/run_summary.json](../analysis_outputs/final_direction_model_nasdaq100_baseline/run_summary.json)

## 2026-03-12: MoE design kick-off
- Added mixture-of-experts plan for market-cap segmentation with pooled training per bucket.
- Implemented MoE pipeline support with cap bucket mapping and expert selection.
- Design details and inputs: [experiments/2026-03-12_moe_design/README.md](2026-03-12_moe_design/README.md)

## 2026-03-25: MoE margin sweep (Nasdaq-100 volatility buckets)
- Ran a 4-point sweep of the prediction margin threshold (0.00, 0.05, 0.10, 0.15).
- Selected delta=0.05 as the best balance of accuracy, macro-F1, and coverage.
- Outputs: [analysis_outputs/moe_margin_sweep_nasdaq100_vol](../analysis_outputs/moe_margin_sweep_nasdaq100_vol)

## 2026-03-25: MoE soft-gate run + bucket analysis
- Ran MoE with soft gating (temperature 1.0) and delta=0.05 on Nasdaq-100 volatility buckets.
- Generated per-bucket confusion and class balance summaries without retraining.
- Outputs: [analysis_outputs/final_direction_model_moe_baseline](../analysis_outputs/final_direction_model_moe_baseline), [analysis_outputs/moe_bucket_analysis_softgate_2026-03-25](../analysis_outputs/moe_bucket_analysis_softgate_2026-03-25)

## 2026-03-25: MoE soft-gate diagnostics + report
- Computed soft-gate weight distributions; weights are effectively uniform across buckets.
- Compiled an experiments report covering MoE margin sweep, soft-gate runs, and comparisons.
- Outputs: [analysis_outputs/moe_gate_diagnostics_2026-03-25](../analysis_outputs/moe_gate_diagnostics_2026-03-25), [experiments/2026-03-25_experiment_report/README.md](2026-03-25_experiment_report/README.md)

## 2026-03-25: Binary vs multiclass MoE
- Ran binary up/down MoE (zero-threshold) and compared to 3-class MoE (delta=0.05).
- Binary improves macro-F1 and operability coverage but reduces raw accuracy vs multiclass.
- Outputs: [analysis_outputs/moe_binary_vs_multiclass_compare_2026-03-25.csv](../analysis_outputs/moe_binary_vs_multiclass_compare_2026-03-25.csv)

## Planned: Mixture of experts by market-cap
- Segment by market-cap (large, mid, small) and train per-segment experts.
- Optionally add a gating model to blend expert probabilities by cap, liquidity, and volatility.
- Documented design rationale to be added once the MoE branch is implemented.
