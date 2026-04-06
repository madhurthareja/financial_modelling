# 2026-03-25: Experiments Report (MoE Directional Pipeline)

## Scope
This report summarizes the MoE experiments executed on the Nasdaq-100 dataset, including margin sweeps, soft-gate runs, and hard-vs-soft comparisons.

## Key Decisions
- Selected delta=0.05 for MoE based on the margin sweep to balance accuracy, macro-F1, and coverage.
- Soft-gate temperatures in {0.3, 0.5, 0.8, 1.0} produced identical metrics; soft gating currently behaves like hard gating.

## Findings
- **MoE vs baseline (Nasdaq-100)**: MoE improves raw accuracy but can reduce macro-F1 and coverage depending on delta.
- **Margin sweep**: Lower delta increases coverage and macro-F1; higher delta improves accuracy slightly but collapses coverage.
- **Soft-gate weights**: Gate weights are almost uniform (top weight ~0.335), explaining why soft vs hard comparisons match.

## Evidence
- Margin sweep: [analysis_outputs/moe_margin_sweep_nasdaq100_vol](../../analysis_outputs/moe_margin_sweep_nasdaq100_vol)
- Soft-gate run: [analysis_outputs/final_direction_model_moe_baseline/run_summary.json](../../analysis_outputs/final_direction_model_moe_baseline/run_summary.json)
- Hard vs soft comparison: [analysis_outputs/moe_hard_vs_soft_compare_2026-03-25.csv](../../analysis_outputs/moe_hard_vs_soft_compare_2026-03-25.csv)
- Soft-gate diagnostics: [analysis_outputs/moe_gate_diagnostics_2026-03-25/moe_gate_weights_summary.csv](../../analysis_outputs/moe_gate_diagnostics_2026-03-25/moe_gate_weights_summary.csv)
- Bucket analysis: [analysis_outputs/moe_bucket_analysis_softgate_2026-03-25](../../analysis_outputs/moe_bucket_analysis_softgate_2026-03-25)

## Interpretation
- The volatility-based soft gate is effectively uniform, so blending does not change predictions. This likely happens because bucket centroids are close relative to company volatility dispersion.
- Since directional errors mostly collapse to `flat`, reducing the gate temperature or moving to a learned gate may be required to meaningfully alter predictions.

## Next Steps
1) Evaluate a learned gating model (e.g., logistic regression on volatility + volume features).
2) Try non-linear bucket centroids (e.g., per-horizon centroids or ATR-based volatility).
3) Revisit delta after implementing a learned gate.
