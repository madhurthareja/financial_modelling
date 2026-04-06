# 2026-03-25: Binary vs Multiclass MoE (Nasdaq-100)

## Goal
Compare binary up/down MoE (zero-threshold) against the 3-class MoE baseline (delta=0.05) on Nasdaq-100.

## Runs Compared
- Binary: [analysis_outputs/final_direction_model_moe_baseline/run_summary.json](../../analysis_outputs/final_direction_model_moe_baseline/run_summary.json)
- Multiclass: [analysis_outputs/moe_margin_sweep_nasdaq100_vol/delta_0p05/run_summary.json](../../analysis_outputs/moe_margin_sweep_nasdaq100_vol/delta_0p05/run_summary.json)

## Result Summary (Binary - Multiclass)
- H1: accuracy -0.126, macro-F1 +0.196, operable share +0.688, operable accuracy +0.256
- H5: accuracy -0.062, macro-F1 +0.225, operable share +0.612, operable accuracy +0.290
- H21: accuracy +0.008, macro-F1 +0.178, operable share +0.580, operable accuracy +0.284
- H63: accuracy +0.040, macro-F1 +0.164, operable share +0.583, operable accuracy +0.273

## Artifacts
- Comparison table: [analysis_outputs/moe_binary_vs_multiclass_compare_2026-03-25.csv](../../analysis_outputs/moe_binary_vs_multiclass_compare_2026-03-25.csv)
