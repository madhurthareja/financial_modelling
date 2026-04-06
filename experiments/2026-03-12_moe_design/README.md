# 2026-03-12: Mixture of Experts (MoE) Design

## Goal
Introduce market-cap-aware experts to avoid forcing a single model to fit large-, mid-, and small-cap dynamics.

## Design Summary
- Experts: one model per bucket (cap-based or volatility-based).
- Gating: hard assignment by bucket label.
- Training: pooled across companies inside each bucket, with a shared time-based split.
- Evaluation: per-company metrics using the expert trained for that bucket.

## Required Inputs
Provide buckets in one of the following ways:
1) A dataset column named `cap_bucket`, or
2) A CSV mapping file with columns `company` + `cap_bucket`, or
3) A CSV mapping file with columns `company` + `market_cap` (buckets are computed by quantiles), or
4) Use volatility-based buckets derived from rolling return volatility.

## New Pipeline Controls
- `model_type="moe"` to enable MoE.
- `moe_expert_model` to choose the expert base model (default: ensemble).
- `moe_bucket_type` to switch between `cap` and `volatility` buckets.
- `moe_cap_map_path` for the mapping CSV when using cap buckets.
- `moe_cap_bucket_col` / `moe_cap_value_col` for column names.
- `moe_cap_bins` for the number of buckets (default: 3).
- `moe_volatility_col`, `moe_volatility_window`, and `moe_volatility_stat` for volatility buckets.

## Outputs
- `moe_bucket_metrics.csv` summarizing bucket-level performance.
- `moe_feature_importance_summary.csv` for feature importance by bucket and horizon.
- Standard direction outputs: per-company metrics, per-horizon predictions, confusion matrices.

## Next Steps
- Add a soft-gating option that blends experts by cap, liquidity, and volatility.
- Evaluate MoE vs single-model baseline on Nasdaq-100.
- Add cap-bucket performance tables to the publication narrative.
