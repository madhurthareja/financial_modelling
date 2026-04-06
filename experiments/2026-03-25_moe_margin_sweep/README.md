# 2026-03-25: MoE Margin Threshold Sweep (Nasdaq-100)

## Goal
Pick a prediction-margin threshold (delta) for MoE volatility buckets that balances accuracy, macro-F1, and operability coverage.

## Dataset
- Source: nasdaq100_prices.csv
- Buckets: volatility (low/med/high) using rolling 20D return std, median per company.

## Sweep Grid
- delta: 0.00, 0.05, 0.10, 0.15
- Other config: same as Nasdaq-100 MoE baseline (ATR thresholds, n_lags=10, horizons 1/5/21/63).

## Summary (H1)
| delta | acc | macro-F1 | operable share | operable acc |
| ---: | ---: | ---: | ---: | ---: |
| 0.00 | 0.697 | 0.405 | 0.128 | 0.324 |
| 0.05 | 0.712 | 0.384 | 0.087 | 0.349 |
| 0.10 | 0.720 | 0.363 | 0.060 | 0.368 |
| 0.15 | 0.723 | 0.342 | 0.041 | 0.373 |

## Decision
- Selected delta=0.05 to keep coverage meaningful while maintaining strong accuracy and macro-F1.
- Higher deltas improved accuracy slightly but collapsed coverage.

## Artifacts
- Sweep outputs: [analysis_outputs/moe_margin_sweep_nasdaq100_vol](../../analysis_outputs/moe_margin_sweep_nasdaq100_vol)
- Selected run: [analysis_outputs/moe_margin_sweep_nasdaq100_vol/delta_0p05/run_summary.json](../../analysis_outputs/moe_margin_sweep_nasdaq100_vol/delta_0p05/run_summary.json)
