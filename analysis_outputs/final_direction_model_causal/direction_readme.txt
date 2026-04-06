Direction classification pipeline
Model type: ensemble
Use technical indicators: True
Use event features: True
Event feature lags: [1]
Event feature set: dense_plus_sentiment
Aggregate daily: True
Horizons: [1, 5, 21, 63]
Lags: 10
Price column: ohlc_avg
Flat threshold (%): 0.1
Flat threshold strategy: atr_sqrt
ATR threshold multiplier: 0.5
Ensemble logistic weight: 0.5
Prediction margin threshold: 0.15
Log run metadata: True
Test size (proportion): 0.2
Labels: -1=down, 0=flat, 1=up. Confusion matrices are row-normalized by true class.
