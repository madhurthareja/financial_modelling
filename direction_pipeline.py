"""
Direction pipeline for multi-horizon UP/FLAT/DOWN classification.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Tuple, Dict, Any

import json
import warnings

import numpy as np
import pandas as pd

from kg_features import attach_kg_snapshot_features

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import class_weight

try:
    from xgboost import XGBClassifier
except Exception: 
    XGBClassifier = None

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
except Exception:
    torch = None
    nn = None
    DataLoader = None
    TensorDataset = None

try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None

LABELS = { -1: 'down', 0: 'flat', 1: 'up' }
TECH_FEATURES = [
    'rsi_14',
    'macd',
    'macd_signal',
    'macd_hist',
    'bb_upper',
    'bb_middle',
    'bb_lower',
    'atr_14',
    'rolling_vol_20',
    'roc_5',
    'lag_ret_1',
    'lag_ret_3',
    'lag_ret_5',
    'streak_5',
    'rel_vol_20',
    'log_ret_vol',
]

EVENT_FEATURES = [
    'sentiment',
    'importance',
    'novelty',
    'title_len',
    'summary_len',
    'event_count',
    'event_title_count',
]

EVENT_FEATURE_SETS = {
    'all': EVENT_FEATURES,
    'dense_only': ['event_count', 'event_title_count'],
    'dense_plus_sentiment': ['event_count', 'event_title_count', 'sentiment'],
}


def _json_serializer(obj):
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (pd.Timestamp, pd.Timedelta)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _progress(iterable, **kwargs):
    if tqdm is None:
        raise ImportError("tqdm is required for progress output. Install it with 'pip install tqdm'.")
    return tqdm(iterable, **kwargs)


class LogisticRandomForestEnsemble:
    """Simple probability-blending ensemble of logistic regression and Random Forest."""

    def __init__(self, balance_classes: bool = True, logistic_weight: float = 0.5):
        self.balance_classes = balance_classes
        self.logistic_weight = float(np.clip(logistic_weight, 0.0, 1.0))
        self.logistic_model = _make_logistic_pipeline(balance_classes)
        self.rf_model = _make_random_forest(balance_classes)
        self.classes_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.logistic_model.fit(X, y)
        self.rf_model.fit(X, y)
        self.classes_ = self.logistic_model.classes_
        # Align class order by taking union to be safe
        rf_classes = self.rf_model.classes_
        if not np.array_equal(self.classes_, rf_classes):
            union = np.unique(np.concatenate([self.classes_, rf_classes]))
            self.classes_ = union
        return self

    def _align_proba(self, model, X: np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            raise RuntimeError('Ensemble must be fit before calling predict_proba.')
        proba = model.predict_proba(X)
        aligned = np.zeros((len(X), len(self.classes_)))
        model_classes = model.classes_
        for idx, cls in enumerate(model_classes):
            matches = np.where(self.classes_ == cls)[0]
            if len(matches) == 0:
                continue
            target_idx = matches[0]
            aligned[:, target_idx] = proba[:, idx]
        return aligned

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p_lr = self._align_proba(self.logistic_model, X)
        p_rf = self._align_proba(self.rf_model, X)
        return self.logistic_weight * p_lr + (1.0 - self.logistic_weight) * p_rf

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        idx = np.argmax(probs, axis=1)
        return self.classes_[idx]


class TemporalConvNetClassifier:
    """Lightweight Temporal Convolutional classifier implemented with PyTorch."""

    def __init__(
        self,
        balance_classes: bool = True,
        hidden_channels: int = 64,
        num_layers: int = 3,
        kernel_size: int = 3,
        dropout: float = 0.1,
        lr: float = 1e-3,
        batch_size: int = 256,
        max_epochs: int = 50,
        patience: int = 6,
        random_state: int = 42,
        device: str = 'auto',
    ):
        self.balance_classes = balance_classes
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.kernel_size = kernel_size
        self.dropout = dropout
        self.lr = lr
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.random_state = random_state
        self.device_choice = device

        self.model: nn.Module | None = None
        self.classes_: np.ndarray | None = None
        self.class_to_idx: Dict[int, int] | None = None
        self.device = None
        self.input_dim_: int | None = None
        self.feature_mean_: np.ndarray | None = None
        self.feature_std_: np.ndarray | None = None

    def _check_backend(self):
        if torch is None or nn is None:
            raise ImportError(
                "PyTorch is required for model_type='tcn'. Please install torch>=1.13 to continue."
            )

    def _set_random_seeds(self):
        np.random.seed(self.random_state)
        torch.manual_seed(self.random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_state)

    def _resolve_device(self) -> torch.device:
        choice = (self.device_choice or 'auto').lower()
        if choice == 'cpu':
            return torch.device('cpu')
        if choice == 'cuda':
            if not torch.cuda.is_available():
                warnings.warn(
                    'CUDA was requested but is not available in this environment. Falling back to CPU.',
                    RuntimeWarning,
                )
                return torch.device('cpu')
            return torch.device('cuda')
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def _build_model(self, input_dim: int, n_classes: int) -> nn.Module:
        layers: List[nn.Module] = []
        in_channels = 1
        dilation = 1
        for _ in range(self.num_layers):
            padding = (self.kernel_size - 1) * dilation // 2
            conv = nn.Conv1d(
                in_channels,
                self.hidden_channels,
                kernel_size=self.kernel_size,
                padding=padding,
                dilation=dilation,
            )
            layers.extend([
                conv,
                nn.ReLU(),
                nn.Dropout(self.dropout),
            ])
            in_channels = self.hidden_channels
            dilation *= 2
        net = nn.Sequential(*layers)

        class Head(nn.Module):
            def __init__(self, backbone: nn.Module, hidden: int, n_classes: int):
                super().__init__()
                self.backbone = backbone
                self.fc = nn.Linear(hidden, n_classes)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                features = self.backbone(x)
                pooled = features.mean(dim=-1)
                return self.fc(pooled)

        return Head(net, self.hidden_channels, n_classes)

    def fit(self, X: np.ndarray, y: np.ndarray):
        self._check_backend()
        self._set_random_seeds()
        self.device = self._resolve_device()

        X_np = np.asarray(X, dtype=np.float32)
        self.feature_mean_ = X_np.mean(axis=0)
        self.feature_std_ = X_np.std(axis=0)
        self.feature_std_ = np.where(self.feature_std_ == 0.0, 1.0, self.feature_std_)
        X_np = (X_np - self.feature_mean_) / self.feature_std_
        y_np = np.asarray(y)
        self.classes_ = np.unique(y_np)
        self.class_to_idx = {int(cls): idx for idx, cls in enumerate(self.classes_)}
        y_idx = np.array([self.class_to_idx[int(val)] for val in y_np], dtype=np.int64)

        self.input_dim_ = X_np.shape[1]
        n_classes = len(self.classes_)
        self.model = self._build_model(self.input_dim_, n_classes).to(self.device)

        dataset = TensorDataset(
            torch.from_numpy(X_np),
            torch.from_numpy(y_idx),
        )
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, drop_last=False)

        if self.balance_classes and n_classes > 1:
            class_counts = np.bincount(y_idx, minlength=n_classes).astype(float)
            class_weights = class_counts.sum() / (n_classes * np.clip(class_counts, 1.0, None))
            weight_tensor = torch.from_numpy(class_weights).float().to(self.device)
        else:
            weight_tensor = None

        criterion = nn.CrossEntropyLoss(weight=weight_tensor)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        best_loss = float('inf')
        best_state = None
        epochs_no_improve = 0

        for epoch in _progress(range(self.max_epochs), desc='TCN epochs', leave=False):
            self.model.train()
            running_loss = 0.0
            for xb, yb in loader:
                xb = xb.to(self.device).float().unsqueeze(1)
                yb = yb.to(self.device)
                optimizer.zero_grad()
                logits = self.model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                running_loss += float(loss.item())
            avg_loss = running_loss / max(1, len(loader))
            if avg_loss + 1e-5 < best_loss:
                best_loss = avg_loss
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.patience:
                    break

        if best_state is not None and self.model is not None:
            self.model.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})

        self.model.eval()
        return self

    def _predict_logits(self, X: np.ndarray) -> np.ndarray:
        if self.model is None or self.classes_ is None:
            raise RuntimeError('TemporalConvNetClassifier must be fit before prediction.')
        X_np = np.asarray(X, dtype=np.float32)
        if self.feature_mean_ is None or self.feature_std_ is None:
            raise RuntimeError('Normalization stats not set for TemporalConvNetClassifier.')
        X_np = (X_np - self.feature_mean_) / self.feature_std_
        dataset = TensorDataset(torch.from_numpy(X_np))
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
        logits_list: List[np.ndarray] = []
        with torch.no_grad():
            for (xb,) in loader:
                xb = xb.to(self.device).float().unsqueeze(1)
                logits = self.model(xb)
                logits_list.append(logits.cpu().numpy())
        return np.concatenate(logits_list, axis=0)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = self._predict_logits(X)
        probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        idx = np.argmax(probs, axis=1)
        if self.classes_ is None:
            raise RuntimeError('Classes not set for TemporalConvNetClassifier.')
        inv_map = np.array(self.classes_)
        return inv_map[idx]


@dataclass
class DirectionConfig:
    horizons: Tuple[int, ...] = (1,2,3,4,5)
    n_lags: int = 10
    price_col: str = 'ohlc_avg'
    company_col: str = 'company'
    date_col: str = 'date'
    flat_threshold_pct: float = 0.2
    test_size: float = 0.2
    n_splits_cv: int = 5
    balance_classes: bool = True
    use_technical_indicators: bool = True
    use_event_features: bool = False
    event_feature_lags: Tuple[int, ...] = (1, 2, 3)
    event_feature_set: str = 'dense_only'
    use_kg_features: bool = False
    kg_uri: str = 'neo4j://127.0.0.1:7687'
    kg_user: str | None = None
    kg_password: str | None = None
    kg_database: str = 'neo4j'
    kg_timeout_s: float = 30.0
    kg_fill_value: float = 0.0
    model_type: str = 'logistic'
    rsi_period: int = 14
    aggregate_daily: bool = True
    flat_threshold_strategy: str = 'static'  # options: static, sqrt_h, atr, atr_sqrt
    atr_threshold_multiplier: float = 1.0
    atr_up_multiplier: float = 1.0   # Asymmetric factor: k_u
    atr_down_multiplier: float = 0.8 # Asymmetric factor: k_d (k_d < k_u)
    ensemble_logistic_weight: float = 0.5
    prediction_margin_threshold: float = 0.1
    log_run_metadata: bool = True
    tcn_hidden_channels: int = 64
    tcn_num_layers: int = 3
    tcn_kernel_size: int = 3
    tcn_dropout: float = 0.1
    tcn_lr: float = 1e-3
    tcn_batch_size: int = 256
    tcn_max_epochs: int = 50
    tcn_patience: int = 6
    tcn_device: str = 'auto'
    moe_expert_model: str = 'ensemble'
    moe_cap_map_path: str | None = None
    moe_cap_bucket_col: str = 'cap_bucket'
    moe_cap_value_col: str = 'market_cap'
    moe_cap_bins: int = 3
    moe_bucket_type: str = 'cap'
    moe_volatility_col: str = 'rolling_vol_20'
    moe_volatility_window: int = 20
    moe_volatility_stat: str = 'median'
    moe_gate_type: str = 'hard'
    moe_gate_temperature: float = 1.0
    binary_direction_only: bool = False
    binary_zero_threshold: bool = True
    binary_threshold_strategy: str = 'fixed'  # fixed, optimize
    binary_decision_threshold: float = 0.5
    binary_threshold_min: float = 0.4
    binary_threshold_max: float = 0.6
    binary_threshold_step: float = 0.02
    rf_n_estimators: int = 400
    rf_max_depth: int | None = None
    rf_min_samples_leaf: int = 2
    xgb_learning_rate: float = 0.05
    xgb_n_estimators: int = 600
    xgb_max_depth: int = 6
    xgb_subsample: float = 0.9
    xgb_colsample_bytree: float = 0.9
    xgb_min_child_weight: float = 1.0


def _config_to_serializable(cfg: DirectionConfig) -> Dict[str, Any]:
    data = asdict(cfg)
    data['horizons'] = list(cfg.horizons)
    return data


def _target_classes(cfg: DirectionConfig) -> np.ndarray:
    if cfg.binary_direction_only:
        return np.array([-1, 1])
    return np.array([-1, 0, 1])


def _binary_threshold_candidates(cfg: DirectionConfig) -> np.ndarray:
    low = float(cfg.binary_threshold_min)
    high = float(cfg.binary_threshold_max)
    step = float(cfg.binary_threshold_step)
    if step <= 0:
        return np.array([float(cfg.binary_decision_threshold)])
    if high < low:
        low, high = high, low
    values = np.arange(low, high + step * 0.5, step)
    if len(values) == 0:
        return np.array([float(cfg.binary_decision_threshold)])
    return values


def _select_binary_threshold(
    y_true: np.ndarray,
    p_up: np.ndarray,
    candidates: np.ndarray,
) -> float:
    if len(y_true) == 0 or len(p_up) == 0:
        return float(candidates[0])
    best_thr = float(candidates[0])
    best_acc = -1.0
    y_true = np.asarray(y_true)
    for thr in candidates:
        preds = np.where(p_up >= thr, 1, -1)
        acc = accuracy_score(y_true, preds)
        if acc > best_acc:
            best_acc = acc
            best_thr = float(thr)
    return best_thr


def _ensure_price_col(df: pd.DataFrame, price_col: str) -> pd.DataFrame:
    df = df.copy()
    if price_col not in df.columns:
        required = {'open','high','low','close'}
        if not required.issubset(df.columns):
            raise ValueError(
                f"price_col='{price_col}' missing and cannot be built; missing OHLC columns"
            )
        df[price_col] = df[['open','high','low','close']].mean(axis=1)
    return df


def _sort_df(df: pd.DataFrame, company_col: str, date_col: str) -> pd.DataFrame:
    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col])
    return out.sort_values([company_col, date_col]).reset_index(drop=True)


def _make_lag_features(series: pd.Series, n_lags: int) -> pd.DataFrame:
    data = { f'lag_{i}': series.shift(i) for i in range(n_lags) }
    return pd.DataFrame(data)


def _compute_balanced_sample_weights(y: np.ndarray) -> np.ndarray:
    return class_weight.compute_sample_weight('balanced', y)


def _aggregate_daily(df: pd.DataFrame, cfg: DirectionConfig) -> pd.DataFrame:
    df = df.sort_values([cfg.company_col, cfg.date_col]).reset_index(drop=True)

    agg_map = {
        'open': ('open', 'first'),
        'high': ('high', 'max'),
        'low': ('low', 'min'),
        'close': ('close', 'last'),
        'volume': ('volume', 'sum'),
    }

    if cfg.use_event_features:
        if 'title' in df.columns:
            df['title_len'] = df['title'].fillna('').astype(str).str.len()
            agg_map['event_title_count'] = ('title', lambda x: int(x.notna().sum()))
        if 'summary' in df.columns:
            df['summary_len'] = df['summary'].fillna('').astype(str).str.len()
        if 'sentiment' in df.columns:
            df['sentiment'] = pd.to_numeric(df['sentiment'], errors='coerce')
            agg_map['sentiment'] = ('sentiment', 'mean')
        if 'importance' in df.columns:
            df['importance'] = pd.to_numeric(df['importance'], errors='coerce')
            agg_map['importance'] = ('importance', 'mean')
        if 'novelty' in df.columns:
            df['novelty'] = pd.to_numeric(df['novelty'], errors='coerce')
            agg_map['novelty'] = ('novelty', 'mean')
        if 'title_len' in df.columns:
            agg_map['title_len'] = ('title_len', 'mean')
        if 'summary_len' in df.columns:
            agg_map['summary_len'] = ('summary_len', 'mean')
        agg_map['event_count'] = (cfg.date_col, 'size')

    out = (
        df.groupby([cfg.company_col, cfg.date_col], observed=True)
        .agg(**agg_map)
        .reset_index()
    )
    out[cfg.date_col] = pd.to_datetime(out[cfg.date_col])
    out[cfg.company_col] = out[cfg.company_col].astype('category')
    return out


def _add_technical_indicators(df: pd.DataFrame, cfg: DirectionConfig) -> pd.DataFrame:
    out = df.copy()
    price = out[cfg.price_col].astype(float)

    # RSI (Wilder's smoothing)
    delta = price.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / cfg.rsi_period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / cfg.rsi_period, adjust=False).mean()
    rs = avg_gain / (avg_loss.replace(0, np.nan))
    out['rsi_14'] = 100 - (100 / (1 + rs))

    # MACD
    # ema_fast = price.ewm(span=12, adjust=False).mean()
    # ema_slow = price.ewm(span=26, adjust=False).mean()
    # out['macd'] = ema_fast - ema_slow
    # out['macd_signal'] = out['macd'].ewm(span=9, adjust=False).mean()
    # out['macd_hist'] = out['macd'] - out['macd_signal']

    # Bollinger Bands (20-period)
    rolling_mean = price.rolling(window=20, min_periods=20).mean()
    rolling_std = price.rolling(window=20, min_periods=20).std()
    out['bb_middle'] = rolling_mean
    out['bb_upper'] = rolling_mean + 2 * rolling_std
    out['bb_lower'] = rolling_mean - 2 * rolling_std

    # ATR (Average True Range)
    high = out['high'].astype(float)
    low = out['low'].astype(float)
    close = out['close'].astype(float)
    prev_close = close.shift(1)
    tr_components = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1)
    true_range = tr_components.max(axis=1)
    out['atr_14'] = true_range.rolling(window=14, min_periods=14).mean()

    pct = price.pct_change(fill_method=None)
    out['rolling_vol_20'] = pct.rolling(window=20, min_periods=20).std()
    # out['roc_5'] = price.pct_change(periods=5, fill_method=None)
    out['lag_ret_1'] = pct
    out['lag_ret_3'] = price.pct_change(periods=3, fill_method=None)
    out['lag_ret_5'] = price.pct_change(periods=5, fill_method=None)

    delta = price.diff().fillna(0)
    streak = np.sign(delta)
    # out['streak_5'] = streak.rolling(window=5, min_periods=5).sum()

    # Volume Features
    if 'volume' in out.columns:
        vol = out['volume'].astype(float).replace(0, np.nan)
        # Relative Volume: (Current Vol / 20-day Avg Vol) - Centered around 1.0
        out['rel_vol_20'] = vol / vol.rolling(window=20, min_periods=20).mean()
        # Log Volume Change: Stationary measure of volume surges
        out['log_ret_vol'] = np.log(vol).diff()
    
    return out


def _add_event_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if 'title' in out.columns and 'title_len' not in out.columns:
        out['title_len'] = out['title'].fillna('').astype(str).str.len()
    if 'summary' in out.columns and 'summary_len' not in out.columns:
        out['summary_len'] = out['summary'].fillna('').astype(str).str.len()
    if 'event_count' not in out.columns:
        out['event_count'] = 1
    if 'event_title_count' not in out.columns and 'title' in out.columns:
        out['event_title_count'] = out['title'].fillna('').astype(str).ne('').astype(int)
    return out


def _build_lagged_event_features(
    df: pd.DataFrame,
    event_cols: List[str],
    lags: Tuple[int, ...],
) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    base = df[event_cols].copy().fillna(0.0)
    for lag in lags:
        for col in event_cols:
            out[f"{col}_lag{lag}"] = base[col].shift(lag)
    return out


def _threshold_requires_tech(cfg: DirectionConfig) -> bool:
    strategy = (cfg.flat_threshold_strategy or 'static').lower()
    return 'atr' in strategy


def _compute_flat_threshold_series(
    working: pd.DataFrame,
    cfg: DirectionConfig,
    horizon: int,
) -> Tuple[pd.Series, pd.Series]:
    """Return (up_threshold_series, down_threshold_series)"""
    base = pd.Series(cfg.flat_threshold_pct, index=working.index, dtype=float)
    strategy = (cfg.flat_threshold_strategy or 'static').lower()

    time_scale = 1.0
    if 'sqrt' in strategy:
        time_scale = np.sqrt(max(1, horizon))
    
    base = base * time_scale
    
    base_up = base.copy()
    base_down = base.copy()

    if 'atr' in strategy:
        if 'atr_14' not in working.columns:
            raise ValueError(
                "ATR-based threshold selected but 'atr_14' not present. Enable technical indicators or choose a different strategy."
            )
        price = working[cfg.price_col].astype(float).replace(0, np.nan)
        atr_pct = (working['atr_14'].astype(float) / price).abs() * 100.0
        
        base_atr = atr_pct * time_scale
        
        # Apply asymmetric factors: k_u for Up, k_d for Down
        k_u = getattr(cfg, 'atr_up_multiplier', cfg.atr_threshold_multiplier)
        k_d = getattr(cfg, 'atr_down_multiplier', cfg.atr_threshold_multiplier)
        
        scaled_up = base_atr * k_u
        scaled_down = base_atr * k_d
        
        base_up = pd.concat([base_up, scaled_up], axis=1).max(axis=1)
        base_down = pd.concat([base_down, scaled_down], axis=1).max(axis=1)
    else:
        pass

    return (
        base_up.fillna(cfg.flat_threshold_pct), 
        base_down.fillna(cfg.flat_threshold_pct)
    )


def _label_direction(
    base: pd.Series,
    future: pd.Series,
    thresholds: Tuple[pd.Series | float, pd.Series | float],
    min_threshold: float,
    cfg: DirectionConfig,
) -> pd.Series:
    pct = (future / base - 1.0) * 100.0

    if cfg.binary_direction_only and cfg.binary_zero_threshold:
        labels = np.where(pct > 0, 1, -1)
        return pd.Series(labels, index=base.index)
    
    thr_up, thr_down = thresholds
    
    if isinstance(thr_up, pd.Series):
        thr_up_vals = thr_up.reindex_like(pct).ffill().bfill().fillna(min_threshold).to_numpy()
        thr_down_vals = thr_down.reindex_like(pct).ffill().bfill().fillna(min_threshold).to_numpy()
    else:
        thr_up_vals = float(thr_up)
        thr_down_vals = float(thr_down)
        
    # Up if pct > thr_up
    # Down if pct < -thr_down
    labels = np.where(pct > thr_up_vals, 1, 
                      np.where(pct < -thr_down_vals, -1, 0))
    return pd.Series(labels, index=base.index)


def _build_supervised_for_company(
    cdf: pd.DataFrame,
    cfg: DirectionConfig,
) -> Dict[int, pd.DataFrame]:
    working = cdf.copy()
    if cfg.use_technical_indicators or _threshold_requires_tech(cfg):
        working = _add_technical_indicators(working, cfg)
    if cfg.use_event_features:
        working = _add_event_features(working)
    s = working[cfg.price_col].astype(float)
    lags = _make_lag_features(s, cfg.n_lags)
    tech_cols = [col for col in TECH_FEATURES if col in working.columns]
    event_set = EVENT_FEATURE_SETS.get((cfg.event_feature_set or 'all').lower(), EVENT_FEATURES)
    event_cols = [col for col in event_set if col in working.columns] if cfg.use_event_features else []
    event_lags = tuple(int(l) for l in (cfg.event_feature_lags or ())) if cfg.use_event_features else ()
    event_lagged = _build_lagged_event_features(working, event_cols, event_lags) if event_lags and event_cols else None

    out = {}
    for h in cfg.horizons:
        target = s.shift(-h)
        thresholds_tuple = _compute_flat_threshold_series(working, cfg, h)
        y = _label_direction(
            base=s,
            future=target,
            thresholds=thresholds_tuple,
            min_threshold=cfg.flat_threshold_pct,
            cfg=cfg,
        )
        
        meta = working[[cfg.date_col, cfg.company_col]].copy()
        meta['target_date'] = working[cfg.date_col].shift(-h)
        meta['horizon'] = h

        frames = [
            meta,
            lags,
            working[tech_cols] if tech_cols else None,
            event_lagged if event_lagged is not None else None,
            y.rename('y'),
        ]
        out_df = pd.concat([f for f in frames if f is not None], axis=1).dropna()
        if cfg.binary_direction_only and not cfg.binary_zero_threshold:
            out_df = out_df[out_df['y'] != 0]
        out[h] = out_df

    return out


def _chronological_split(n: int, test_size: float) -> Tuple[np.ndarray, np.ndarray]:
    n_test = max(1, int(round(n * test_size)))
    n_train = max(1, n - n_test)
    idx = np.arange(n)
    return idx[:n_train], idx[n_train:]


def _make_random_forest(cfg: DirectionConfig | bool) -> RandomForestClassifier:
    if isinstance(cfg, bool):
        balance = cfg
        return RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            min_samples_leaf=2,
            random_state=42,
            class_weight='balanced' if balance else None,
            n_jobs=-1,
        )

    return RandomForestClassifier(
        n_estimators=int(cfg.rf_n_estimators),
        max_depth=None if cfg.rf_max_depth in (None, 0) else int(cfg.rf_max_depth),
        min_samples_leaf=int(cfg.rf_min_samples_leaf),
        random_state=42,
        class_weight='balanced' if cfg.balance_classes else None,
        n_jobs=-1,
    )


def _make_xgboost(balance: bool, cfg: DirectionConfig) -> Any:
    if XGBClassifier is None:
        raise ImportError("xgboost is not installed. Please install it to use model_type='xgboost'.")
    base_params = dict(
        learning_rate=float(cfg.xgb_learning_rate),
        n_estimators=int(cfg.xgb_n_estimators),
        max_depth=int(cfg.xgb_max_depth),
        subsample=float(cfg.xgb_subsample),
        colsample_bytree=float(cfg.xgb_colsample_bytree),
        min_child_weight=float(cfg.xgb_min_child_weight),
        tree_method='hist',
        random_state=42,
        n_jobs=-1,
    )
    if cfg.binary_direction_only:
        params = dict(
            objective='binary:logistic',
            eval_metric='logloss',
            **base_params,
        )
    else:
        params = dict(
            objective='multi:softprob',
            num_class=3,
            eval_metric='mlogloss',
            **base_params,
        )
    return XGBClassifier(**params)


def _make_tcn_classifier(cfg: DirectionConfig) -> TemporalConvNetClassifier:
    if torch is None:
        raise ImportError("PyTorch is required for model_type='tcn'. Please install torch before using this option.")
    return TemporalConvNetClassifier(
        balance_classes=cfg.balance_classes,
        hidden_channels=cfg.tcn_hidden_channels,
        num_layers=cfg.tcn_num_layers,
        kernel_size=cfg.tcn_kernel_size,
        dropout=cfg.tcn_dropout,
        lr=cfg.tcn_lr,
        batch_size=cfg.tcn_batch_size,
        max_epochs=cfg.tcn_max_epochs,
        patience=cfg.tcn_patience,
        device=cfg.tcn_device,
    )


def _make_logistic_pipeline(balance: bool) -> Pipeline:
    if balance:
        lr = LogisticRegression(max_iter=2000, class_weight='balanced', solver='lbfgs')
    else:
        lr = LogisticRegression(max_iter=2000, solver='lbfgs')
    return Pipeline([
        ('scaler', StandardScaler(with_mean=True, with_std=True)),
        ('clf', lr)
    ])


def _make_model_for_type(model_type: str, cfg: DirectionConfig):
    model_type = (model_type or 'logistic').lower()
    if model_type == 'random_forest':
        return _make_random_forest(cfg)
    if model_type == 'xgboost':
        return _make_xgboost(cfg.balance_classes, cfg)
    if model_type == 'ensemble':
        return LogisticRandomForestEnsemble(
            balance_classes=cfg.balance_classes,
            logistic_weight=cfg.ensemble_logistic_weight,
        )
    if model_type == 'tcn':
        return _make_tcn_classifier(cfg)
    return _make_logistic_pipeline(cfg.balance_classes)


def _clf_pipeline(cfg: DirectionConfig):
    return _make_model_for_type(cfg.model_type, cfg)


def _is_xgb_model(model_type: str) -> bool:
    return (model_type or '').lower() == 'xgboost'


def _get_feature_cols(Xy: pd.DataFrame, cfg: DirectionConfig) -> List[str]:
    return [
        c for c in Xy.columns
        if c.startswith('lag_') or c in TECH_FEATURES or (cfg.use_event_features and c in EVENT_FEATURES)
        or (cfg.use_event_features and c.startswith(tuple(f"{col}_lag" for col in EVENT_FEATURES)))
        or (cfg.use_kg_features and c.startswith('kg_'))
    ]


def _evaluate_company_horizon(Xy: pd.DataFrame, cfg: DirectionConfig) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    feature_cols = _get_feature_cols(Xy, cfg)
    X = Xy[feature_cols].values
    y = Xy['y'].values

    is_xgb = _is_xgb_model(cfg.model_type)
    if is_xgb:
        y_internal, label_to_internal, internal_to_label = _encode_labels_for_model(y, cfg.model_type, cfg)
    else:
        label_to_internal = None
        internal_to_label = None
        y_internal = y

    train_idx, test_idx = _chronological_split(len(Xy), cfg.test_size)

    if len(np.unique(y_internal[train_idx])) < 2:
        metrics_df = pd.DataFrame()
        label_counts = pd.Series(y_internal[train_idx]).value_counts().to_dict()
        metrics_df.attrs['skip_reason'] = 'single_class_train'
        metrics_df.attrs['skip_detail'] = {
            'company': Xy[cfg.company_col].iloc[0],
            'horizon': int(Xy['horizon'].iloc[0]),
            'train_label_counts': label_counts,
            'n_rows': int(len(Xy)),
        }
        return metrics_df, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    model = _clf_pipeline(cfg)
    train_sample_weight = None
    if is_xgb and cfg.balance_classes:
        train_sample_weight = _compute_balanced_sample_weights(y_internal[train_idx])
    
    if train_sample_weight is not None:
        model.fit(X[train_idx], y_internal[train_idx], sample_weight=train_sample_weight)
    else:
        model.fit(X[train_idx], y_internal[train_idx])

    try:
        importance_df = _extract_feature_importance(model, feature_cols)
        importance_df['company'] = Xy[cfg.company_col].iloc[0]
        importance_df['horizon'] = Xy['horizon'].iloc[0]
    except Exception as e:
        print(f"Warning: Could not extract importance: {e}")
        importance_df = pd.DataFrame()


    tscv = TimeSeriesSplit(n_splits=min(cfg.n_splits_cv, max(2, len(Xy)//20)))
    cv_accs, cv_f1s = [], []
    for tr, va in tscv.split(X):
        if len(np.unique(y[tr])) < 2: 
            continue
        m = _clf_pipeline(cfg)
        sw = None
        if is_xgb and cfg.balance_classes:
            sw = _compute_balanced_sample_weights(y_internal[tr])
        if sw is not None:
            m.fit(X[tr], y_internal[tr], sample_weight=sw)
        else:
            m.fit(X[tr], y_internal[tr])
        p_internal = m.predict(X[va])
        if is_xgb:
            p = np.array([internal_to_label[int(val)] for val in p_internal])
        else:
            p = p_internal
        cv_accs.append(accuracy_score(y[va], p))
        cv_f1s.append(f1_score(y[va], p, average='macro'))

    # Test metrics
    y_pred_internal = model.predict(X[test_idx])
    if is_xgb:
        y_pred = np.array([internal_to_label[int(val)] for val in y_pred_internal])
    else:
        y_pred = y_pred_internal

    classes_for_proba = None
    y_proba = None
    if hasattr(model, 'predict_proba'):
        y_proba_internal = model.predict_proba(X[test_idx])
        y_proba = y_proba_internal
        if is_xgb:
            classes_raw = getattr(model, 'classes_', np.array([0, 1]))
            classes_for_proba = np.array([internal_to_label[int(cls)] for cls in classes_raw])
        else:
            default_classes = np.array([-1, 1]) if cfg.binary_direction_only else np.array([-1, 0, 1])
            classes_for_proba = getattr(model, 'classes_', default_classes)
    else:
        classes_for_proba = _target_classes(cfg)

    n_test = len(test_idx)
    final_pred = y_pred.copy()
    operable_flags = np.zeros(n_test, dtype=bool)
    margin_values = np.full(n_test, np.nan)
    dir_prob_values = np.full(n_test, np.nan)
    p_down_arr = np.full(n_test, np.nan)
    p_flat_arr = np.full(n_test, np.nan)
    p_up_arr = np.full(n_test, np.nan)

    binary_threshold = float(cfg.binary_decision_threshold)
    if (
        cfg.binary_direction_only
        and (cfg.binary_threshold_strategy or 'fixed').lower() == 'optimize'
        and hasattr(model, 'predict_proba')
        and len(train_idx) > 0
        and classes_for_proba is not None
    ):
        y_proba_train = model.predict_proba(X[train_idx])
        target_classes = _target_classes(cfg)
        proba_train = _normalize_proba_order(y_proba_train, classes_for_proba, target_classes)
        p_up_train = proba_train[:, 1]
        candidates = _binary_threshold_candidates(cfg)
        binary_threshold = _select_binary_threshold(y[train_idx], p_up_train, candidates)

    if y_proba is not None and classes_for_proba is not None and n_test > 0:
        target_classes = _target_classes(cfg)
        proba_norm = _normalize_proba_order(y_proba, classes_for_proba, target_classes)
        if cfg.binary_direction_only:
            p_down_arr = proba_norm[:, 0]
            p_up_arr = proba_norm[:, 1]
            p_flat_arr = np.zeros(n_test, dtype=float)
            dir_is_up = p_up_arr >= binary_threshold
            dir_labels = np.where(dir_is_up, 1, -1)
            dir_prob_values = np.where(dir_is_up, p_up_arr, p_down_arr)
            margin_values = np.abs(p_up_arr - p_down_arr)
            operable_flags = margin_values >= cfg.prediction_margin_threshold
            final_pred = dir_labels
        else:
            p_down_arr = proba_norm[:, 0]
            p_flat_arr = proba_norm[:, 1]
            p_up_arr = proba_norm[:, 2]
            dir_is_up = p_up_arr >= p_down_arr
            dir_labels = np.where(dir_is_up, 1, -1)
            dir_prob_values = np.where(dir_is_up, p_up_arr, p_down_arr)
            margin_values = dir_prob_values - p_flat_arr
            operable_flags = margin_values >= cfg.prediction_margin_threshold
            final_pred = np.where(operable_flags, dir_labels, 0)

    acc = accuracy_score(y[test_idx], final_pred)
    f1m = f1_score(y[test_idx], final_pred, average='macro')

    target_classes = _target_classes(cfg)
    cm = confusion_matrix(y[test_idx], final_pred, labels=target_classes, normalize='true')
    cm_labels = [LABELS[int(val)] for val in target_classes]
    cm_df = pd.DataFrame(cm, index=cm_labels, columns=cm_labels)

    pred_rows = []
    for i, row_idx in enumerate(test_idx):
        row = Xy.iloc[row_idx]
        if y_proba is not None and classes_for_proba is not None:
            proba_map = { int(cls): float(prob) for cls, prob in zip(classes_for_proba, y_proba[i]) }
        else:
            proba_map = {}
        true_label_str = LABELS[int(row['y'])]
        pred_label_str = LABELS[int(final_pred[i])] if i < len(final_pred) else LABELS[int(y_pred[i])]
        operable_flag = bool(operable_flags[i]) if i < len(operable_flags) else False
        margin_val = float(margin_values[i]) if i < len(margin_values) else np.nan
        dir_prob_val = float(dir_prob_values[i]) if i < len(dir_prob_values) else np.nan
        pred_rows.append({
            'company': row['company'],
            'base_date': row['date'],
            'target_date': row['target_date'],
            'horizon': row['horizon'],
            'true_label': true_label_str,
            'pred_label': pred_label_str,
            'proba_down': float(p_down_arr[i]) if i < len(p_down_arr) else proba_map.get(-1, np.nan),
            'proba_flat': float(p_flat_arr[i]) if i < len(p_flat_arr) else proba_map.get(0, np.nan),
            'proba_up': float(p_up_arr[i]) if i < len(p_up_arr) else proba_map.get(1, np.nan),
            'proba_dir': dir_prob_val,
            'proba_margin': margin_val,
            'operable': operable_flag,
            'is_correct': true_label_str == pred_label_str,
        })
    preds_df = pd.DataFrame(pred_rows)

    metrics_row = {
        'company': Xy['company'].iloc[0],
        'n_train': int((train_idx[-1] + 1) if len(train_idx) else 0),
        'n_test': int(len(test_idx)),
        'acc_test': float(acc),
        'f1_macro_test': float(f1m),
        'acc_cv_mean': float(np.mean(cv_accs)) if cv_accs else np.nan,
        'f1_macro_cv_mean': float(np.mean(cv_f1s)) if cv_f1s else np.nan,
        'horizon': int(Xy['horizon'].iloc[0]),
        'flat_threshold_pct': float(cfg.flat_threshold_pct),
    }
    if cfg.binary_direction_only:
        metrics_row['binary_threshold'] = float(binary_threshold)
    metrics_df = pd.DataFrame([metrics_row])

    return metrics_df, cm_df, preds_df, importance_df


def _assign_cap_buckets(
    df: pd.DataFrame,
    company_col: str,
    cap_bucket_col: str,
    cap_value_col: str,
    cap_map_path: str | None,
    cap_bins: int,
) -> pd.DataFrame:
    out = df.copy()
    if cap_bucket_col in out.columns:
        out[cap_bucket_col] = out[cap_bucket_col].astype(str)
        return out

    cap_series = None
    if cap_value_col in out.columns:
        cap_series = out[[company_col, cap_value_col]].dropna().drop_duplicates(subset=[company_col])
    elif cap_map_path:
        cap_map_df = pd.read_csv(cap_map_path)
        if cap_bucket_col in cap_map_df.columns:
            cap_map = cap_map_df.set_index(company_col)[cap_bucket_col].astype(str).to_dict()
            out[cap_bucket_col] = out[company_col].map(cap_map)
            missing = out[cap_bucket_col].isna()
            if missing.any():
                missing_companies = out.loc[missing, company_col].dropna().unique().tolist()
                raise ValueError(
                    f"Missing cap buckets for {len(missing_companies)} companies: {missing_companies[:10]}"
                )
            return out
        if cap_value_col in cap_map_df.columns:
            cap_series = cap_map_df[[company_col, cap_value_col]].dropna().drop_duplicates(subset=[company_col])

    if cap_series is None or cap_series.empty:
        raise ValueError(
            "Cap buckets are required for MoE. Provide a cap map with 'cap_bucket' or 'market_cap'."
        )

    cap_values = cap_series.set_index(company_col)[cap_value_col].astype(float)
    ranks = cap_values.rank(method='first')
    labels = [f"bin_{i+1}" for i in range(int(cap_bins))]
    if int(cap_bins) == 3:
        labels = ['small', 'mid', 'large']
    buckets = pd.qcut(ranks, q=int(cap_bins), labels=labels)
    cap_map = buckets.astype(str).to_dict()
    out[cap_bucket_col] = out[company_col].map(cap_map)
    missing = out[cap_bucket_col].isna()
    if missing.any():
        missing_companies = out.loc[missing, company_col].dropna().unique().tolist()
        raise ValueError(
            f"Missing cap buckets for {len(missing_companies)} companies: {missing_companies[:10]}"
        )
    return out


def _compute_rolling_volatility(
    df: pd.DataFrame,
    company_col: str,
    price_col: str,
    window: int,
    vol_col: str,
) -> pd.DataFrame:
    out = df.copy()
    grouped = out.groupby(company_col, observed=True)
    pct = grouped[price_col].pct_change(fill_method=None)
    rolling = (
        pct.groupby(out[company_col])
        .rolling(window=window, min_periods=window)
        .std()
        .reset_index(level=0, drop=True)
    )
    out[vol_col] = rolling
    return out


def _assign_volatility_buckets(
    df: pd.DataFrame,
    cfg: DirectionConfig,
) -> pd.DataFrame:
    out = df.copy()
    vol_col = cfg.moe_volatility_col
    if vol_col not in out.columns:
        out = _compute_rolling_volatility(
            out,
            company_col=cfg.company_col,
            price_col=cfg.price_col,
            window=cfg.moe_volatility_window,
            vol_col=vol_col,
        )

    stat = (cfg.moe_volatility_stat or 'median').lower()
    if stat == 'mean':
        company_vol = out.groupby(cfg.company_col)[vol_col].mean()
    elif stat == 'median':
        company_vol = out.groupby(cfg.company_col)[vol_col].median()
    else:
        raise ValueError("moe_volatility_stat must be 'mean' or 'median'.")

    if company_vol.isna().all():
        raise ValueError('Volatility column is empty; cannot build volatility buckets.')

    ranks = company_vol.rank(method='first')
    labels = [f"bin_{i+1}" for i in range(int(cfg.moe_cap_bins))]
    if int(cfg.moe_cap_bins) == 3:
        labels = ['low_vol', 'mid_vol', 'high_vol']
    buckets = pd.qcut(ranks, q=int(cfg.moe_cap_bins), labels=labels)
    bucket_map = buckets.astype(str).to_dict()
    out[cfg.moe_cap_bucket_col] = out[cfg.company_col].map(bucket_map)
    out['moe_volatility_stat'] = pd.to_numeric(
        out[cfg.company_col].map(company_vol.to_dict()),
        errors='coerce',
    )
    missing = out[cfg.moe_cap_bucket_col].isna()
    if missing.any():
        missing_companies = out.loc[missing, cfg.company_col].dropna().unique().tolist()
        raise ValueError(
            f"Missing volatility buckets for {len(missing_companies)} companies: {missing_companies[:10]}"
        )
    return out


def _global_date_split(dates: pd.Series, test_size: float) -> Tuple[set, set]:
    unique_dates = pd.to_datetime(dates).dropna().sort_values().unique()
    n_test = max(1, int(round(len(unique_dates) * float(test_size))))
    test_dates = set(unique_dates[-n_test:])
    train_dates = set(unique_dates[:-n_test])
    return train_dates, test_dates


def _encode_labels_for_model(y: np.ndarray, model_type: str, cfg: DirectionConfig):
    if not _is_xgb_model(model_type):
        return y, None, None
    if cfg.binary_direction_only:
        label_to_internal = {-1: 0, 1: 1}
    else:
        label_to_internal = {-1: 0, 0: 1, 1: 2}
    internal_to_label = {v: k for k, v in label_to_internal.items()}
    y_internal = np.array([label_to_internal[int(val)] for val in y], dtype=int)
    return y_internal, label_to_internal, internal_to_label


def _predict_with_model(
    Xy: pd.DataFrame,
    cfg: DirectionConfig,
    model: Any,
    model_type: str,
    test_idx: np.ndarray,
    binary_threshold: float | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    feature_cols = _get_feature_cols(Xy, cfg)
    X = Xy[feature_cols].values
    y = Xy['y'].values

    is_xgb = _is_xgb_model(model_type)
    y_pred_internal = model.predict(X[test_idx])
    if is_xgb:
        classes_raw = getattr(model, 'classes_', np.array([0, 1, 2]))
        if cfg.binary_direction_only:
            classes_for_proba = np.array([{0: -1, 1: 1}[int(cls)] for cls in classes_raw])
            y_pred = np.array([{0: -1, 1: 1}[int(val)] for val in y_pred_internal])
        else:
            classes_for_proba = np.array([{0: -1, 1: 0, 2: 1}[int(cls)] for cls in classes_raw])
            y_pred = np.array([{0: -1, 1: 0, 2: 1}[int(val)] for val in y_pred_internal])
    else:
        default_classes = np.array([-1, 1]) if cfg.binary_direction_only else np.array([-1, 0, 1])
        classes_for_proba = getattr(model, 'classes_', default_classes)
        y_pred = y_pred_internal

    y_proba = None
    if hasattr(model, 'predict_proba'):
        y_proba = model.predict_proba(X[test_idx])

    n_test = len(test_idx)
    final_pred = y_pred.copy()
    operable_flags = np.zeros(n_test, dtype=bool)
    margin_values = np.full(n_test, np.nan)
    dir_prob_values = np.full(n_test, np.nan)
    p_down_arr = np.full(n_test, np.nan)
    p_flat_arr = np.full(n_test, np.nan)
    p_up_arr = np.full(n_test, np.nan)

    if y_proba is not None and classes_for_proba is not None and n_test > 0:
        target_classes = _target_classes(cfg)
        proba_norm = _normalize_proba_order(y_proba, classes_for_proba, target_classes)
        if cfg.binary_direction_only:
            threshold = float(binary_threshold) if binary_threshold is not None else float(cfg.binary_decision_threshold)
            metrics_df, cm_df, preds_df = _finalize_from_proba(
                Xy,
                cfg,
                test_idx,
                proba_norm,
                binary_threshold=threshold,
            )
            return metrics_df, cm_df, preds_df

        class_to_idx = {int(cls): idx for idx, cls in enumerate(target_classes)}

        def _get_probs(label: int) -> np.ndarray:
            idx = class_to_idx.get(label)
            if idx is None:
                return np.zeros(n_test, dtype=float)
            return proba_norm[:, idx]

        p_down_arr = _get_probs(-1)
        p_flat_arr = _get_probs(0)
        p_up_arr = _get_probs(1)

        dir_is_up = p_up_arr >= p_down_arr
        dir_labels = np.where(dir_is_up, 1, -1)
        dir_prob_values = np.where(dir_is_up, p_up_arr, p_down_arr)
        margin_values = dir_prob_values - p_flat_arr
        operable_flags = margin_values >= cfg.prediction_margin_threshold
        final_pred = np.where(operable_flags, dir_labels, 0)

    acc = accuracy_score(y[test_idx], final_pred)
    f1m = f1_score(y[test_idx], final_pred, average='macro')

    target_classes = _target_classes(cfg)
    cm = confusion_matrix(y[test_idx], final_pred, labels=target_classes, normalize='true')
    cm_labels = [LABELS[int(val)] for val in target_classes]
    cm_df = pd.DataFrame(cm, index=cm_labels, columns=cm_labels)

    pred_rows = []
    for i, row_idx in enumerate(test_idx):
        row = Xy.iloc[row_idx]
        true_label_str = LABELS[int(row['y'])]
        pred_label_str = LABELS[int(final_pred[i])] if i < len(final_pred) else LABELS[int(y_pred[i])]
        pred_rows.append({
            'company': row['company'],
            'base_date': row['date'],
            'target_date': row['target_date'],
            'horizon': row['horizon'],
            'true_label': true_label_str,
            'pred_label': pred_label_str,
            'proba_down': float(p_down_arr[i]) if i < len(p_down_arr) else np.nan,
            'proba_flat': float(p_flat_arr[i]) if i < len(p_flat_arr) else np.nan,
            'proba_up': float(p_up_arr[i]) if i < len(p_up_arr) else np.nan,
            'proba_dir': float(dir_prob_values[i]) if i < len(dir_prob_values) else np.nan,
            'proba_margin': float(margin_values[i]) if i < len(margin_values) else np.nan,
            'operable': bool(operable_flags[i]) if i < len(operable_flags) else False,
            'is_correct': true_label_str == pred_label_str,
        })
    preds_df = pd.DataFrame(pred_rows)

    metrics_row = {
        'company': Xy['company'].iloc[0],
        'n_train': int(len(Xy) - len(test_idx)),
        'n_test': int(len(test_idx)),
        'acc_test': float(acc),
        'f1_macro_test': float(f1m),
        'acc_cv_mean': np.nan,
        'f1_macro_cv_mean': np.nan,
        'horizon': int(Xy['horizon'].iloc[0]),
        'flat_threshold_pct': float(cfg.flat_threshold_pct),
    }
    if cfg.binary_direction_only:
        metrics_row['binary_threshold'] = float(binary_threshold) if binary_threshold is not None else float(cfg.binary_decision_threshold)
    metrics_df = pd.DataFrame([metrics_row])

    return metrics_df, cm_df, preds_df


def _predict_proba_with_model(
    Xy: pd.DataFrame,
    cfg: DirectionConfig,
    model: Any,
    model_type: str,
    test_idx: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    feature_cols = _get_feature_cols(Xy, cfg)
    X = Xy[feature_cols].values
    y = Xy['y'].values

    is_xgb = _is_xgb_model(model_type)
    if hasattr(model, 'predict_proba'):
        y_proba = model.predict_proba(X[test_idx])
    else:
        y_proba = None

    if is_xgb:
        classes_raw = getattr(model, 'classes_', np.array([0, 1]))
        if cfg.binary_direction_only:
            classes_for_proba = np.array([{0: -1, 1: 1}[int(cls)] for cls in classes_raw])
        else:
            classes_for_proba = np.array([{0: -1, 1: 0, 2: 1}[int(cls)] for cls in classes_raw])
    else:
        default_classes = np.array([-1, 1]) if cfg.binary_direction_only else np.array([-1, 0, 1])
        classes_for_proba = getattr(model, 'classes_', default_classes)

    return y, y_proba, classes_for_proba


def _normalize_proba_order(
    proba: np.ndarray,
    classes_for_proba: np.ndarray,
    target_classes: np.ndarray,
) -> np.ndarray:
    if proba is None:
        return np.zeros((0, len(target_classes)))
    class_to_idx = {int(cls): idx for idx, cls in enumerate(classes_for_proba)}
    out = np.zeros((len(proba), len(target_classes)), dtype=float)
    for i, cls in enumerate(target_classes):
        idx = class_to_idx.get(int(cls))
        if idx is None:
            continue
        out[:, i] = proba[:, idx]
    return out


def _finalize_from_proba(
    Xy: pd.DataFrame,
    cfg: DirectionConfig,
    test_idx: np.ndarray,
    proba: np.ndarray,
    binary_threshold: float | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    y = Xy['y'].values
    n_test = len(test_idx)

    if n_test == 0:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    if cfg.binary_direction_only:
        p_down_arr = proba[:, 0]
        p_up_arr = proba[:, 1]
        p_flat_arr = np.zeros(n_test, dtype=float)
        threshold = float(binary_threshold) if binary_threshold is not None else float(cfg.binary_decision_threshold)
        dir_is_up = p_up_arr >= threshold
        dir_labels = np.where(dir_is_up, 1, -1)
        dir_prob_values = np.where(dir_is_up, p_up_arr, p_down_arr)
        margin_values = np.abs(p_up_arr - p_down_arr)
        operable_flags = margin_values >= cfg.prediction_margin_threshold
        final_pred = dir_labels
    else:
        p_down_arr = proba[:, 0]
        p_flat_arr = proba[:, 1]
        p_up_arr = proba[:, 2]
        dir_is_up = p_up_arr >= p_down_arr
        dir_labels = np.where(dir_is_up, 1, -1)
        dir_prob_values = np.where(dir_is_up, p_up_arr, p_down_arr)
        margin_values = dir_prob_values - p_flat_arr
        operable_flags = margin_values >= cfg.prediction_margin_threshold
        final_pred = np.where(operable_flags, dir_labels, 0)

    acc = accuracy_score(y[test_idx], final_pred)
    f1m = f1_score(y[test_idx], final_pred, average='macro')

    target_classes = _target_classes(cfg)
    cm = confusion_matrix(y[test_idx], final_pred, labels=target_classes, normalize='true')
    cm_labels = [LABELS[int(val)] for val in target_classes]
    cm_df = pd.DataFrame(cm, index=cm_labels, columns=cm_labels)

    pred_rows = []
    for i, row_idx in enumerate(test_idx):
        row = Xy.iloc[row_idx]
        true_label_str = LABELS[int(row['y'])]
        pred_label_str = LABELS[int(final_pred[i])]
        pred_rows.append({
            'company': row['company'],
            'base_date': row['date'],
            'target_date': row['target_date'],
            'horizon': row['horizon'],
            'true_label': true_label_str,
            'pred_label': pred_label_str,
            'proba_down': float(p_down_arr[i]),
            'proba_flat': float(p_flat_arr[i]),
            'proba_up': float(p_up_arr[i]),
            'proba_dir': float(dir_prob_values[i]),
            'proba_margin': float(margin_values[i]),
            'operable': bool(operable_flags[i]),
            'is_correct': true_label_str == pred_label_str,
        })
    preds_df = pd.DataFrame(pred_rows)

    metrics_row = {
        'company': Xy['company'].iloc[0],
        'n_train': int(len(Xy) - len(test_idx)),
        'n_test': int(len(test_idx)),
        'acc_test': float(acc),
        'f1_macro_test': float(f1m),
        'acc_cv_mean': np.nan,
        'f1_macro_cv_mean': np.nan,
        'horizon': int(Xy['horizon'].iloc[0]),
        'flat_threshold_pct': float(cfg.flat_threshold_pct),
    }
    metrics_df = pd.DataFrame([metrics_row])

    return metrics_df, cm_df, preds_df


def _extract_feature_importance(model: Any, feature_names: List[str]) -> pd.DataFrame:
    importances = np.zeros(len(feature_names))
    counts = 0

    def process_estimator(est):
        nonlocal counts
        if hasattr(est, 'feature_importances_'):
            nonlocal importances
            importances += est.feature_importances_
            counts += 1
        elif hasattr(est, 'coef_'):
            importances += np.abs(est.coef_).mean(axis=0)
            counts += 1
        elif hasattr(est, 'steps'):
            process_estimator(est.steps[-1][1])
    
    if isinstance(model, LogisticRandomForestEnsemble):
        process_estimator(model.rf_model)
        process_estimator(model.logistic_model)
    else:
        process_estimator(model)

    if counts > 0:
        importances /= counts
    
    return pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)


def _run_moe_pipeline(df: pd.DataFrame, cfg: DirectionConfig, outdir: Path) -> None:
    bucket_type = (cfg.moe_bucket_type or 'cap').lower()
    if bucket_type == 'volatility':
        df = _assign_volatility_buckets(df, cfg)
    elif bucket_type == 'cap':
        df = _assign_cap_buckets(
            df,
            company_col=cfg.company_col,
            cap_bucket_col=cfg.moe_cap_bucket_col,
            cap_value_col=cfg.moe_cap_value_col,
            cap_map_path=cfg.moe_cap_map_path,
            cap_bins=cfg.moe_cap_bins,
        )
    else:
        raise ValueError("moe_bucket_type must be 'cap' or 'volatility'.")

    companies = df[cfg.company_col].dropna().unique().tolist()
    gate_type = (cfg.moe_gate_type or 'hard').lower()
    if gate_type not in {'hard', 'soft'}:
        raise ValueError("moe_gate_type must be 'hard' or 'soft'.")
    per_company_by_h: Dict[int, Dict[str, pd.DataFrame]] = {h: {} for h in cfg.horizons}

    for comp in _progress(companies, desc='MoE company features'):
        cdf = df[df[cfg.company_col] == comp].reset_index(drop=True)
        if len(cdf) < (cfg.n_lags + max(cfg.horizons) + 20):
            continue
        per_h = _build_supervised_for_company(cdf, cfg)
        bucket = str(cdf[cfg.moe_cap_bucket_col].iloc[0])
        for h, Xy in per_h.items():
            if Xy.empty:
                continue
            Xy[cfg.moe_cap_bucket_col] = bucket
            per_company_by_h[h][comp] = Xy

    all_metrics: List[pd.DataFrame] = []
    all_importances: List[pd.DataFrame] = []
    overall_cm_by_h: Dict[int, np.ndarray] = {}
    per_company_cm_rows: List[Dict] = []
    operability_stats: List[Dict[str, Any]] = []
    skipped_cases: List[Dict[str, Any]] = []
    moe_bucket_metrics: List[Dict[str, Any]] = []
    bucket_thresholds: Dict[Tuple[str, int], float] = {}

    target_classes = _target_classes(cfg)
    n_classes = len(target_classes)

    for h in _progress(cfg.horizons, desc='MoE horizons'):
        preds_all = []
        cms_sum = np.zeros((n_classes, n_classes), dtype=float)
        total_weight = 0.0

        bucket_to_companies: Dict[str, Dict[str, pd.DataFrame]] = {}
        for comp, Xy in per_company_by_h[h].items():
            bucket = str(Xy[cfg.moe_cap_bucket_col].iloc[0])
            bucket_to_companies.setdefault(bucket, {})[comp] = Xy

        expert_models: Dict[str, Any] = {}
        bucket_centroids: Dict[str, float] = {}

        if gate_type == 'soft' and cfg.moe_bucket_type == 'volatility':
            vol_stats = df[[cfg.company_col, 'moe_volatility_stat']].dropna().drop_duplicates()
            vol_stats['moe_volatility_stat'] = pd.to_numeric(
                vol_stats['moe_volatility_stat'],
                errors='coerce',
            )
            bucket_info = df[[cfg.company_col, cfg.moe_cap_bucket_col]].dropna().drop_duplicates()
            vol_joined = vol_stats.merge(bucket_info, on=cfg.company_col, how='inner')
            vol_joined = vol_joined.dropna(subset=['moe_volatility_stat'])
            bucket_centroids = (
                vol_joined.groupby(cfg.moe_cap_bucket_col)['moe_volatility_stat']
                .mean()
                .to_dict()
            )

        for bucket, comp_map in bucket_to_companies.items():
            bucket_df = pd.concat(comp_map.values(), ignore_index=True)
            bucket_df = bucket_df.sort_values(cfg.date_col).reset_index(drop=True)
            train_dates, test_dates = _global_date_split(bucket_df[cfg.date_col], cfg.test_size)
            train_mask = bucket_df[cfg.date_col].isin(train_dates).to_numpy()
            test_mask = bucket_df[cfg.date_col].isin(test_dates).to_numpy()

            if len(np.unique(bucket_df.loc[train_mask, 'y'].values)) < 2:
                skipped_cases.append({
                    'company': f'bucket:{bucket}',
                    'horizon': int(h),
                    'reason': 'single_class_train',
                    'train_label_counts': bucket_df.loc[train_mask, 'y'].value_counts().to_dict(),
                    'n_rows': int(len(bucket_df)),
                })
                warnings.warn(
                    f"Skipping bucket {bucket} horizon {h} (single_class_train).",
                    RuntimeWarning,
                )
                continue

            model_type = cfg.moe_expert_model
            feature_cols = _get_feature_cols(bucket_df, cfg)
            X = bucket_df[feature_cols].values
            y = bucket_df['y'].values
            y_internal, _, _ = _encode_labels_for_model(y, model_type, cfg)

            model = _make_model_for_type(model_type, cfg)
            train_sample_weight = None
            if _is_xgb_model(model_type) and cfg.balance_classes:
                train_sample_weight = _compute_balanced_sample_weights(y_internal[train_mask])

            if train_sample_weight is not None:
                model.fit(X[train_mask], y_internal[train_mask], sample_weight=train_sample_weight)
            else:
                model.fit(X[train_mask], y_internal[train_mask])

            if cfg.binary_direction_only:
                threshold = float(cfg.binary_decision_threshold)
                if (
                    (cfg.binary_threshold_strategy or 'fixed').lower() == 'optimize'
                    and hasattr(model, 'predict_proba')
                ):
                    proba_train = model.predict_proba(X[train_mask])
                    if _is_xgb_model(model_type):
                        classes_raw = getattr(model, 'classes_', np.array([0, 1]))
                        classes_for_proba = np.array([{0: -1, 1: 1}[int(cls)] for cls in classes_raw])
                    else:
                        classes_for_proba = getattr(model, 'classes_', np.array([-1, 1]))
                    target_classes = _target_classes(cfg)
                    proba_norm = _normalize_proba_order(proba_train, classes_for_proba, target_classes)
                    p_up_train = proba_norm[:, 1]
                    candidates = _binary_threshold_candidates(cfg)
                    threshold = _select_binary_threshold(y[train_mask], p_up_train, candidates)
                bucket_thresholds[(bucket, int(h))] = threshold
            else:
                bucket_thresholds[(bucket, int(h))] = float(cfg.binary_decision_threshold)

            expert_models[bucket] = model

            test_idx_bucket = np.where(test_mask)[0]
            if len(test_idx_bucket) > 0:
                metrics_df, cm_df, preds_df = _predict_with_model(
                    bucket_df,
                    cfg,
                    model,
                    model_type,
                    test_idx_bucket,
                    binary_threshold=bucket_thresholds.get((bucket, int(h))),
                )
                moe_bucket_metrics.append({
                    'bucket': bucket,
                    'horizon': int(h),
                    'n_train': int(train_mask.sum()),
                    'n_test': int(len(test_idx_bucket)),
                    'acc_test': float(metrics_df['acc_test'].iloc[0]),
                    'f1_macro_test': float(metrics_df['f1_macro_test'].iloc[0]),
                })

            try:
                importance_df = _extract_feature_importance(model, feature_cols)
                importance_df['bucket'] = bucket
                importance_df['horizon'] = h
                all_importances.append(importance_df)
            except Exception as e:
                print(f"Warning: Could not extract importance for bucket {bucket} h{h}: {e}")

            for comp, Xy in comp_map.items():
                test_idx = np.where(Xy[cfg.date_col].isin(test_dates))[0]
                if len(test_idx) == 0:
                    continue
                if gate_type == 'soft' and cfg.moe_bucket_type == 'volatility' and bucket_centroids:
                    company_vol = float(Xy['moe_volatility_stat'].iloc[0]) if 'moe_volatility_stat' in Xy.columns else np.nan
                    if np.isnan(company_vol):
                        weights = {bucket: 1.0}
                    else:
                        distances = {
                            b: abs(company_vol - float(center))
                            for b, center in bucket_centroids.items()
                        }
                        temp = max(1e-6, float(cfg.moe_gate_temperature))
                        scores = {b: -d / temp for b, d in distances.items()}
                        max_score = max(scores.values()) if scores else 0.0
                        exp_scores = {b: np.exp(s - max_score) for b, s in scores.items()}
                        total = sum(exp_scores.values()) if exp_scores else 1.0
                        weights = {b: v / total for b, v in exp_scores.items()}

                    blended = None
                    for b, weight in weights.items():
                        expert = expert_models.get(b)
                        if expert is None:
                            continue
                        _, proba, classes_for_proba = _predict_proba_with_model(
                            Xy,
                            cfg,
                            expert,
                            model_type,
                            test_idx,
                        )
                        if proba is None:
                            continue
                        target_classes = _target_classes(cfg)
                        proba_norm = _normalize_proba_order(proba, classes_for_proba, target_classes)
                        if blended is None:
                            blended = weight * proba_norm
                        else:
                            blended += weight * proba_norm

                    if blended is None:
                        metrics_df, cm_df, preds_df = _predict_with_model(
                            Xy,
                            cfg,
                            model,
                            model_type,
                            test_idx,
                            binary_threshold=bucket_thresholds.get((bucket, int(h))),
                        )
                    else:
                        metrics_df, cm_df, preds_df = _finalize_from_proba(
                            Xy,
                            cfg,
                            test_idx,
                            blended,
                            binary_threshold=bucket_thresholds.get((bucket, int(h))),
                        )
                else:
                    metrics_df, cm_df, preds_df = _predict_with_model(
                        Xy,
                        cfg,
                        model,
                        model_type,
                        test_idx,
                        binary_threshold=bucket_thresholds.get((bucket, int(h))),
                    )
                metrics_df['cap_bucket'] = bucket
                metrics_df['moe_expert_model'] = model_type
                metrics_df['moe_gate_type'] = gate_type
                preds_df['cap_bucket'] = bucket
                preds_df['moe_expert_model'] = model_type
                preds_df['moe_gate_type'] = gate_type

                all_metrics.append(metrics_df)
                preds_all.append(preds_df)

                n_test = metrics_df['n_test'].iloc[0]
                cms_sum += cm_df.values * n_test
                total_weight += n_test

                row = cm_df.copy()
                row.insert(0, 'company', comp)
                row.insert(1, 'horizon', h)
                row.insert(2, 'cap_bucket', bucket)
                per_company_cm_rows.append(row)

        if preds_all:
            preds_concat = pd.concat(preds_all, ignore_index=True)
            preds_concat.to_csv(outdir / f'direction_preds_h{h}.csv', index=False)

            operable_mask = preds_concat['operable']
            operable_n = int(operable_mask.sum())
            total_preds = int(len(preds_concat))
            operable_accuracy = float(preds_concat.loc[operable_mask, 'is_correct'].mean()) if operable_n > 0 else np.nan
            operability_stats.append({
                'horizon': h,
                'total_predictions': total_preds,
                'operable_predictions': operable_n,
                'operable_share': float(operable_n / total_preds) if total_preds > 0 else np.nan,
                'operable_accuracy': operable_accuracy,
            })

        if total_weight > 0:
            overall = cms_sum / total_weight
            overall_cm_by_h[h] = overall
            cm_labels = [LABELS[int(val)] for val in target_classes]
            overall_df = pd.DataFrame(overall, index=cm_labels, columns=cm_labels)
            overall_df.to_csv(outdir / f'direction_confusion_overall_h{h}.csv')

    metrics_summary_records: List[Dict[str, Any]] = []
    if all_metrics:
        metrics_concat = pd.concat(all_metrics, ignore_index=True)
        metrics_concat.to_csv(outdir / 'direction_classification_metrics.csv', index=False)
        metrics_summary_records = (
            metrics_concat
            .groupby('horizon')[['acc_test', 'f1_macro_test']]
            .mean()
            .reset_index()
            .to_dict('records')
        )

    if all_importances:
        imp_df = pd.concat(all_importances, ignore_index=True)
        summary = (
            imp_df
            .groupby(['horizon', 'bucket', 'feature'])['importance']
            .mean()
            .reset_index()
        )
        summary = summary.sort_values(['horizon', 'bucket', 'importance'], ascending=[True, True, False])
        summary.to_csv(outdir / 'moe_feature_importance_summary.csv', index=False)

    if per_company_cm_rows:
        pd.concat(per_company_cm_rows, ignore_index=True).to_csv(outdir / 'direction_confusion_per_company.csv', index=True)

    if moe_bucket_metrics:
        pd.DataFrame(moe_bucket_metrics).to_csv(outdir / 'moe_bucket_metrics.csv', index=False)

    with open(outdir / 'direction_readme.txt', 'w') as fh:
        fh.write(
            'Direction classification pipeline (MoE)\n'
            f'Model type: {cfg.model_type}\n'
            f'MoE expert model: {cfg.moe_expert_model}\n'
            f'MoE bucket type: {cfg.moe_bucket_type}\n'
            f'MoE gate type: {cfg.moe_gate_type}\n'
            f'MoE gate temperature: {cfg.moe_gate_temperature}\n'
            f'Binary direction only: {cfg.binary_direction_only}\n'
            f'MoE cap map path: {cfg.moe_cap_map_path}\n'
            f'MoE cap bucket column: {cfg.moe_cap_bucket_col}\n'
            f'MoE cap value column: {cfg.moe_cap_value_col}\n'
            f'MoE cap bins: {cfg.moe_cap_bins}\n'
            f'MoE volatility column: {cfg.moe_volatility_col}\n'
            f'MoE volatility window: {cfg.moe_volatility_window}\n'
            f'MoE volatility stat: {cfg.moe_volatility_stat}\n'
            f'Use technical indicators: {cfg.use_technical_indicators}\n'
            f'Use event features: {cfg.use_event_features}\n'
            f'Event feature lags: {list(cfg.event_feature_lags)}\n'
            f'Event feature set: {cfg.event_feature_set}\n'
            f'Use KG features: {cfg.use_kg_features}\n'
            f'KG URI: {cfg.kg_uri}\n'
            f'KG database: {cfg.kg_database}\n'
            f'KG timeout (s): {cfg.kg_timeout_s}\n'
            f'KG fill value: {cfg.kg_fill_value}\n'
            f'Aggregate daily: {cfg.aggregate_daily}\n'
            f'Horizons: {list(cfg.horizons)}\n'
            f'Lags: {cfg.n_lags}\n'
            f'Price column: {cfg.price_col}\n'
            f'Flat threshold (%): {cfg.flat_threshold_pct}\n'
            f'Flat threshold strategy: {cfg.flat_threshold_strategy}\n'
            f'ATR threshold multiplier: {cfg.atr_threshold_multiplier}\n'
            f'Ensemble logistic weight: {cfg.ensemble_logistic_weight}\n'
            f'Prediction margin threshold: {cfg.prediction_margin_threshold}\n'
            f'Log run metadata: {cfg.log_run_metadata}\n'
            f'Test size (proportion): {cfg.test_size}\n'
            'Labels: -1=down, 0=flat, 1=up. Confusion matrices are row-normalized by true class.\n'
        )

    if cfg.log_run_metadata:
        summary_payload = {
            'timestamp_utc': datetime.utcnow().isoformat() + 'Z',
            'output_dir': str(outdir.resolve()),
            'config': _config_to_serializable(cfg),
            'metrics_summary': metrics_summary_records,
            'operability_summary': operability_stats,
            'skipped_cases': skipped_cases,
            'files_written': sorted([p.name for p in outdir.glob('*') if p.is_file()]),
        }
        with open(outdir / 'run_summary.json', 'w') as fh:
            json.dump(summary_payload, fh, indent=2, default=_json_serializer)


def run_direction_pipeline(
    df: pd.DataFrame,
    output_dir: Path | str,
    horizons: Iterable[int] = (1,2,3,4,5),
    n_lags: int = 10,
    price_col: str = 'ohlc_avg',
    company_col: str = 'company',
    date_col: str = 'date',
    flat_threshold_pct: float = 0.2,
    test_size: float = 0.2,
    n_splits_cv: int = 5,
    balance_classes: bool = True,
    use_technical_indicators: bool = True,
    use_event_features: bool = False,
    event_feature_lags: Iterable[int] = (1, 2, 3),
    event_feature_set: str = 'dense_only',
    use_kg_features: bool = False,
    kg_uri: str = 'neo4j://127.0.0.1:7687',
    kg_user: str | None = None,
    kg_password: str | None = None,
    kg_database: str = 'neo4j',
    kg_timeout_s: float = 30.0,
    kg_fill_value: float = 0.0,
    model_type: str = 'logistic',
    aggregate_daily: bool = True,
    flat_threshold_strategy: str = 'static',
    atr_threshold_multiplier: float = 1.0,
    atr_up_multiplier: float = 1.0,
    atr_down_multiplier: float = 0.8,
    ensemble_logistic_weight: float = 0.5,
    prediction_margin_threshold: float = 0.1,
    log_run_metadata: bool = True,
    tcn_hidden_channels: int = 64,
    tcn_num_layers: int = 3,
    tcn_kernel_size: int = 3,
    tcn_dropout: float = 0.1,
    tcn_lr: float = 1e-3,
    tcn_batch_size: int = 256,
    tcn_max_epochs: int = 50,
    tcn_patience: int = 6,
    tcn_device: str = 'auto',
    moe_expert_model: str = 'ensemble',
    moe_cap_map_path: str | None = None,
    moe_cap_bucket_col: str = 'cap_bucket',
    moe_cap_value_col: str = 'market_cap',
    moe_cap_bins: int = 3,
    moe_bucket_type: str = 'cap',
    moe_volatility_col: str = 'rolling_vol_20',
    moe_volatility_window: int = 20,
    moe_volatility_stat: str = 'median',
    moe_gate_type: str = 'hard',
    moe_gate_temperature: float = 1.0,
    binary_direction_only: bool = False,
    binary_zero_threshold: bool = True,
    binary_threshold_strategy: str = 'fixed',
    binary_decision_threshold: float = 0.5,
    binary_threshold_min: float = 0.4,
    binary_threshold_max: float = 0.6,
    binary_threshold_step: float = 0.02,
    rf_n_estimators: int = 400,
    rf_max_depth: int | None = None,
    rf_min_samples_leaf: int = 2,
    xgb_learning_rate: float = 0.05,
    xgb_n_estimators: int = 600,
    xgb_max_depth: int = 6,
    xgb_subsample: float = 0.9,
    xgb_colsample_bytree: float = 0.9,
    xgb_min_child_weight: float = 1.0,
) -> None:
    cfg = DirectionConfig(
        horizons=tuple(int(h) for h in horizons),
        n_lags=int(n_lags),
        price_col=price_col,
        company_col=company_col,
        date_col=date_col,
        flat_threshold_pct=float(flat_threshold_pct),
        test_size=float(test_size),
        n_splits_cv=int(n_splits_cv),
        balance_classes=bool(balance_classes),
        use_technical_indicators=bool(use_technical_indicators),
        use_event_features=bool(use_event_features),
        event_feature_lags=tuple(int(l) for l in event_feature_lags),
        event_feature_set=str(event_feature_set),
        use_kg_features=bool(use_kg_features),
        kg_uri=str(kg_uri),
        kg_user=str(kg_user) if kg_user else None,
        kg_password=str(kg_password) if kg_password else None,
        kg_database=str(kg_database),
        kg_timeout_s=float(kg_timeout_s),
        kg_fill_value=float(kg_fill_value),
        model_type=model_type,
        aggregate_daily=bool(aggregate_daily),
        flat_threshold_strategy=flat_threshold_strategy,
        atr_threshold_multiplier=float(atr_threshold_multiplier),
        atr_up_multiplier=float(atr_up_multiplier),
        atr_down_multiplier=float(atr_down_multiplier),
        ensemble_logistic_weight=float(ensemble_logistic_weight),
        prediction_margin_threshold=float(prediction_margin_threshold),
        log_run_metadata=bool(log_run_metadata),
        tcn_hidden_channels=int(tcn_hidden_channels),
        tcn_num_layers=int(tcn_num_layers),
        tcn_kernel_size=int(tcn_kernel_size),
        tcn_dropout=float(tcn_dropout),
        tcn_lr=float(tcn_lr),
        tcn_batch_size=int(tcn_batch_size),
        tcn_max_epochs=int(tcn_max_epochs),
        tcn_patience=int(tcn_patience),
        tcn_device=tcn_device,
        moe_expert_model=str(moe_expert_model),
        moe_cap_map_path=str(moe_cap_map_path) if moe_cap_map_path else None,
        moe_cap_bucket_col=str(moe_cap_bucket_col),
        moe_cap_value_col=str(moe_cap_value_col),
        moe_cap_bins=int(moe_cap_bins),
        moe_bucket_type=str(moe_bucket_type),
        moe_volatility_col=str(moe_volatility_col),
        moe_volatility_window=int(moe_volatility_window),
        moe_volatility_stat=str(moe_volatility_stat),
        moe_gate_type=str(moe_gate_type),
        moe_gate_temperature=float(moe_gate_temperature),
        binary_direction_only=bool(binary_direction_only),
        binary_zero_threshold=bool(binary_zero_threshold),
        binary_threshold_strategy=str(binary_threshold_strategy),
        binary_decision_threshold=float(binary_decision_threshold),
        binary_threshold_min=float(binary_threshold_min),
        binary_threshold_max=float(binary_threshold_max),
        binary_threshold_step=float(binary_threshold_step),
        rf_n_estimators=int(rf_n_estimators),
        rf_max_depth=rf_max_depth if rf_max_depth is None else int(rf_max_depth),
        rf_min_samples_leaf=int(rf_min_samples_leaf),
        xgb_learning_rate=float(xgb_learning_rate),
        xgb_n_estimators=int(xgb_n_estimators),
        xgb_max_depth=int(xgb_max_depth),
        xgb_subsample=float(xgb_subsample),
        xgb_colsample_bytree=float(xgb_colsample_bytree),
        xgb_min_child_weight=float(xgb_min_child_weight),
    )

    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    if cfg.aggregate_daily:
        df = _aggregate_daily(df, cfg)

    df = _ensure_price_col(df, cfg.price_col)
    df = _sort_df(df, cfg.company_col, cfg.date_col)

    if cfg.use_kg_features:
        df = attach_kg_snapshot_features(
            df,
            company_col=cfg.company_col,
            kg_uri=cfg.kg_uri,
            kg_user=cfg.kg_user,
            kg_password=cfg.kg_password,
            kg_database=cfg.kg_database,
            kg_timeout_s=cfg.kg_timeout_s,
            kg_fill_value=cfg.kg_fill_value,
        )

    if (cfg.model_type or '').lower() == 'moe':
        _run_moe_pipeline(df, cfg, outdir)
        return

    companies = df[cfg.company_col].dropna().unique().tolist()

    all_metrics: List[pd.DataFrame] = []
    all_importances = []
    overall_cm_by_h: Dict[int, np.ndarray] = {}
    per_company_cm_rows: List[Dict] = []
    operability_stats: List[Dict[str, Any]] = []
    skipped_cases: List[Dict[str, Any]] = []

    target_classes = _target_classes(cfg)
    n_classes = len(target_classes)

    for h in _progress(cfg.horizons, desc='Horizons'):
        preds_all = []
        cms_sum = np.zeros((n_classes, n_classes), dtype=float)
        total_weight = 0.0

        for comp in _progress(companies, desc=f'H{h} companies', total=len(companies)):
            cdf = df[df[cfg.company_col] == comp].reset_index(drop=True)
            if len(cdf) < (cfg.n_lags + h + 20):
                # not enough history
                continue
            per_h = _build_supervised_for_company(cdf, cfg)[h]
            if per_h.empty:
                continue

            metrics_df, cm_df, preds_df, import_df = _evaluate_company_horizon(per_h, cfg)
            if metrics_df.empty:
                skip_detail = metrics_df.attrs.get('skip_detail', {})
                skip_reason = metrics_df.attrs.get('skip_reason', 'unknown')
                skip_payload = {
                    'company': skip_detail.get('company', comp),
                    'horizon': skip_detail.get('horizon', h),
                    'reason': skip_reason,
                    'train_label_counts': skip_detail.get('train_label_counts', {}),
                    'n_rows': skip_detail.get('n_rows', int(len(per_h))),
                }
                skipped_cases.append(skip_payload)
                warnings.warn(
                    f"Skipping {skip_payload['company']} horizon {skip_payload['horizon']} ({skip_reason}).",
                    RuntimeWarning,
                )
                continue
            all_metrics.append(metrics_df)
            preds_all.append(preds_df)
            all_importances.append(import_df)

            n_test = metrics_df['n_test'].iloc[0]
            cms_sum += cm_df.values * n_test
            total_weight += n_test

            row = cm_df.copy()
            row.insert(0, 'company', comp)
            row.insert(1, 'horizon', h)
            per_company_cm_rows.append(row)

        if preds_all:
            preds_concat = pd.concat(preds_all, ignore_index=True)
            preds_concat.to_csv(outdir / f'direction_preds_h{h}.csv', index=False)

            operable_mask = preds_concat['operable']
            operable_n = int(operable_mask.sum())
            total_preds = int(len(preds_concat))
            operable_accuracy = float(preds_concat.loc[operable_mask, 'is_correct'].mean()) if operable_n > 0 else np.nan
            operability_stats.append({
                'horizon': h,
                'total_predictions': total_preds,
                'operable_predictions': operable_n,
                'operable_share': float(operable_n / total_preds) if total_preds > 0 else np.nan,
                'operable_accuracy': operable_accuracy,
            })


        if total_weight > 0:
            overall = cms_sum / total_weight
            overall_cm_by_h[h] = overall
            cm_labels = [LABELS[int(val)] for val in target_classes]
            overall_df = pd.DataFrame(overall, index=cm_labels, columns=cm_labels)
            overall_df.to_csv(outdir / f'direction_confusion_overall_h{h}.csv')

    metrics_summary_records: List[Dict[str, Any]] = []
    if all_metrics:
        metrics_concat = pd.concat(all_metrics, ignore_index=True)
        metrics_concat.to_csv(outdir / 'direction_classification_metrics.csv', index=False)
        metrics_summary_records = (
            metrics_concat
            .groupby('horizon')[['acc_test', 'f1_macro_test', 'acc_cv_mean', 'f1_macro_cv_mean']]
            .mean()
            .reset_index()
            .to_dict('records')
        )
    
    if all_importances:
        imp_df = pd.concat(all_importances, ignore_index=True)
        summary = imp_df.groupby(['horizon', 'feature'])['importance'].mean().reset_index()
        summary = summary.sort_values(['horizon', 'importance'], ascending=[True, False])
        summary.to_csv(outdir / 'feature_importance_summary.csv', index=False)
    
    if per_company_cm_rows:
        pd.concat(per_company_cm_rows, ignore_index=True).to_csv(outdir / 'direction_confusion_per_company.csv', index=True)

    with open(outdir / 'direction_readme.txt', 'w') as fh:
        fh.write(
            'Direction classification pipeline\n'
            f'Model type: {cfg.model_type}\n'
            f'Use technical indicators: {cfg.use_technical_indicators}\n'
            f'Use event features: {cfg.use_event_features}\n'
            f'Event feature lags: {list(cfg.event_feature_lags)}\n'
            f'Event feature set: {cfg.event_feature_set}\n'
            f'Use KG features: {cfg.use_kg_features}\n'
            f'KG URI: {cfg.kg_uri}\n'
            f'KG database: {cfg.kg_database}\n'
            f'KG timeout (s): {cfg.kg_timeout_s}\n'
            f'KG fill value: {cfg.kg_fill_value}\n'
            f'Aggregate daily: {cfg.aggregate_daily}\n'
            f'Horizons: {list(cfg.horizons)}\n'
            f'Lags: {cfg.n_lags}\n'
            f'Price column: {cfg.price_col}\n'
            f'Flat threshold (%): {cfg.flat_threshold_pct}\n'
            f'Flat threshold strategy: {cfg.flat_threshold_strategy}\n'
            f'ATR threshold multiplier: {cfg.atr_threshold_multiplier}\n'
            f'Ensemble logistic weight: {cfg.ensemble_logistic_weight}\n'
            f'Prediction margin threshold: {cfg.prediction_margin_threshold}\n'
            f'Log run metadata: {cfg.log_run_metadata}\n'
            f'Test size (proportion): {cfg.test_size}\n'
            'Labels: -1=down, 0=flat, 1=up. Confusion matrices are row-normalized by true class.\n'
        )

    if cfg.log_run_metadata:
        summary_payload = {
            'timestamp_utc': datetime.utcnow().isoformat() + 'Z',
            'output_dir': str(outdir.resolve()),
            'config': _config_to_serializable(cfg),
            'metrics_summary': metrics_summary_records,
            'operability_summary': operability_stats,
            'skipped_cases': skipped_cases,
            'files_written': sorted([p.name for p in outdir.glob('*') if p.is_file()]),
        }
        with open(outdir / 'run_summary.json', 'w') as fh:
            json.dump(summary_payload, fh, indent=2, default=_json_serializer)
