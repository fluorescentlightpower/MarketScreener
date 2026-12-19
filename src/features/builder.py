import numpy as np
import pandas as pd

from src.config import CONFIG, FEATURE_NAMES


def calculate_returns(data, result):
    close = data["close"].astype(float)
    for period in (1, 3, 5, 10):
        result[f"return_{period}"] = close.pct_change(period, fill_method=None)
    result["sma_gap_10"] = close / close.rolling(10).mean() - 1
    result["volatility_10"] = result["return_1"].rolling(10).std(ddof=0)
    return result


def calculate_features(data):
    result = pd.DataFrame(index=data.index)
    result = calculate_returns(data, result)
    close = data["close"].astype(float)
    volume = data["volume"].astype(float)
    volatility = result["volatility_10"].replace(0, np.nan)
    mean_volume = volume.rolling(10).mean().replace(0, np.nan)
    result["return_scaled_10"] = result["return_1"].div(volatility).fillna(0)
    result["relative_volume_10"] = volume.div(mean_volume).fillna(0)
    result["range_pct"] = (data["high"] - data["low"]) / close.replace(0, np.nan)
    result["body_pct"] = (close - data["open"]) / data["open"].replace(0, np.nan)
    result["volume_log_change"] = np.log1p(volume.where(volume >= 0)).diff()
    result["rd_change"] = data["rd_value"].astype(float).diff()
    return result


def build_feature_frame(frame):
    if frame["symbol"].nunique(dropna=False) != 1:
        raise ValueError("Expected one symbol")
    data = frame.sort_values("timestamp").reset_index(drop=True)
    result = data[["timestamp", "symbol"]].copy().join(calculate_features(data))
    minute_steps = data["timestamp"].diff().eq(60_000)
    result["valid_window"] = (
        minute_steps.rolling(CONFIG["lookback"] - 1, min_periods=CONFIG["lookback"] - 1)
        .sum()
        .eq(CONFIG["lookback"] - 1)
    )
    return result


def last_online_features(frame):
    features = build_feature_frame(frame)
    last = features.iloc[-1]
    values = last[FEATURE_NAMES]
    finite = np.isfinite(values.to_numpy(dtype=float)).all()
    if not last["valid_window"] or not finite:
        raise ValueError("Окно не содержит полной непрерывной истории")
    return values


def last_ordered_features(frame):
    if len(frame) != CONFIG["lookback"]:
        raise ValueError("Expected 64 rows")
    features = calculate_features(frame.reset_index(drop=True))
    values = features.iloc[-1][FEATURE_NAMES]
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("Окно не содержит полной истории")
    return values
