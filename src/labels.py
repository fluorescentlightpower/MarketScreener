import numpy as np
import pandas as pd

from src.config import CONFIG


def future_returns(frame):
    data = frame.sort_values("timestamp").reset_index(drop=True)
    close = data["close"].astype(float)
    horizon = CONFIG["horizon"]
    result = data[["timestamp"]].copy()
    result["future_return"] = close.shift(-horizon) / close - 1
    result["label_available_timestamp"] = data["timestamp"].shift(-horizon)
    return result, close


def build_label_frame(frame):
    result, close = future_returns(frame)
    horizon = CONFIG["horizon"]
    up = pd.Series(0.0, index=close.index)
    down = pd.Series(0.0, index=close.index)
    for step in range(1, horizon + 1):
        future_close = close.shift(-step)
        up += future_close.gt(close).astype(float)
        down += future_close.lt(close).astype(float)
    result["up_fraction"] = up / horizon
    result["down_fraction"] = down / horizon
    return result


def mark_available_labels(result):
    horizon = CONFIG["horizon"]
    actual_delay = result["label_available_timestamp"] - result["timestamp"]
    result["label_is_valid"] = (
        np.isfinite(result["future_return"])
        & result["timestamp"]
        .diff()
        .eq(CONFIG["bar_ms"])
        .rolling(horizon)
        .sum()
        .shift(-horizon)
        .eq(horizon)
        & result["label_available_timestamp"].notna()
        & actual_delay.eq(horizon * 60_000)
    )
    return result


def fit_deadband(train):
    values = train.loc[train["label_is_valid"], "future_return"].abs()
    if values.empty:
        raise ValueError("Недостаточно данных для deadband")
    return float(values.quantile(CONFIG["deadband_quantile"]))


def apply_labels(frame, deadband):
    result = frame.copy()
    up = result["future_return"].gt(deadband) & result["up_fraction"].ge(
        CONFIG["stable_fraction"]
    )
    down = result["future_return"].lt(-deadband) & result["down_fraction"].ge(
        CONFIG["stable_fraction"]
    )
    result["label"] = np.select([down, up], [-1, 1], default=0).astype(int)
    return result
