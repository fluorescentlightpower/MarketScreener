import math
import re

from src.config import API_COLUMNS, STALE_SECONDS


def timestamp(value):
    return type(value) is int and 0 <= value < 2**53


def valid_symbol(value):
    return isinstance(value, str) and re.fullmatch(r"[\w.:-]{1,128}", value) is not None


def validate_envelope(data):
    if not isinstance(data, dict):
        return "invalid_envelope"
    if data.get("timeframe") != "1m":
        return "invalid_timeframe"
    if (
        type(data.get("lookbackSteps")) is not int
        or data["lookbackSteps"] != 64
        or data.get("featureColumns") != API_COLUMNS
    ):
        return "invalid_contract"
    if not timestamp(data.get("generatedAt")):
        return "invalid_generated_at"
    if not isinstance(data.get("items"), list) or not data["items"]:
        return "invalid_items"


def validate_shape(envelope, item):
    error = validate_envelope(envelope)
    if error:
        return error
    if not isinstance(item, dict):
        return "invalid_item"
    if not valid_symbol(item.get("symbol")):
        return "invalid_symbol"
    if not isinstance(item.get("reason"), str) or "state" not in item:
        return "invalid_item"
    if item["state"] != "READY":
        return "window_not_ready"
    rows = item.get("features")
    if (
        type(item.get("pointCount")) is not int
        or item["pointCount"] != 64
        or not isinstance(rows, list)
        or len(rows) != 64
    ):
        return "invalid_window_length"
    for row in rows:
        if not isinstance(row, list) or len(row) != 6:
            return "invalid_feature_shape"
        if any(type(x) not in (int, float) for x in row):
            return "invalid_number"
        if any(abs(x) > 1.7976931348623157e308 or not math.isfinite(x) for x in row):
            return "non_finite_features"
        _, o, h, l, c, v = row
        if min(o, l, c) <= 0 or h < max(o, l, c) or l > min(o, c) or v < 0:
            return "invalid_ohlcv"


def validate_timestamps(item):
    times = item.get("timestamps")
    if not isinstance(times, list):
        return "timestamps_required"
    if (
        len(times) != 64
        or not all(map(timestamp, times))
        or any(b - a != 60000 for a, b in zip(times, times[1:]))
    ):
        return "timestamp_gap"
    bounds = [item.get("windowStartTimestamp"), item.get("windowEndTimestamp")]
    if not all(map(timestamp, bounds)) or bounds != [times[0], times[-1]]:
        return "window_boundaries_mismatch"


def validate_freshness(item, now_ms, allow_stale=False):
    age = now_ms - item["windowEndTimestamp"]
    if age < 0:
        return "future_window"
    if age < 60000:
        return "window_not_closed"
    if not allow_stale and age > STALE_SECONDS * 1000:
        return "stale_window"


def validate_window(envelope, item, now_ms, allow_stale=False):
    return (
        validate_shape(envelope, item)
        or validate_timestamps(item)
        or validate_freshness(item, now_ms, allow_stale)
    )
