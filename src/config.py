import os
from pathlib import Path

DATA_ARCHIVE = Path(os.getenv("DATA_ARCHIVE", "data/marketscreener-2026-10-v1.zip"))
MODEL_DIR = Path(os.getenv("MODEL_DIR", "artifacts/direction_1m"))
MODEL_PATH = Path(os.getenv("MODEL_PATH", MODEL_DIR / "model.cbm"))
MANIFEST_PATH = Path(os.getenv("MANIFEST_PATH", MODEL_DIR / "model-manifest.json"))
MODEL_VERSION = os.getenv("MODEL_VERSION", "direction-1m-catboost-v2")
STATE_PATH = Path(os.getenv("STATE_PATH", "state/results.sqlite"))
REPLAY = os.getenv("HISTORICAL_REPLAY", "0") == "1"
RETRIES = max(0, int(os.getenv("RETRIES", "2")))
STALE_SECONDS = int(os.getenv("STALE_SECONDS", "180"))
CONFIG = {
    "timeframe": "1m",
    "bar_ms": 60_000,
    "lookback": 64,
    "horizon": 10,
    "deadband_quantile": 0.5,
    "stable_fraction": 0.6,
    "train_fraction": 0.6,
    "validation_fraction": 0.2,
    "max_train_rows": 200_000,
    "max_validation_rows": 100_000,
    "seed": 42,
    "stale_after_seconds": 180,
}

MODEL_PARAMS = {
    "iterations": 100,
    "depth": 6,
    "learning_rate": 0.05,
    "l2_leaf_reg": 3.0,
    "random_seed": 42,
    "thread_count": 4,
    "early_stopping_rounds": 30,
}

RAW_COLUMNS = [
    "timestamp",
    "symbol",
    "rd_value",
    "open",
    "high",
    "low",
    "close",
    "volume",
]
API_COLUMNS = ["rd_value", "open", "high", "low", "close", "volume"]
NUMERIC_COLUMNS = [column for column in RAW_COLUMNS if column != "symbol"]

FEATURE_NAMES = [
    "return_1",
    "return_3",
    "return_5",
    "return_10",
    "sma_gap_10",
    "volatility_10",
    "return_scaled_10",
    "relative_volume_10",
    "range_pct",
    "body_pct",
    "volume_log_change",
    "rd_change",
]
LABELS = [-1, 0, 1]
LABEL_NAMES = {-1: "SELL_HOLD", 0: "NEUTRAL", 1: "BUY_HOLD"}


NO_RD_FEATURES = [name for name in FEATURE_NAMES if name != "rd_change"]
