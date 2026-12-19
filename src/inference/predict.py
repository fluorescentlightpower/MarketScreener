import hashlib
import logging
import time

import numpy as np
import pandas as pd

from src.config import API_COLUMNS, LABEL_NAMES, MODEL_VERSION, REPLAY
from src.events import log
from src.features.builder import last_online_features
from src.inference.model_loader import load_model
from src.inference.validation import timestamp, valid_symbol, validate_window
from src.service.idempotency import Store


def window_key(item):
    return f"{item['symbol']}|1m|{item['windowEndTimestamp']}|{MODEL_VERSION}"


def no_signal(item, reason, now_ms):
    item = item if isinstance(item, dict) else {}
    symbol = item.get("symbol")
    end = item.get("windowEndTimestamp")
    result = dict(
        schema_version="direction-result-v1",
        status="NO_SIGNAL",
        reason=reason,
        symbol=symbol if valid_symbol(symbol) else "unknown",
        timeframe="1m",
        windowEndTimestamp=end if timestamp(end) else None,
        generatedAt=now_ms,
        model_version=MODEL_VERSION,
        state=None,
        state_name=None,
        probabilities=None,
        confidence=None,
        price=None,
        duplicate=False,
    )
    result["processing_id"] = hashlib.sha256(window_key(result).encode()).hexdigest()[
        :24
    ]
    return result


def predict_item(model, item, now_ms):
    raw = pd.DataFrame(item["features"], columns=API_COLUMNS, dtype=float)
    raw["timestamp"] = item["timestamps"]
    raw["symbol"] = item["symbol"]
    try:
        features = last_online_features(raw).astype(float).to_frame().T
    except (ValueError, ArithmeticError):
        return no_signal(item, "invalid_derived_features", now_ms)
    probs = np.asarray(model.predict_proba(features)[0], dtype=float)
    if (
        probs.shape != (3,)
        or not np.isfinite(probs).all()
        or (probs < 0).any()
        or (probs > 1).any()
        or abs(probs.sum() - 1) > 1e-6
    ):
        raise ValueError("invalid_probabilities")
    classes = [int(k) for k in model.classes_]
    label = classes[int(probs.argmax())]
    return dict(
        no_signal(item, "model_prediction", now_ms),
        status="OK",
        state=label,
        state_name=LABEL_NAMES[label],
        confidence=float(probs.max()),
        probabilities={LABEL_NAMES[k]: float(p) for k, p in zip(classes, probs)},
        price=float(item["features"][-1][4]),
    )


class Service:
    def __init__(self, store=None, loader=load_model, replay=REPLAY):
        self.store = store or Store()
        self.replay = replay
        self.error = None
        log("starting", model_version=MODEL_VERSION, replay=replay)
        try:
            self.model, _ = loader()
            log("model_loaded", model_version=MODEL_VERSION)
        except Exception as exc:
            if isinstance(exc, FileNotFoundError):
                from pathlib import Path

                self.error = "missing_" + Path(exc.filename).name
            else:
                self.error = str(exc) if type(exc) is ValueError else type(exc).__name__
            log("model_unavailable", logging.ERROR, reason=self.error)

    def process_one(self, envelope, item, now, job):
        reason = validate_window(envelope, item, now, self.replay)
        result = no_signal(item, reason or "model_unavailable", now)
        if reason or self.error:
            return result

        def compute():
            try:
                return predict_item(self.model, item, now)
            except Exception as exc:
                log("inference_error", logging.ERROR, error=type(exc).__name__)
                return no_signal(item, "inference_error", now)

        prediction = self.store.compute(result["processing_id"], item, compute, job)
        return prediction or no_signal(item, "window_conflict", now)

    def process_windows(self, envelope, now_ms=None, job=None):
        items = []
        for item in envelope["items"]:
            start = time.monotonic()
            result = self.process_one(
                envelope,
                item,
                now_ms if now_ms is not None else time.time_ns() // 1000000,
                job,
            )
            items.append(result)
            log(
                "direction_result",
                elapsed_ms=round((time.monotonic() - start) * 1000, 3),
                **{
                    k: result[k]
                    for k in (
                        "processing_id",
                        "model_version",
                        "symbol",
                        "timeframe",
                        "windowEndTimestamp",
                        "status",
                        "reason",
                        "duplicate",
                    )
                },
            )
        return {"schema_version": "direction-response-v1", "items": items}
