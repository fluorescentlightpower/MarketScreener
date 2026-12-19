import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from src.config import CONFIG, LABEL_NAMES, LABELS


def class_metrics(y_true, y_pred):
    values = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average=None, zero_division=0
    )
    precision, recall, f1, support = values
    return {
        LABEL_NAMES[label]: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, label in enumerate(LABELS)
    }


def classification_metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
        ),
        "per_class": class_metrics(y_true, y_pred),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        "confusion_matrix_labels": LABELS,
    }


def runs(values):
    starts = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1]
    ends = np.r_[starts[1:], len(values)]
    return [
        (int(values[start]), int(start), int(end)) for start, end in zip(starts, ends)
    ]


def count_false_switches(pred):
    count = 0
    for index in range(1, len(pred) - 1):
        changed = pred[index] != pred[index - 1]
        returned = pred[index + 1] == pred[index - 1]
        count += int(changed and returned)
    return count


def detection_delays(true, pred):
    delays, missed = [], 0
    for label, start, end in runs(true):
        if label == 0:
            continue
        matches = np.flatnonzero(pred[start:end] == label)
        if len(matches):
            delays.append(int(matches[0]))
        else:
            missed += 1
    return delays, missed


def sequence_metrics(frame, predictions):
    data = frame[["timestamp", "symbol", "label"]].copy()
    data["prediction"] = predictions
    data = data.sort_values(["symbol", "timestamp"])
    durations, delays = [], []
    false_switches, missed_segments, rows_count = 0, 0, 0

    for _, symbol_data in data.groupby("symbol", sort=False):
        symbol_data = symbol_data.reset_index(drop=True)
        segments = symbol_data["timestamp"].diff().ne(CONFIG["bar_ms"]).cumsum()
        for _, segment in symbol_data.groupby(segments, sort=False):
            segment = segment.reset_index(drop=True)
            if len(segment) < 2:
                continue
            true = segment["label"].to_numpy(dtype=int)
            pred = segment["prediction"].to_numpy(dtype=int)
            rows_count += len(segment)
            durations.extend(end - start for _, start, end in runs(pred))
            false_switches += count_false_switches(pred)
            new_delays, missed = detection_delays(true, pred)
            delays.extend(new_delays)
            missed_segments += missed

    return {
        "mean_predicted_state_duration_bars": float(np.mean(durations))
        if durations
        else None,
        "false_switches_per_1000_bars": float(false_switches / rows_count * 1000)
        if rows_count
        else None,
        "mean_detection_delay_bars": float(np.mean(delays)) if delays else None,
        "missed_true_state_segments": missed_segments,
    }


def daily_macro_f1(frame, predictions):
    data = frame[["timestamp", "label"]].copy()
    data["prediction"] = predictions
    data["day"] = pd.to_datetime(data["timestamp"], unit="ms", utc=True).dt.strftime(
        "%Y-%m-%d"
    )
    return {
        day: float(
            f1_score(
                group["label"],
                group["prediction"],
                labels=LABELS,
                average="macro",
                zero_division=0,
            )
        )
        for day, group in data.groupby("day")
    }


def symbol_macro_f1(frame, predictions):
    data = frame[["symbol", "label"]].copy()
    data["prediction"] = predictions
    return {
        symbol: float(
            f1_score(
                group["label"],
                group["prediction"],
                labels=LABELS,
                average="macro",
                zero_division=0,
            )
        )
        for symbol, group in data.groupby("symbol")
    }
