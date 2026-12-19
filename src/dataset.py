from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.config import CONFIG, FEATURE_NAMES, NUMERIC_COLUMNS, RAW_COLUMNS
from src.features.builder import build_feature_frame
from src.labels import (
    apply_labels,
    build_label_frame,
    fit_deadband,
    mark_available_labels,
)


def archive_index(archive):
    symbols, days = {}, set()
    with ZipFile(archive) as zf:
        names = sorted(name for name in zf.namelist() if name.endswith(".csv"))
        for name in names:
            symbols.setdefault(Path(name).stem, []).append(name)
            days.add(Path(name).parts[-2])
    return symbols, sorted(days)


def split_calendar(days):
    train_end = int(len(days) * CONFIG["train_fraction"])
    validation_end = int(
        len(days) * (CONFIG["train_fraction"] + CONFIG["validation_fraction"])
    )
    if min(train_end, validation_end - train_end, len(days) - validation_end) < 1:
        raise ValueError("Недостаточно дней для train, validation и test")
    return {
        "train_days": days[:train_end],
        "validation_days": days[train_end:validation_end],
        "test_days": days[validation_end:],
        "train_boundary": days[train_end],
        "validation_boundary": days[validation_end],
    }


def read_symbol(archive, names):
    with ZipFile(archive) as zf:
        parts = [pd.read_csv(zf.open(name), usecols=RAW_COLUMNS) for name in names]
    data = pd.concat(parts, ignore_index=True)
    data["symbol"] = data["symbol"].astype(str)
    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    return data


def clean_symbol(data):
    quality = {
        "rows_read": len(data),
        "duplicate_rows_excluded": int(data.duplicated(["symbol", "timestamp"]).sum()),
    }
    data = data.drop_duplicates(["symbol", "timestamp"], keep="first")
    invalid = ~np.isfinite(data[NUMERIC_COLUMNS]).all(axis=1)
    quality["invalid_numeric_rows_excluded"] = int(invalid.sum())
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=NUMERIC_COLUMNS)
    data = data.sort_values("timestamp").reset_index(drop=True)
    return data, quality


def prepare_symbol(raw):
    features = build_feature_frame(raw)
    labels = mark_available_labels(build_label_frame(raw))
    labels = labels.drop(columns="timestamp")
    return pd.concat([features, labels], axis=1)


def boundary_ms(day):
    return int(pd.Timestamp(day, tz="UTC").timestamp() * 1000)


def split_masks(timestamps, calendar):
    train_boundary = boundary_ms(calendar["train_boundary"])
    validation_boundary = boundary_ms(calendar["validation_boundary"])
    horizon_ms = CONFIG["horizon"] * CONFIG["bar_ms"]
    return {
        "train": timestamps < train_boundary - horizon_ms,
        "validation": (
            (timestamps >= train_boundary)
            & (timestamps < validation_boundary - horizon_ms)
        ),
        "test": timestamps >= validation_boundary,
    }


def collect_parts(archive, splits, selected_symbols):
    symbols, days = archive_index(archive)
    selected_symbols = selected_symbols or sorted(symbols)
    calendar = split_calendar(days)
    collected = {name: [] for name in splits}
    quality = {
        "rows_read": 0,
        "duplicate_rows_excluded": 0,
        "invalid_numeric_rows_excluded": 0,
    }

    for symbol in selected_symbols:
        raw = read_symbol(archive, symbols[symbol])
        raw, symbol_quality = clean_symbol(raw)
        for key in quality:
            quality[key] += symbol_quality[key]
        if raw.empty:
            continue
        prepared = prepare_symbol(raw)
        masks = split_masks(prepared["timestamp"], calendar)
        for split in splits:
            if masks[split].any():
                collected[split].append(prepared.loc[masks[split]])
    return collected, calendar, quality, selected_symbols


def join_parts(collected):
    frames = {}
    for split, parts in collected.items():
        if not parts:
            raise ValueError(f"Нет данных для {split}")
        frames[split] = pd.concat(parts, ignore_index=True)
    return frames


def limit_rows(frame, split):
    limit = CONFIG.get(f"max_{split}_rows")
    if limit is not None and len(frame) > limit:
        frame = frame.sample(limit, random_state=CONFIG["seed"])
        frame = frame.sort_values("timestamp")
    return frame.reset_index(drop=True)


def finish_splits(frames, deadband):
    if "train" in frames:
        deadband = fit_deadband(frames["train"])
    if deadband is None:
        raise ValueError("Для test нужен deadband из train")

    excluded, distributions = {}, {}
    for split, frame in frames.items():
        frame = apply_labels(frame, deadband)
        finite = np.isfinite(frame[FEATURE_NAMES].to_numpy(dtype=float)).all(axis=1)
        valid = frame["valid_window"] & frame["label_is_valid"] & finite
        excluded[split] = int((~valid).sum())
        frame = frame.loc[valid].reset_index(drop=True)
        distributions[split] = {
            str(key): int(value)
            for key, value in frame["label"].value_counts().sort_index().items()
        }
        frames[split] = limit_rows(frame, split)
    return frames, float(deadband), excluded, distributions


def build_dataset(archive, splits, deadband=None, selected_symbols=None):
    collected, calendar, quality, selected = collect_parts(
        archive, splits, selected_symbols
    )
    frames = join_parts(collected)
    frames, deadband, excluded, distributions = finish_splits(frames, deadband)
    metadata = {
        "calendar": calendar,
        "symbols": selected,
        "quality": quality,
        "excluded_invalid_samples": excluded,
        "class_distribution_before_sampling": distributions,
    }
    return {"frames": frames, "deadband": deadband, "metadata": metadata}
