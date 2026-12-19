import hashlib
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from src.config import DATA_ARCHIVE, MODEL_DIR, RAW_COLUMNS


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        while True:
            chunk = file.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def csv_quality(frame):
    numeric = frame.drop(columns="symbol").apply(pd.to_numeric, errors="coerce")
    timestamp = numeric["timestamp"]
    invalid_ohlc = numeric["high"].lt(
        numeric[["open", "close", "low"]].max(axis=1)
    ) | numeric["low"].gt(numeric[["open", "close", "high"]].min(axis=1))
    return {
        "rows": len(frame),
        "duplicate_rows": int(frame.duplicated(["symbol", "timestamp"]).sum()),
        "rows_with_missing_values": int(frame.isna().any(axis=1).sum()),
        "gap_rows": int(timestamp.diff().dropna().ne(60_000).sum()),
        "invalid_ohlc_rows": int(invalid_ohlc.sum()),
        "negative_volume_rows": int(numeric["volume"].lt(0).sum()),
        "zero_volume_rows": int(numeric["volume"].eq(0).sum()),
        "zero_range_rows": int(numeric["high"].eq(numeric["low"]).sum()),
    }


def empty_summary():
    return {
        "rows": 0,
        "duplicate_rows": 0,
        "rows_with_missing_values": 0,
        "gap_rows": 0,
        "invalid_ohlc_rows": 0,
        "negative_volume_rows": 0,
        "zero_volume_rows": 0,
        "zero_range_rows": 0,
        "schema_mismatch_files": 0,
    }


def analyze_archive(archive):
    expected = RAW_COLUMNS + ["signal_barrier"]
    summary = empty_summary()
    files, symbols, days = [], set(), set()

    with ZipFile(archive) as zf:
        names = sorted(name for name in zf.namelist() if name.endswith(".csv"))
        for name in names:
            raw = zf.read(name)
            frame = pd.read_csv(BytesIO(raw))
            record = {
                "name": name,
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
            if list(frame.columns) != expected:
                summary["schema_mismatch_files"] += 1
                record["schema_error"] = str(list(frame.columns))
                files.append(record)
                continue

            quality = csv_quality(frame)
            for key, value in quality.items():
                summary[key] += value
            symbol = (
                str(frame["symbol"].iloc[0]) if not frame.empty else Path(name).stem
            )
            symbols.add(symbol)
            days.add(Path(name).parts[-2])
            timestamp = pd.to_numeric(frame["timestamp"], errors="coerce")
            record.update(
                {
                    "rows": len(frame),
                    "symbol": symbol,
                    "start_timestamp": int(timestamp.min()),
                    "end_timestamp": int(timestamp.max()),
                }
            )
            files.append(record)

    return {
        "archive": archive.name,
        "archive_sha256": file_hash(archive),
        "csv_files": len(files),
        "symbols": len(symbols),
        "days": sorted(days),
        "summary": summary,
        "files": files,
        "signal_barrier_policy": "Только анализ схемы, в модели не используется",
    }


def audit(output="dataset-manifest.json"):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    analysis = analyze_archive(DATA_ARCHIVE)
    (MODEL_DIR / output).write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(analysis["summary"])
    if analysis["summary"]["schema_mismatch_files"]:
        raise ValueError("CSV schema mismatch")
    return analysis


if __name__ == "__main__":
    audit("audit-run.json")
