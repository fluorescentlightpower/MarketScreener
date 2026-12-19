import hashlib
import json
from zipfile import ZipFile

import numpy as np

from src.audit import file_hash
from src.config import DATA_ARCHIVE, FEATURE_NAMES, MODEL_DIR, NO_RD_FEATURES
from src.dataset import build_dataset
from src.inference.model_loader import load_cbm, load_model
from src.metrics import (
    classification_metrics,
    daily_macro_f1,
    sequence_metrics,
    symbol_macro_f1,
)


def make_predictions(test, model, no_rd_model, manifest):
    up = test["return_10"].gt(manifest["deadband"]) & test["sma_gap_10"].gt(0)
    down = test["return_10"].lt(-manifest["deadband"]) & test["sma_gap_10"].lt(0)
    return {
        "majority": np.full(len(test), manifest["majority_class"], dtype=int),
        "rule": np.select([down, up], [-1, 1], default=0).astype(int),
        "catboost": model.predict(test[FEATURE_NAMES]).astype(int).ravel(),
        "catboost_no_rd": no_rd_model.predict(test[NO_RD_FEATURES]).astype(int).ravel(),
    }


def evaluate_model(model, no_rd_model, manifest):
    dataset = build_dataset(
        DATA_ARCHIVE,
        ("test",),
        deadband=manifest["deadband"],
        selected_symbols=manifest["data"]["symbols"],
    )
    test = dataset["frames"]["test"]
    predictions = make_predictions(test, model, no_rd_model, manifest)
    results = {
        name: {
            "classification": classification_metrics(test["label"], prediction),
            "sequence": sequence_metrics(test, prediction),
            "daily_macro_f1": daily_macro_f1(test, prediction),
            "symbol_macro_f1": symbol_macro_f1(test, prediction),
        }
        for name, prediction in predictions.items()
    }
    return {
        "test_rows": len(test),
        "test_days": dataset["metadata"]["calendar"]["test_days"],
        "class_distribution": test["label"].value_counts().sort_index().to_dict(),
        "excluded_invalid_samples": dataset["metadata"]["excluded_invalid_samples"],
        "models": results,
    }


def json_value(value):
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def verify_archive(manifest):
    if file_hash(DATA_ARCHIVE) == manifest["archive_sha256"]:
        return
    audit = json.loads((MODEL_DIR / "dataset-manifest.json").read_text(encoding="utf8"))
    expected = sorted((r["name"], r["sha256"]) for r in audit["files"])
    with ZipFile(DATA_ARCHIVE) as archive:
        actual = sorted(
            (n, hashlib.sha256(archive.read(n)).hexdigest())
            for n in archive.namelist()
            if n.endswith(".csv")
        )
    if expected != actual or audit["archive_sha256"] != manifest["archive_sha256"]:
        raise ValueError("Training data mismatch")
    print("Different ZIP hash, all CSV hashes match")


if __name__ == "__main__":
    model, manifest = load_model()
    verify_archive(manifest)
    alt = load_cbm(
        MODEL_DIR / "model-no-rd.cbm", manifest["no_rd_model_sha256"], NO_RD_FEATURES
    )
    report = evaluate_model(model, alt, manifest)
    scores = {
        name: m["classification"]["macro_f1"] for name, m in report["models"].items()
    }
    report["beats_baselines_macro_f1"] = scores["catboost"] > max(
        scores["rule"], scores["majority"]
    )
    print(scores)
    (MODEL_DIR / "evaluation-run.json").write_text(
        json.dumps(json_value(report), indent=2, allow_nan=False), encoding="utf8"
    )
