import json
from datetime import UTC, datetime

import catboost
from catboost import CatBoostClassifier

from src.audit import audit, file_hash
from src.config import (
    API_COLUMNS,
    CONFIG,
    DATA_ARCHIVE,
    FEATURE_NAMES,
    LABEL_NAMES,
    MODEL_DIR,
    MODEL_PARAMS,
    MODEL_VERSION,
    NO_RD_FEATURES,
)
from src.dataset import build_dataset
from src.metrics import classification_metrics
from src.schemas import schemas


def make_model():
    params = dict(MODEL_PARAMS)
    early_stopping = params.pop("early_stopping_rounds")
    model = CatBoostClassifier(
        **params,
        loss_function="MultiClass",
        auto_class_weights="Balanced",
        eval_metric="MultiClass",
        verbose=False,
        allow_writing_files=False,
    )
    return model, early_stopping


def make_manifest(dataset, validation_metrics, no_rd_metrics):
    return {
        "schema_version": "model-manifest-v1",
        "model_version": MODEL_VERSION,
        "created_at": datetime.now(UTC).isoformat(),
        "timeframe": "1m",
        "model_file": "model.cbm",
        "model_sha256": file_hash(MODEL_DIR / "model.cbm"),
        "model_type": "CatBoostClassifier",
        "catboost_version": catboost.__version__,
        "feature_schema_version": "direction-features-v2",
        "feature_names": FEATURE_NAMES,
        "raw_columns": API_COLUMNS,
        "label_names": {str(key): value for key, value in LABEL_NAMES.items()},
        "majority_class": int(dataset["frames"]["train"]["label"].mode().iloc[0]),
        "deadband": dataset["deadband"],
        "horizon": CONFIG["horizon"],
        "lookback": CONFIG["lookback"],
        "stale_after_seconds": CONFIG["stale_after_seconds"],
        "archive_sha256": file_hash(DATA_ARCHIVE),
        "data": dataset["metadata"],
        "rows_after_sampling": {
            name: len(frame) for name, frame in dataset["frames"].items()
        },
        "config": {**CONFIG, "model": MODEL_PARAMS},
        "validation_metrics": validation_metrics,
        "no_rd_model_file": "model-no-rd.cbm",
        "no_rd_model_sha256": file_hash(MODEL_DIR / "model-no-rd.cbm"),
        "no_rd_feature_names": NO_RD_FEATURES,
        "no_rd_validation_metrics": no_rd_metrics,
    }


def fit_model(train, validation, feature_names):
    model, early_stopping = make_model()
    model.fit(
        train[feature_names],
        train["label"],
        eval_set=(validation[feature_names], validation["label"]),
        early_stopping_rounds=early_stopping,
    )
    prediction = model.predict(validation[feature_names]).astype(int).ravel()
    metrics = classification_metrics(validation["label"], prediction)
    return model, metrics


def train_model():
    if (MODEL_DIR / "model.cbm").exists():
        raise FileExistsError("Use a new MODEL_DIR")
    audit()
    dataset = build_dataset(DATA_ARCHIVE, ("train", "validation"))
    train = dataset["frames"]["train"]
    validation = dataset["frames"]["validation"]
    if train["label"].nunique() != 3:
        raise ValueError("В train должны быть все три классы")

    model, metrics = fit_model(train, validation, FEATURE_NAMES)
    no_rd_model, no_rd_metrics = fit_model(train, validation, NO_RD_FEATURES)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_model(str(MODEL_DIR / "model.cbm"))
    no_rd_model.save_model(str(MODEL_DIR / "model-no-rd.cbm"))
    manifest = make_manifest(dataset, metrics, no_rd_metrics)
    (MODEL_DIR / "model-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for name, payload in schemas().items():
        (MODEL_DIR / name).write_text(json.dumps(payload, indent=2), encoding="utf8")
    return model, no_rd_model, manifest


if __name__ == "__main__":
    train_model()
