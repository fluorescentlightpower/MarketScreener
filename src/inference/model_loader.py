import json

from catboost import CatBoostClassifier

from src.audit import file_hash
from src.config import (
    API_COLUMNS,
    FEATURE_NAMES,
    LABEL_NAMES,
    LABELS,
    MANIFEST_PATH,
    MODEL_PATH,
    MODEL_VERSION,
)
from src.schemas import schemas


def load_cbm(path, digest, features):
    if file_hash(path) != digest:
        raise ValueError("model_checksum_mismatch")
    model = CatBoostClassifier()
    model.load_model(str(path))
    if model.feature_names_ != features or sorted(model.classes_.tolist()) != LABELS:
        raise ValueError("incompatible_model")
    return model


def load_model(path=MODEL_PATH, manifest_path=MANIFEST_PATH):
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    expected = dict(
        schema_version="model-manifest-v1",
        model_version=MODEL_VERSION,
        model_type="CatBoostClassifier",
        timeframe="1m",
        feature_schema_version="direction-features-v2",
        feature_names=FEATURE_NAMES,
        raw_columns=API_COLUMNS,
        lookback=64,
        horizon=10,
        label_names={str(k): v for k, v in LABEL_NAMES.items()},
    )
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError("invalid_" + key)
    for name, schema in schemas().items():
        if (
            json.loads((manifest_path.parent / name).read_text(encoding="utf8"))
            != schema
        ):
            raise ValueError("invalid_" + name)
    return load_cbm(path, manifest.get("model_sha256"), FEATURE_NAMES), manifest
