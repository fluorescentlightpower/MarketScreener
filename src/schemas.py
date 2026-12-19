from src.config import (
    API_COLUMNS,
    CONFIG,
    FEATURE_NAMES,
    LABEL_NAMES,
    MODEL_VERSION,
    NO_RD_FEATURES,
)


def schemas():
    manifest = {
        "feature_schema_version": "direction-features-v2",
        "model_version": MODEL_VERSION,
    }
    prediction = dict.fromkeys(
        [
            "schema_version",
            "status",
            "reason",
            "symbol",
            "timeframe",
            "windowEndTimestamp",
            "generatedAt",
            "model_version",
            "state",
            "state_name",
            "probabilities",
            "confidence",
            "price",
            "processing_id",
            "duplicate",
        ]
    )
    feature_schema = {
        "schema_version": manifest["feature_schema_version"],
        "timeframe": "1m",
        "lookbackSteps": 64,
        "featureColumns": API_COLUMNS,
        "model_features": FEATURE_NAMES,
        "no_rd_features": NO_RD_FEATURES,
        "rows_order": "old_to_new",
    }
    label_definition = {
        "schema_version": "direction-h10-v1",
        "horizon": CONFIG["horizon"],
        "deadband_quantile": CONFIG["deadband_quantile"],
        "stable_fraction": CONFIG["stable_fraction"],
        "labels": {str(k): v for k, v in LABEL_NAMES.items()},
        "label_available_after_bars": CONFIG["horizon"],
    }
    result_schema = {
        "schema_version": "direction-result-v1",
        "model_version": manifest["model_version"],
        "statuses": ["OK", "NO_SIGNAL"],
        "required_fields": list(prediction.keys()),
    }
    return {
        "feature-schema.json": feature_schema,
        "label-definition.json": label_definition,
        "result-schema.json": result_schema,
    }
