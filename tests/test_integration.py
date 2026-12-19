import json
import shutil

import pytest

from app.app import create_app
from src.config import MANIFEST_PATH, MODEL_DIR, MODEL_PATH
from src.inference.model_loader import load_model
from src.inference.predict import Service
from src.service.idempotency import Store
from tests.support import check_delivery, fixture

pytestmark = pytest.mark.skipif(
    not MODEL_PATH.exists(), reason="Real CatBoost required"
)


def test_sync(tmp_path):
    service = Service(Store(tmp_path / "db"), replay=True)
    client = create_app(service).test_client()
    assert client.get("/ready").status_code == 200
    result = client.post("/infer", json=fixture()).json["items"][0]
    assert sum(result["probabilities"].values()) == pytest.approx(1)
    assert result["price"] == 164
    check_delivery(result)


def test_original(tmp_path):
    path = MODEL_DIR / "examples.json"
    if not path.exists():
        pytest.skip("Private example absent")
    example = json.loads(path.read_text(encoding="utf8"))
    client = create_app(Service(Store(tmp_path / "db"), replay=True)).test_client()
    result = client.post("/infer", json=example["request"]).json["items"][0]
    expected = example["success"]
    assert result["probabilities"] == pytest.approx(expected["probabilities"])
    for k in ("processing_id", "state", "price", "state_name"):
        assert result[k] == expected[k]
    check_delivery(result)


def test_checks(tmp_path):
    for name in (
        "model-manifest",
        "feature-schema",
        "label-definition",
        "result-schema",
    ):
        shutil.copy(MANIFEST_PATH.parent / (name + ".json"), tmp_path)
    path = tmp_path / MANIFEST_PATH.name
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing", path)
    with pytest.raises(ValueError, match="checksum"):
        load_model(path, path)
    schema = tmp_path / "feature-schema.json"
    schema.write_text("{}")
    with pytest.raises(ValueError, match="feature-schema"):
        load_model(MODEL_PATH, path)
