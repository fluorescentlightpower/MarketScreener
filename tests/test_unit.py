import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from app.app import create_app
from src.config import API_COLUMNS, FEATURE_NAMES
from src.dataset import boundary_ms, split_calendar, split_masks
from src.features.builder import (
    build_feature_frame,
    last_online_features,
    last_ordered_features,
)
from src.inference.model_loader import load_model
from src.inference.predict import Service
from src.inference.validation import validate_window
from src.labels import (
    apply_labels,
    build_label_frame,
    fit_deadband,
    mark_available_labels,
)
from src.service.idempotency import Store
from tests.support import check_delivery, fixture


@pytest.fixture
def service(tmp_path):
    model = Mock(classes_=[1, -1, 0])
    model.predict_proba.return_value = [[0.31, 0.30, 0.39]]
    return Service(Store(tmp_path / "db"), lambda: (model, {}))


def frame():
    item = fixture()["items"][0]
    return pd.DataFrame(item["features"], columns=API_COLUMNS).assign(
        symbol="S", timestamp=item["timestamps"]
    )


def test_features():
    raw = frame()
    expected = last_online_features(raw)
    assert list(expected.index) == FEATURE_NAMES
    np.testing.assert_allclose(expected.astype(float), last_ordered_features(raw))
    raw.loc[64] = raw.iloc[-1]
    raw.loc[64, "timestamp"] += 60000
    raw.loc[64, "close"] = 1e6
    np.testing.assert_allclose(
        expected.astype(float),
        build_feature_frame(raw).loc[63, FEATURE_NAMES].astype(float),
    )
    for fn in (last_ordered_features, last_online_features):
        with pytest.raises(ValueError):
            fn(raw.iloc[:63])
    raw.loc[64, "symbol"] = "X"
    with pytest.raises(ValueError):
        build_feature_frame(raw)


def test_labels():
    raw = frame()
    data = mark_available_labels(build_label_frame(raw))
    assert data.label_is_valid.sum() == 54
    assert data.label_available_timestamp[0] == raw.timestamp[10]
    assert apply_labels(data, fit_deadband(data)).label[0] == 1
    raw.loc[4, "timestamp"] += 1
    assert not mark_available_labels(build_label_frame(raw)).label_is_valid[0]
    calendar = split_calendar([f"2026-10-{i:02}" for i in range(1, 11)])
    for key, split in [
        ("train_boundary", "train"),
        ("validation_boundary", "validation"),
    ]:
        t = boundary_ms(calendar[key])
        assert split_masks(pd.Series([t - 660000, t - 600000, t]), calendar)[
            split
        ].tolist() == [True, False, False]


@pytest.mark.parametrize(
    "key,value,reason",
    [
        ("state", "WARMUP", "window_not_ready"),
        ("symbol", " ", "invalid_symbol"),
        ("symbol", None, "invalid_symbol"),
        ("reason", None, "invalid_item"),
        ("features", [], "invalid_window_length"),
        ("features", [[1]] * 64, "invalid_feature_shape"),
        ("timestamps", None, "timestamps_required"),
        ("windowStartTimestamp", 0, "window_boundaries_mismatch"),
        ("pointCount", 63, "invalid_window_length"),
    ],
)
def test_bad_item(service, key, value, reason):
    data = fixture()
    data["items"][0][key] = value
    result = service.process_windows(data)["items"][0]
    assert result["reason"] == reason and result["status"] == "NO_SIGNAL"
    assert all(
        result[k] is None for k in ("price", "state", "confidence", "probabilities")
    )
    service.model.predict_proba.assert_not_called()


@pytest.mark.parametrize("x", [float("inf"), float("nan"), True, "2", None, 10**500])
def test_numbers(x):
    data = fixture()
    item = data["items"][0]
    item["features"][0][0] = x
    assert validate_window(data, item, data["generatedAt"])


@pytest.mark.parametrize(
    "delta,reason",
    [
        (-1, "future_window"),
        (30000, "window_not_closed"),
        (60000, None),
        (181000, "stale_window"),
    ],
)
def test_time(delta, reason):
    data = fixture()
    item = data["items"][0]
    assert validate_window(data, item, item["windowEndTimestamp"] + delta) == reason
    for change in (1, 60000):
        bad = deepcopy(item)
        bad["timestamps"][2] += change
        assert validate_window(data, bad, data["generatedAt"]) == "timestamp_gap"


def test_api(service, monkeypatch):
    client = create_app(service).test_client()
    assert client.get("/health").status_code == client.get("/ready").status_code == 200
    assert (
        client.post("/infer", data="{", content_type="application/json").status_code
        == 400
    )
    for bad in [
        dict(timeframe="5m"),
        dict(featureColumns=API_COLUMNS[::-1]),
        dict(lookbackSteps=63),
        dict(generatedAt=None),
        dict(items=[]),
    ]:
        assert client.post("/infer", json=dict(fixture(), **bad)).status_code == 400
    data = fixture()
    data["items"] += [None, fixture("X")["items"][0]]
    first, bad, other = client.post("/infer", json=data).json["items"]
    assert first["state_name"] == "NEUTRAL" and first["confidence"] == 0.39
    assert first["probabilities"] == {
        "SELL_HOLD": 0.30,
        "BUY_HOLD": 0.31,
        "NEUTRAL": 0.39,
    }
    assert bad["status"] == "NO_SIGNAL" and other["status"] == "OK"
    assert first["processing_id"] != other["processing_id"]
    check_delivery(first)
    monkeypatch.setattr("app.app.enqueue", Mock(side_effect=OSError))
    assert client.post("/predict_batch", json=data).status_code == 503
    data["items"][0]["features"][0][0] += 1
    assert (
        client.post("/infer", json=data).json["items"][0]["reason"] == "window_conflict"
    )


def test_concurrent_restart(service):
    data = fixture()

    def request(_):
        return service.process_windows(data)["items"][0]

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(request, range(12)))
    assert sum(r["duplicate"] for r in results) == 11
    service.model.predict_proba.assert_called_once()
    restarted = Service(Store(service.store.path), lambda: (service.model, {}))
    result = restarted.process_windows(data)["items"][0]
    assert result["duplicate"] and {r["processing_id"] for r in results} == {
        result["processing_id"]
    }
    assert (
        restarted.process_windows(data, data["generatedAt"] + 181000)["items"][0][
            "reason"
        ]
        == "stale_window"
    )


def test_retry(service):
    data = fixture()
    response = service.process_windows(data, job="job")
    with pytest.raises(OSError):
        service.store.publish("job", response, Mock(side_effect=OSError))
    sent = []
    for job in ("job", "job", "other"):
        service.store.publish(job, service.process_windows(data, job=job), sent.append)
    assert sent == [response]


def test_unavailable(tmp_path):
    path = tmp_path / "model-manifest.json"
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing", path)
    path.write_text(json.dumps({}))
    client = create_app(
        Service(
            Store(tmp_path / "state"), lambda: load_model(tmp_path / "missing", path)
        )
    ).test_client()
    assert client.get("/ready").status_code == 503
    assert client.post("/infer", json=fixture()).status_code == 503


def test_worker_confirm_and_retry(service, monkeypatch):
    from worker import worker

    ch = Mock()
    method = Mock(delivery_tag=7)
    props = Mock(message_id="task", headers={})
    body = json.dumps(fixture())
    monkeypatch.setattr(worker, "RETRIES", 1)
    monkeypatch.setattr(worker.time, "sleep", lambda delay: None)
    monkeypatch.setattr(worker, "publish", Mock(side_effect=OSError))
    worker.handle(service, ch, method, props, body)
    ch.basic_reject.assert_called_once_with(7, requeue=True)
    ch.basic_ack.assert_not_called()
    props.headers = {"x-delivery-count": 1}
    worker.handle(service, ch, method, props, body)
    ch.basic_reject.assert_called_with(7, requeue=False)
    worker.handle(service, ch, method, props, "{}")
    ch.basic_nack.assert_called_once_with(7, requeue=False)
    monkeypatch.setattr(
        worker, "publish", lambda *args: ch.basic_ack.assert_not_called()
    )
    worker.handle(service, ch, method, props, body)
    ch.basic_ack.assert_called_once_with(7)


def test_invalid_derived(service):
    data = fixture()
    data["items"][0]["features"][-1][1] = 1e-310
    data["items"][0]["features"][-1][3] = 1e-310
    assert (
        service.process_windows(data)["items"][0]["reason"]
        == "invalid_derived_features"
    )
    service.model.predict_proba.assert_not_called()


def test_no_replay_from_http(service):
    data = fixture()
    item = data["items"][0]
    for key in ["windowStartTimestamp", "windowEndTimestamp"]:
        item[key] -= 600000
    item["timestamps"] = [x - 600000 for x in item["timestamps"]]
    data["allow_stale"] = True
    assert (
        create_app(service)
        .test_client()
        .post("/infer", json=data)
        .json["items"][0]["reason"]
        == "stale_window"
    )
