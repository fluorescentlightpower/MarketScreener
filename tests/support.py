import time

from flask import Flask, request

from src.config import API_COLUMNS


def fixture(symbol="SYNTH"):
    end = (int(time.time()) // 60 - 1) * 60000
    times = list(range(end - 63 * 60000, end + 1, 60000))
    return dict(
        timeframe="1m",
        lookbackSteps=64,
        featureColumns=API_COLUMNS.copy(),
        generatedAt=end + 60000,
        items=[
            dict(
                symbol=symbol,
                state="READY",
                reason="synthetic",
                pointCount=64,
                windowStartTimestamp=times[0],
                windowEndTimestamp=end,
                timestamps=times,
                features=[
                    [i, 100 + i, 102 + i, 99 + i, 101 + i, 10 + i] for i in range(64)
                ],
            )
        ],
    )


def mock_receiver():
    app = Flask(__name__)
    events = {}

    @app.post("/receive")
    def receive():
        data = request.json
        key = request.headers["Idempotency-Key"]
        if (
            data.get("schema_version") != "direction-result-v1"
            or data.get("processing_id") != key
            or data.get("status") != "OK"
        ):
            return {"status": "invalid"}, 400
        if key in events:
            return {"status": "duplicate"}
        events[key] = data
        return {"status": "accepted"}

    @app.get("/events")
    def read():
        return {"items": list(events.values())}

    return app.test_client()


def check_delivery(item):
    client = mock_receiver()
    for expected in ["accepted", "duplicate"]:
        assert (
            client.post(
                "/receive",
                json=item,
                headers={"Idempotency-Key": item["processing_id"]},
            ).json["status"]
            == expected
        )
    assert client.get("/events").json["items"] == [item]


if __name__ == "__main__":
    import json

    print(json.dumps(fixture()))
