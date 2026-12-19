"""Run in the isolated Compose stack with an empty result queue."""

import json
import time
import uuid
from urllib.request import Request, urlopen

from src.transport.rabbitmq import OUTPUT, channel
from tests.support import check_delivery, fixture


def post(route, data):
    request = Request(
        "http://nginx/" + route,
        data=json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=30) as response:
        assert response.status == (202 if route == "predict_batch" else 200)
        return json.load(response)


def run():
    data = fixture("TEST" + uuid.uuid4().hex)
    item = post("infer", data)["items"][0]
    check_delivery(item)
    assert post("infer", data)["items"][0] == dict(item, duplicate=True)
    data["items"][0]["symbol"] += "ASYNC"
    with channel() as ch:
        job = post("predict_batch", data)["job_id"]
        for _ in range(100):
            method, props, body = ch.basic_get(OUTPUT)
            if method:
                assert props.message_id == job
                result = json.loads(body)["items"][0]
                assert result["symbol"] == data["items"][0]["symbol"]
                assert result["probabilities"] == item["probabilities"]
                check_delivery(result)
                ch.basic_ack(method.delivery_tag)
                break
            time.sleep(0.1)
        else:
            raise AssertionError("Worker timeout")
        assert post("infer", data)["items"][0] == dict(result, duplicate=True)
        post("predict_batch", data)
        # A following sentinel verifies that the worker has passed the duplicate.
        data["items"][0]["symbol"] += "NEXT"
        next_job = post("predict_batch", data)["job_id"]
        for _ in range(100):
            method, props, body = ch.basic_get(OUTPUT)
            if method:
                assert props.message_id == next_job
                ch.basic_ack(method.delivery_tag)
                break
            time.sleep(0.1)
        else:
            raise AssertionError("Sentinel timeout")
    print("HTTP, RabbitMQ, worker, SQLite and mock receiver OK")


if __name__ == "__main__":
    run()
