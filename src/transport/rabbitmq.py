import json
import logging
import os
import time
import uuid
from contextlib import contextmanager

import pika

from src.config import RETRIES
from src.events import log

INPUT = os.getenv("INPUT_QUEUE", "direction.1m.requests")
OUTPUT = os.getenv("RESULT_QUEUE", "direction.1m.results")
TRANSIENT = (pika.exceptions.AMQPError, OSError)


@contextmanager
def channel():
    params = pika.ConnectionParameters(
        host=os.getenv("RABBITMQ_HOST", "localhost"),
        credentials=pika.PlainCredentials(
            os.getenv("RABBITMQ_USER", "screen"),
            os.getenv("RABBITMQ_PASSWORD", "local-demo"),
        ),
        socket_timeout=3,
        stack_timeout=6,
        blocked_connection_timeout=10,
        heartbeat=120,
    )
    connection = pika.BlockingConnection(params)
    try:
        ch = connection.channel()
        for queue in (INPUT, OUTPUT):
            ch.queue_declare(
                queue=queue, durable=True, arguments={"x-queue-type": "quorum"}
            )
        ch.confirm_delivery()
        yield ch
    finally:
        if connection.is_open:
            connection.close()


def publish(ch, queue, payload, job):
    ch.basic_publish(
        exchange="",
        routing_key=queue,
        mandatory=True,
        body=json.dumps(payload, allow_nan=False).encode(),
        properties=pika.BasicProperties(
            delivery_mode=2, content_type="application/json", message_id=job
        ),
    )


def enqueue(envelope):
    job = uuid.uuid4().hex
    for attempt in range(RETRIES + 1):
        try:
            with channel() as ch:
                publish(ch, INPUT, envelope, job)
            return job
        except TRANSIENT as exc:
            log(
                "rabbit_publish_error",
                logging.ERROR,
                attempt=attempt,
                error=type(exc).__name__,
            )
            if attempt == RETRIES:
                raise
            time.sleep(min(2**attempt, 8))
