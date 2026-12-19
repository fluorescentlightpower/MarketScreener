import json
import logging
import sqlite3
import time

from src.config import RETRIES
from src.events import log
from src.inference.predict import Service
from src.inference.validation import validate_envelope
from src.transport.rabbitmq import INPUT, OUTPUT, TRANSIENT, channel, publish


def handle(service, ch, method, props, body):
    tag = method.delivery_tag
    job = props.message_id
    attempt = (props.headers or {}).get("x-delivery-count", 0)
    try:
        payload = json.loads(body)
        error = validate_envelope(payload)
        if error or not job or attempt > RETRIES:
            raise ValueError(error or "invalid_job_or_limit")
    except (ValueError, RecursionError):
        log("rejected_message", logging.WARNING, attempt=attempt)
        ch.basic_nack(tag, requeue=False)
        return
    try:
        response = service.process_windows(payload, job=job)
        service.store.publish(
            job, response, lambda data: publish(ch, OUTPUT, data, job)
        )
    except (*TRANSIENT, sqlite3.OperationalError) as exc:
        log("worker_retry", logging.ERROR, attempt=attempt, error=type(exc).__name__)
        if not ch.is_open:
            raise
        if attempt < RETRIES:
            time.sleep(min(2**attempt, 8))
        # Reject counts as a failed delivery for quorum queues.
        ch.basic_reject(tag, requeue=attempt < RETRIES)
        return
    except Exception as exc:
        log("worker_error", logging.ERROR, error=type(exc).__name__)
        ch.basic_nack(tag, requeue=False)
        return
    ch.basic_ack(tag)


def main():
    service = Service()
    delay = 1
    while True:
        try:
            with channel() as ch:
                log("worker_connected")
                delay = 1
                ch.basic_qos(prefetch_count=1)
                ch.basic_consume(INPUT, lambda *args: handle(service, *args))
                ch.start_consuming()
        except TRANSIENT as exc:
            log(
                "rabbit_reconnect",
                logging.WARNING,
                error=type(exc).__name__,
                delay=delay,
            )
            time.sleep(delay)
            delay = min(delay * 2, 30)


if __name__ == "__main__":
    main()
