import json
import logging
import sqlite3

from flask import Flask, request

from src.events import log
from src.inference.predict import Service
from src.inference.validation import validate_envelope
from src.transport.rabbitmq import TRANSIENT, enqueue


def create_app(service=None):
    app = Flask(__name__)
    service = service or Service()
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def ready():
        if service.error:
            return {"status": "unavailable", "error": service.error}, 503
        return {"status": "ready", "error": None}

    @app.post("/infer")
    @app.post("/predict")
    @app.post("/predict_batch")
    def infer():
        data = request.get_json(silent=True)
        error = validate_envelope(data)
        if not error:
            try:
                json.dumps(data, allow_nan=False)
            except ValueError:
                error = "invalid_json_number"
        if error:
            log("invalid_request", logging.WARNING, reason=error)
            return {"error": error}, 400
        if service.error:
            return {"error": "model_unavailable", "detail": service.error}, 503
        try:
            if request.path == "/predict_batch":
                return {"status": "accepted", "job_id": enqueue(data)}, 202
            response = service.process_windows(data)
            if all(item["reason"] == "inference_error" for item in response["items"]):
                return response, 500
            return response
        except (*TRANSIENT, sqlite3.OperationalError) as exc:
            log("unavailable", logging.ERROR, error=type(exc).__name__)
            return {"error": "infrastructure_unavailable"}, 503
        except Exception as exc:
            log("internal_error", logging.ERROR, error=type(exc).__name__)
            return {"error": "internal_error"}, 500

    return app


app = create_app()
if __name__ == "__main__":
    app.run()
