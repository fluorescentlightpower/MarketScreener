import hashlib
import json
import sqlite3
from contextlib import closing, contextmanager

from src.config import STATE_PATH


class Store:
    def __init__(self, path=STATE_PATH):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.transaction() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS results (id TEXT PRIMARY KEY, digest TEXT, payload TEXT, pending TEXT)"
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS awaiting_confirm ON results(pending) WHERE pending IS NOT NULL"
            )

    @contextmanager
    def transaction(self):
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    def compute(self, key, item, predict, job):
        # Only valid predictions reserve the key. A failed window can be corrected.
        rows = [list(map(float, row)) for row in item["features"]]
        digest = hashlib.sha256(
            json.dumps([item["timestamps"], rows], allow_nan=False).encode()
        ).hexdigest()
        with self.transaction() as db:
            row = db.execute(
                "SELECT digest,payload FROM results WHERE id=?", (key,)
            ).fetchone()
            if row:
                if row[0] != digest:
                    return None
                return dict(json.loads(row[1]), duplicate=True)
            result = predict()
            if result["status"] == "OK":
                db.execute(
                    "INSERT INTO results VALUES (?,?,?,?)",
                    (key, digest, json.dumps(result), job),
                )
            return result

    def publish(self, job, response, send):
        # Serialize confirms for concurrent redeliveries. Roll back on publish failure.
        with self.transaction() as db:
            pending = {
                r[0]
                for r in db.execute("SELECT id FROM results WHERE pending=?", (job,))
            }
            items = []
            for item in response["items"]:
                if item["status"] != "OK":
                    items.append(item)
                elif item["processing_id"] in pending:
                    pending.remove(item["processing_id"])
                    items.append(dict(item, duplicate=False))
            if items:
                send(dict(response, items=items))
            db.execute("UPDATE results SET pending=NULL WHERE pending=?", (job,))
