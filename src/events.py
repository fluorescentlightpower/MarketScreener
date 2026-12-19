import json
import logging
import os
import sys

logger = logging.getLogger("direction")
logger.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
logger.addHandler(logging.StreamHandler(sys.stdout))
logger.propagate = False


def log(event, level=logging.INFO, **fields):
    logger.log(level, json.dumps(dict(event=event, **fields)))
