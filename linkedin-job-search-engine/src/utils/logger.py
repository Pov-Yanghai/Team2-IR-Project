"""Logging setup shared by scripts and the web application."""
import logging
import sys

from src.utils.config import Config

_configured = False


def get_logger(name):
    global _configured
    if not _configured:
        logging.basicConfig(
            level=getattr(logging, str(Config.LOG_LEVEL).upper(), logging.INFO),
            format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            stream=sys.stdout,
        )
        _configured = True
    return logging.getLogger(name)
