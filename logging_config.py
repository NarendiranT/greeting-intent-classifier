"""Configure only the classifier's application logger."""

import logging
import os
import sys

LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


def configure_logging() -> None:
    """Send application events to stderr, including after Streamlit reruns."""
    app = logging.getLogger("greeting_classifier")
    level = os.getenv("LOG_LEVEL", "INFO").strip().upper()
    invalid = level not in LEVELS
    app.setLevel("INFO" if invalid else level)
    app.propagate = False
    handler = next((h for h in app.handlers if h.name == "classifier_stderr"), None)
    if handler is None or handler.stream is not sys.stderr:
        if handler is not None:
            app.removeHandler(handler)
            handler.close()
        handler = logging.StreamHandler()
        handler.name = "classifier_stderr"
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
        )
        app.addHandler(handler)
    if invalid:
        app.warning("Invalid LOG_LEVEL. Using INFO.")
