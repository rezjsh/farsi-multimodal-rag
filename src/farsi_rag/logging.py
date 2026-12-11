"""Logging setup with secret redaction."""

from __future__ import annotations

import logging
import re
import sys

_SECRET_RE = re.compile(r"(gsk_[A-Za-z0-9]{8,}|Bearer\s+[A-Za-z0-9._\-]{12,})")
_configured = False


class RedactingFilter(logging.Filter):
    """Masks API keys that might leak into log messages."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:  # noqa: BLE001
            return True
        if _SECRET_RE.search(msg):
            record.msg = _SECRET_RE.sub("[REDACTED]", msg)
            record.args = ()
        return True


def setup_logging(level: str = "INFO") -> None:
    """Configure root logging once."""
    global _configured
    if _configured:
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
    )
    handler.addFilter(RedactingFilter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level.upper())
    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Return a module logger (configures logging lazily)."""
    from farsi_rag.settings import get_settings

    setup_logging(get_settings().log_level)
    return logging.getLogger(name)
