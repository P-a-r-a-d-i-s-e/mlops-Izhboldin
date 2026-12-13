"""Единая настройка логирования.

В проде логи читает не человек, а сборщик логов, поэтому формат один
на все точки входа и включает время, уровень, request_id и модуль.
"""

from __future__ import annotations

import logging
import os
import sys
from contextvars import ContextVar, Token

_request_id_var: ContextVar[str] = ContextVar("request_id", default="-")


class RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = _request_id_var.get()
        return True


def set_request_id(value: str) -> Token[str]:
    return _request_id_var.set(value)


def reset_request_id(token: Token[str]) -> None:
    _request_id_var.reset(token)


def setup_logging(level: str | None = None) -> logging.Logger:
    level = level or os.getenv("LOG_LEVEL", "INFO")
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-8s %(name)s [req=%(request_id)s] | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    req_filter = RequestIdFilter()
    root = logging.getLogger()
    for handler in root.handlers:
        handler.addFilter(req_filter)
    return logging.getLogger("mlops")
