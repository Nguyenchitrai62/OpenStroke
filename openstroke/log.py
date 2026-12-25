"""Log of the choices OpenStroke makes by itself (device, precision, batch, fallbacks): the logger ``openstroke``.

Seen without any logging setup (then on stderr), and through the application's own handlers when it has some.
``logging.getLogger("openstroke").setLevel("WARNING")`` keeps only the fallbacks."""
from __future__ import annotations

import logging
import sys
import time

LOG = logging.getLogger("openstroke")
if LOG.level == logging.NOTSET:
    LOG.setLevel(logging.INFO)        # a server that never sets a level still shows what was chosen


def emit(level: int, msg: str) -> None:
    if LOG.hasHandlers():
        LOG.log(level, msg)
    elif LOG.isEnabledFor(level):
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {logging.getLevelName(level)} openstroke: {msg}", file=sys.stderr, flush=True)


def info(msg: str) -> None:
    emit(logging.INFO, msg)


def warn(msg: str) -> None:
    """Every time, unlike ``warnings.warn``, which shows a repeated message once per process."""
    emit(logging.WARNING, msg)
