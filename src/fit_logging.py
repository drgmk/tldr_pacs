"""Per-target structured logging for the Herschel PSF pipeline.

Warnings printed to the terminal during a long multiprocess run are easy to
lose.  This module provides:

* a shared ``herschel_psf`` logger that pipeline modules emit warnings to,
  instead of silently swallowing errors; and
* a :class:`FitLog` that captures those log records plus explicit structured
  events for one ObsID and writes them to a JSON file next to the fit's
  diagnostic products (``<obsid>-fitlog.json``).

The JSON files can be globbed and inspected in bulk afterwards to find
problematic fits (catalogue fallbacks, boundary-stuck positions, missing
coverage, image-load failures, non-convergence, ...).
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

LOGGER_NAME = 'herschel_psf'
logger = logging.getLogger(LOGGER_NAME)
logger.setLevel(logging.INFO)

# Filename suffix for the per-target JSON log.
FITLOG_SUFFIX = '-fitlog.json'
# Subdirectory under the output root for logs of targets that failed before a
# normal output directory could be determined.
ERROR_LOG_DIRNAME = '_fitlog_errors'

_console_configured = False


def configure_console_logging(level: int = logging.WARNING) -> None:
    """Echo pipeline warnings to stderr once, in addition to per-target capture.

    Safe to call repeatedly; only the first call installs a handler.
    """
    global _console_configured
    if _console_configured:
        return
    handler = logging.StreamHandler()
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter('%(name)s: %(levelname)s: %(message)s'))
    logger.addHandler(handler)
    logger.propagate = False
    _console_configured = True


class _CaptureHandler(logging.Handler):
    """Logging handler that buffers emitted records as plain dicts."""

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.records: list[dict[str, Any]] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = record.getMessage()
        except Exception:  # never let logging break the fit
            message = str(record.msg)
        self.records.append({
            'level': record.levelname,
            'logger': record.name,
            'message': message,
        })


class FitLog:
    """Collect structured events and captured log records for one ObsID.

    Typical use is via the lifecycle helpers in ``run_psf_pipeline``; the log
    captures anything emitted on the ``herschel_psf`` logger while it is
    attached, plus explicit :meth:`event`/:meth:`warn` calls.
    """

    def __init__(self, obsid: int | str) -> None:
        self.obsid = int(obsid)
        self.events: list[dict[str, Any]] = []
        self.summary: dict[str, Any] = {}
        self.output_path: Path | None = None
        self._handler = _CaptureHandler()
        self._attached = False

    # -- lifecycle ---------------------------------------------------------
    def attach(self) -> 'FitLog':
        if not self._attached:
            logger.addHandler(self._handler)
            self._attached = True
        return self

    def detach(self) -> None:
        if self._attached:
            logger.removeHandler(self._handler)
            self._attached = False

    # -- recording ---------------------------------------------------------
    def event(self, kind: str, **fields: Any) -> None:
        """Record a structured event (no console output)."""
        self.events.append({'event': kind, **fields})

    def warn(self, kind: str, message: str, **fields: Any) -> None:
        """Record a warning event and emit it on the shared logger."""
        self.events.append({'event': kind, 'level': 'WARNING',
                            'message': message, **fields})
        logger.warning('[%s] %s', self.obsid, message)

    def set_summary(self, **fields: Any) -> None:
        self.summary.update(fields)

    # -- output ------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        # Count from captured log records only: warn() always emits there, so
        # this is the single source of truth and avoids double counting.
        levels = Counter(r['level'] for r in self._handler.records)
        n_warn = sum(v for k, v in levels.items()
                     if k in ('WARNING', 'ERROR', 'CRITICAL'))
        return {
            'obsid': self.obsid,
            **self.summary,
            'n_warnings': n_warn,
            'events': self.events,
            'log_records': self._handler.records,
        }

    def write(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        path.write_text(json.dumps(payload, indent=2, default=str))
        self.output_path = path
        return path
