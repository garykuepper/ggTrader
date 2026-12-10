"""Capture resource use and code provenance for an audit run."""

from __future__ import annotations

import resource
import sys
from datetime import UTC, datetime
from time import perf_counter
from types import TracebackType
from typing import Any

from ggTrader.utils.binding import binding
from ggTrader.utils.study import repo_root


class RunMeta:
    """Measure elapsed time and peak process memory around an audit step."""

    def __init__(self) -> None:
        self._result: dict[str, Any] = {}

    def __enter__(self) -> RunMeta:
        self._started_utc = datetime.now(UTC).isoformat()
        self._started_at = perf_counter()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        elapsed = perf_counter() - self._started_at
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        self._result = {
            "started_utc": self._started_utc,
            "elapsed_s": elapsed,
            "peak_rss_kib": peak_rss // 1024 if sys.platform == "darwin" else peak_rss,
            **binding(repo_root(__file__)),
        }

    def as_dict(self) -> dict[str, Any]:
        """Return a copy of the measurements and code binding captured on exit."""
        return self._result.copy()
