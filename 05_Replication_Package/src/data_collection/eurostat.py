"""HTTP access to the Eurostat dissemination API: URL building and fetching with retries."""

from __future__ import annotations

import logging
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from urllib.parse import urlencode


STATISTICS_PATH = "statistics/1.0/data"
SDMX_DATAFLOW_PATH = "sdmx/2.1/dataflow/ESTAT"
RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})

USER_AGENT = "research-data-client/0.1 (python urllib)"

log = logging.getLogger(__name__)


def statistics_url(api_base: str, dataset: str, params: Mapping[str, str | Sequence[str]]) -> str:
    """JSON-stat data URL with parameters in a deterministic (sorted) order."""
    pairs = sorted(
        (key, value)
        for key, values in params.items()
        for value in ([values] if isinstance(values, str) else values)
    )
    return f"{api_base.rstrip('/')}/{STATISTICS_PATH}/{dataset}?{urlencode(pairs)}"


def dataflow_url(api_base: str, dataset: str) -> str:
    return f"{api_base.rstrip('/')}/{SDMX_DATAFLOW_PATH}/{dataset}"


@dataclass(frozen=True)
class FetchResult:
    url: str
    ok: bool
    http_status: int | None
    body: bytes | None
    attempts: int
    error: str | None = None


def _retry_after(headers) -> float | None:
    value = headers.get("Retry-After") if headers is not None else None
    try:
        return max(0.0, float(value)) if value is not None else None
    except ValueError:
        return None


def fetch(
    url: str,
    timeout: float,
    max_attempts: int = 4,
    backoff_seconds: float = 2.0,
    opener: Callable = urllib.request.urlopen,
    sleep: Callable[[float], None] = time.sleep,
) -> FetchResult:
    """GET `url`, retrying timeouts, connection errors and HTTP 429/5xx with exponential backoff.

    Other HTTP errors are not retried. Failures are returned, never raised. The cause of every
    retried attempt is logged as a warning, so a request that succeeds late stays explainable.
    """
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(1, max_attempts + 1):
        delay = backoff_seconds * 2 ** (attempt - 1)
        try:
            with opener(request, timeout=timeout) as response:
                return FetchResult(url, True, getattr(response, "status", None), response.read(), attempt)
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read()
            except Exception:  # noqa: BLE001 - an unreadable error body is not itself an error
                body = None
            cause = f"HTTP {exc.code}: {exc.reason}"
            if exc.code not in RETRYABLE_STATUSES or attempt == max_attempts:
                return FetchResult(url, False, exc.code, body, attempt, cause)
            delay = _retry_after(exc.headers) or delay
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            cause = f"{type(exc).__name__}: {exc}"
            if attempt == max_attempts:
                return FetchResult(url, False, None, None, attempt, cause)
        log.warning("attempt %d/%d failed (%s); retrying in %.1f s: %s", attempt, max_attempts, cause, delay, url)
        sleep(delay)
    raise AssertionError("unreachable")  # the loop always returns on the last attempt
