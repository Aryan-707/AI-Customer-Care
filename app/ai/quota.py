import logging
import time
from collections.abc import Callable
from typing import TypeVar

from google.genai.errors import APIError
from pydantic_ai.exceptions import (
    ModelHTTPError,
    ModelQuotaExceededError,
    ModelRateLimitError,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")

MAX_RATE_LIMIT_RETRIES = 2
INITIAL_BACKOFF_SECONDS = 2.0
MAX_BACKOFF_SECONDS = 15.0


class QuotaExhaustedError(RuntimeError):
    """Raised when the free Gemini API quota is exhausted or rate-limited after bounded retries."""

    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


def _is_daily_or_hard_quota(error: Exception) -> bool:
    if isinstance(error, ModelQuotaExceededError):
        return True
    msg = str(error).lower()
    return any(
        marker in msg
        for marker in ("perday", "per_day", "daily", "billing", "free tier is not available")
    )


def _is_rate_limit_or_quota(error: Exception) -> tuple[bool, float | None]:
    if isinstance(error, ModelQuotaExceededError):
        return True, getattr(error, "retry_after", None)
    if isinstance(error, ModelRateLimitError):
        return True, getattr(error, "retry_after", None)
    if isinstance(error, ModelHTTPError) and error.status_code == 429:
        return True, error.retry_after
    if isinstance(error, APIError) and (
        getattr(error, "code", None) == 429 or getattr(error, "status", None) == "RESOURCE_EXHAUSTED"
    ):
        return True, None
    status_code = getattr(error, "status_code", None) or getattr(error, "code", None)
    if status_code == 429:
        return True, getattr(error, "retry_after", None)
    msg = str(error).lower()
    if "429" in msg and ("resource_exhausted" in msg or "quota" in msg or "rate limit" in msg):
        return True, None
    return False, None


def run_with_quota_guard(
    fn: Callable[[], T],
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> T:
    """Execute a free-tier Gemini model call with bounded retry/backoff on transient 429s.

    Never falls back to paid models or paid providers. Daily/hard quota errors fail fast
    so emails remain preserved for retry later or human takeover.
    """
    for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
        try:
            return fn()
        except Exception as error:
            is_429, retry_after = _is_rate_limit_or_quota(error)
            if not is_429:
                raise

            if _is_daily_or_hard_quota(error):
                raise QuotaExhaustedError(
                    "Gemini free-tier API quota exhausted (429 / quota limit). "
                    "Processing paused without sending a reply; retry later or escalate to a human.",
                    retry_after=retry_after,
                ) from error

            if retry_after is not None and retry_after > MAX_BACKOFF_SECONDS:
                raise QuotaExhaustedError(
                    f"Gemini free-tier API rate-limited (HTTP 429; retry after {int(retry_after)}s). "
                    "Processing paused without sending a reply; retry later or escalate to a human.",
                    retry_after=retry_after,
                ) from error

            if attempt >= MAX_RATE_LIMIT_RETRIES:
                raise QuotaExhaustedError(
                    "Gemini free-tier API rate limit reached after limited retries (HTTP 429). "
                    "Processing paused without sending a reply; retry later or escalate to a human.",
                    retry_after=retry_after,
                ) from error

            delay = retry_after if retry_after is not None else INITIAL_BACKOFF_SECONDS * (2**attempt)
            delay = min(max(delay, 0.5), MAX_BACKOFF_SECONDS)
            logger.warning(
                "Gemini free-tier 429 rate limit; retrying in %.1fs (attempt %d/%d)",
                delay,
                attempt + 1,
                MAX_RATE_LIMIT_RETRIES,
            )
            sleep_fn(delay)

    raise AssertionError("Unreachable")
