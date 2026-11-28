"""POST JSON with a timeout and bounded retries, for the model adapters.

Embedding and chat endpoints fail in the same ways (rate limits, overloaded servers,
dropped connections), so both adapters share this one retry loop.
"""

import random
import time
from collections.abc import Callable
from typing import Any

import httpx

# Rate limited, or the server or a proxy failed. 4xx otherwise means our request was
# wrong, and sending it again will not help.
RETRYABLE_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})


class ModelServerError(RuntimeError):
    """A model server could not be reached or kept failing."""


def post_json(
    client: httpx.Client,
    path: str,
    body: dict[str, Any],
    *,
    max_retries: int = 2,
    base_delay: float = 0.5,
    sleep: Callable[[float], None] = time.sleep,
) -> Any:
    """POST `body` and return the decoded JSON reply, retrying transient failures.

    Waits grow exponentially with full jitter, so many clients retrying at once do
    not hit the server in lockstep.

    Args:
        client: An httpx client with base URL, headers and timeout already set.
        path: Path relative to the client's base URL.
        body: JSON body.
        max_retries: Extra attempts after the first.
        base_delay: Upper bound of the first wait, in seconds; doubles each retry.
        sleep: Replaced in tests so they do not really wait.

    Returns:
        The decoded JSON body.

    Raises:
        ModelServerError: A non-retryable status, a body that is not JSON, or every
            attempt failed.
    """
    last_error = "no attempt made"
    for attempt in range(max_retries + 1):
        if attempt:
            sleep(random.uniform(0, base_delay * 2 ** (attempt - 1)))
        try:
            response = client.post(path, json=body)
        except httpx.TransportError as exc:  # includes timeouts
            last_error = f"{type(exc).__name__}"
            continue
        if response.is_success:
            try:
                return response.json()
            except ValueError as exc:
                raise ModelServerError("model server returned a body that is not JSON") from exc
        last_error = f"HTTP {response.status_code}"
        if response.status_code not in RETRYABLE_STATUS:
            break
    raise ModelServerError(f"model server request failed: {last_error}")
