"""One retry rule for provider errors, shared by the eval and data scripts.

A provider error (a timeout, an HTTP failure, a dead process, an empty
reply) is never scored as a model mistake: it is retried with backoff here,
and only after ATTEMPTS does it become a ``ProviderFailed`` that the caller
records as unscored. E3, E3-full, E6, E7 and the planner data generation all
use this, so they wait the same way and count the same failures.
"""
from __future__ import annotations

import time

# Six attempts, waiting 30, 60, 120, 240 and 300 s between them: about 12
# minutes covers a provider outage or a slow free queue, and the wait stops
# growing at 5 minutes so a long outage costs no more than that per attempt.
ATTEMPTS = 6
BACKOFF = (30, 60, 120, 240, 300)


class ProviderFailed(RuntimeError):
    """No reply after ATTEMPTS tries: a provider error, never a model
    mistake. The caller records it as unscored, not as a wrong answer."""


def retry(call, *args, accept=None, on_error=None, attempts=ATTEMPTS,
          backoff=BACKOFF, sleep=time.sleep, **kwargs):
    """Call ``call`` until it answers, backing off between tries.

    ``accept`` judges a reply (default: any reply is an answer); an empty
    reply can be refused with ``accept=lambda text: bool(text.strip())``.
    ``on_error`` receives each failure's text as it is retried. The waits are
    ``backoff``, the last one repeated when there are more attempts than
    waits. A ``ProviderFailed`` from a nested retry is re-raised at once, so
    wrapping a call that already retries does not multiply the waits.
    """
    last = ""
    for attempt in range(attempts):
        try:
            value = call(*args, **kwargs)
        except ProviderFailed:
            raise
        except Exception as exc:  # noqa: BLE001 - a provider error
            last = f"{type(exc).__name__}: {exc}"[:200]
        else:
            if accept is None or accept(value):
                return value
            last = "empty reply"
        if on_error is not None:
            on_error(last)
        if attempt + 1 < attempts:
            sleep(backoff[min(attempt, len(backoff) - 1)])
    raise ProviderFailed(f"no reply after {attempts} attempts: {last}")
