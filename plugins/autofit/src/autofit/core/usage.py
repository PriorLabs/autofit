"""The TabPFN API's token budget: what an experiment takes, and what is left.

Predictions take tokens from a daily and a monthly budget of the account; fits
and uploads take none, so the final model always builds. The API quotes an
operation's cost without running it (`estimate_cost`) and says what the account
has used (`get_api_usage`); neither takes tokens.

Both answer None when the API cannot tell (no token, no answer in time, an
older server): Autofit then runs as if there were no limit, and the API's own
refusal (`UsageLimitReached`) still ends the run with the best model so far.

On the user's own TabPFN server (`autofit.settings`) there is no budget: neither
asks the API, `tokens_left` says there is no limit and `experiment_tokens` None.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from autofit import settings
from autofit.core.models import MODEL_PATH, N_ESTIMATORS, _authorize
from autofit.core.server_cv import _within

# The longest a question to the API may hold up the start or the next experiment.
_TIMEOUT_S = 10.0


@dataclass(frozen=True)
class TokensLeft:
    """The tighter of the account's daily and monthly budgets.

    `left` and `period` are None when the account has a limit on neither.
    """

    left: int | None
    period: str | None  # "daily" or "monthly"
    resets: str | None  # "2026-11-28 00:00:00 UTC"


def _ask(call: Callable[[], Any]) -> Any:
    """`call()` with the token, or None on any error or after `_TIMEOUT_S`."""
    try:
        _authorize()
        return _within(_TIMEOUT_S, call)
    except Exception:  # no verdict: the run goes on as without a limit
        return None


def _on_server() -> bool:
    """Whether a TabPFN server is in use; a setting that is not valid counts as one.

    The API is not asked then either: a fit says what is wrong with the setting.
    """
    try:
        return settings.tabpfn().server
    except ValueError:
        return True


def tokens_left() -> TokensLeft | None:
    """What the account has left of its budgets; None when the API cannot tell.

    On a TabPFN server, no limit.
    """
    if _on_server():
        return TokensLeft(None, None, None)
    from tabpfn_client.client import ServiceClient
    from tabpfn_client.config import get_access_token

    usage = _ask(lambda: ServiceClient.get_api_usage(get_access_token()))
    if not isinstance(usage, dict):
        return None
    tightest, unread = None, False
    for period in ("daily", "monthly"):
        # In tokens, the unit of `estimate_cost`; older servers only had the rest.
        limit = usage.get(f"{period}_token_limit", usage.get(f"{period}_limit"))
        used = usage.get(f"{period}_tokens_used", usage.get(f"{period}_usage"))
        try:
            limit, used = int(limit), int(used)
        except (TypeError, ValueError):
            unread = True
            continue
        if limit < 0:  # -1: no limit
            continue
        left = max(0, limit - used)
        if tightest is None or left < tightest.left:
            reset = usage.get(f"{period}_reset_time")
            tightest = TokensLeft(left, period, str(reset) if reset else None)
    if tightest is None and not unread:  # both budgets read, neither limited
        return TokensLeft(None, None, None)
    return tightest


def experiment_tokens(
    rows: int, columns: int, n_splits: int, n_folds: int
) -> int | None:
    """The tokens one experiment's cross-validation takes, as the API quotes it.

    Each of its `n_folds` folds predicts one in `n_splits` of the `rows` from the
    rest, with the table's `columns`. Experiments that add columns take a little
    more on large tables; small ones are charged the API's minimum per fold.
    None on a TabPFN server, which takes no tokens.
    """
    if _on_server():
        return None
    from tabpfn_client.api_models import EstimateCostRequest
    from tabpfn_client.client import ServiceClient
    from tabpfn_client.config import get_access_token

    held_out = max(1, round(rows / max(n_splits, 2)))
    request = EstimateCostRequest.model_validate(
        {
            "train_rows": max(1, rows - held_out),
            "test_rows": held_out,
            "raw_columns": max(1, columns),
            "model_version": MODEL_PATH.split("_")[0],
            "operation": "predict",
            "n_estimators": N_ESTIMATORS,
        }
    )
    quote = _ask(
        lambda: ServiceClient.estimate_cost(request, access_token=get_access_token())
    )
    cost = getattr(quote, "estimated_cost", None)
    if not isinstance(cost, int) or cost <= 0:
        return None
    return cost * max(1, n_folds)
