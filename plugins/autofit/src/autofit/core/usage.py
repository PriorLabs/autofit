"""The TabPFN API's token budget: what an experiment takes, and what is left.

Predictions take tokens from a daily and a monthly budget of the account; fits
and uploads take none, so the final model always builds. The API quotes an
operation's cost without running it (`estimate_cost`) and says what the account
has used (`get_api_usage`); neither takes tokens.

Both answer None when the API cannot tell (no token, no answer in time, an
older server): Autofit then runs as if there were no limit, and the API's own
refusal (`UsageLimitReached`) still ends the run with the best model so far.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Callable, TypeVar

from autofit.core.models import MODEL_PATH, N_ESTIMATORS, _authorize_newest
from autofit.core.server_cv import _within

# The longest a question to the API may hold up the start or the next experiment.
_TIMEOUT_S = 10.0

T = TypeVar("T")


@dataclass(frozen=True)
class TokensLeft:
    """The tighter of the account's daily and monthly budgets.

    `left`, `period` and `limit` are None when the account has a limit on
    neither. `limit` is the whole budget of that period: what is left once it
    resets.
    """

    left: int | None
    period: str | None  # "daily" or "monthly"
    resets: str | None  # "2026-11-28 00:00:00 UTC"
    limit: int | None = None


def _ask(call: Callable[[], Any]) -> Any:
    """`call()` with the newest token, or None on any error or after `_TIMEOUT_S`."""
    try:
        _authorize_newest()
        return _within(_TIMEOUT_S, call)
    except Exception:  # no verdict: the run goes on as without a limit
        return None


def tokens_left() -> TokensLeft | None:
    """What the account has left of its budgets; None when the API cannot tell."""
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
            tightest = TokensLeft(left, period, str(reset) if reset else None, limit)
    if tightest is None and not unread:  # both budgets read, neither limited
        return TokensLeft(None, None, None)
    return tightest


def kfold_held_out(rows: int, n_splits: int) -> list[int]:
    """The rows each of `n_splits` shuffled folds predicts, about equal."""
    return [max(1, round(rows / max(n_splits, 2)))] * n_splits


def fold_tokens(rows: int, columns: int, held_out: Sequence[int]) -> list[int] | None:
    """The tokens each fold's prediction takes, as the API quotes it.

    A fold predicts its `held_out` rows from the other `rows`, with the table's
    `columns`. Each distinct fold size is quoted once, all at the same time.
    Experiments that add columns take a little more on large tables; small ones
    are charged the API's minimum per fold. None when a quote does not come.
    """
    from concurrent.futures import ThreadPoolExecutor

    sizes = sorted(set(held_out))
    if not sizes:
        return None
    with ThreadPoolExecutor(len(sizes), thread_name_prefix="tabpfn-quote") as pool:
        quotes = dict(
            zip(sizes, pool.map(lambda n: _fold_quote(rows, columns, n), sizes))
        )
    if any(q is None for q in quotes.values()):
        return None
    return [quotes[n] for n in held_out]


def _fold_quote(rows: int, columns: int, held_out: int) -> int | None:
    """One fold's tokens: `held_out` of the `rows` predicted from the rest."""
    from tabpfn_client.api_models import EstimateCostRequest
    from tabpfn_client.client import ServiceClient
    from tabpfn_client.config import get_access_token

    held_out = min(max(1, held_out), max(1, rows - 1))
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
    return cost


def experiment_tokens(rows: int, columns: int, held_out: Sequence[int]) -> int | None:
    """The tokens one experiment's cross-validation takes: its folds' together."""
    costs = fold_tokens(rows, columns, held_out)
    return None if costs is None else sum(costs)


def with_tokens_left(ask: Callable[[], T]) -> tuple[T, TokensLeft | None]:
    """`ask()` and `tokens_left()`, at the same time: each may take its timeout."""
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(1, thread_name_prefix="tabpfn-usage") as pool:
        left = pool.submit(tokens_left)
        return ask(), left.result()


def budget_fit(
    per_experiment: int | None, left: TokensLeft | None, budget: int
) -> dict | None:
    """What `budget` experiments of `per_experiment` tokens take of what is left.

    `experiments_that_fit` is None when the account has no limit (`tokens_left`
    None). None when the API could not quote an experiment or say what is left.
    """
    if per_experiment is None or left is None:
        return None
    return {
        "budget": budget,
        "tokens_per_experiment": per_experiment,
        "tokens_for_budget": per_experiment * budget,
        "tokens_left": left.left,
        "limit": left.limit,
        "period": left.period,
        "resets": left.resets,
        "experiments_that_fit": None
        if left.left is None
        else left.left // per_experiment,
    }


def fold_quote(
    rows: int, columns: int, held_out: Sequence[int], repeats: int, budget: int
) -> dict | None:
    """`budget` experiments on all folds and on one, against what the account has left.

    For the scoring question, before a session starts. `held_out` is the rows
    each fold predicts, in the order they run (the first is the one fold), and
    all folds run `repeats` times. None when the API cannot tell.
    """
    costs, left = with_tokens_left(lambda: fold_tokens(rows, columns, held_out))
    if costs is None:
        return None
    all_folds = budget_fit(sum(costs) * repeats, left, budget)
    one_fold = budget_fit(costs[0], left, budget)
    if all_folds is None or one_fold is None:
        return None
    return {
        "all_folds": all_folds,
        "one_fold": one_fold,
        "one_fold_advised": one_fold_advised(all_folds, one_fold, len(costs) * repeats),
    }


def one_fold_advised(all_folds: dict, one_fold: dict, n_folds: int) -> bool:
    """Whether the budget on all folds does not fit the tokens, where one fold helps.

    Measured against what is left; when not one experiment fits even on one
    fold, against the whole limit, which is what is left once it resets. Never
    without a limit, nor with a single fold already.
    """
    if n_folds <= 1 or all_folds["tokens_left"] is None:
        return False
    tokens = all_folds["tokens_left"]
    if one_fold["experiments_that_fit"] == 0 and all_folds["limit"] is not None:
        tokens = all_folds["limit"]
    return all_folds["tokens_for_budget"] > tokens
