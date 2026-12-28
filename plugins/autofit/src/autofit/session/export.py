"""Export a session's model as a recipe: one marimo notebook that fits and predicts.

The recipe holds the chosen experiments' code as the agent wrote it, their
weights and saved model settings, and the code that fits them on a training CSV
and predicts new rows. It is a script as well (`uv run recipe.py --train ...`),
and reads nothing from the session when it runs.

Writing one is deterministic: the same session gives the same file.
"""

from __future__ import annotations

import ast
import html
import json
import re
import shlex
import subprocess
import tempfile
import textwrap
from importlib import metadata
from pathlib import Path
from urllib.parse import unquote, urlparse

import cloudpickle
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.pipeline import Pipeline

from autofit import settings
from autofit.core import get_model
from autofit.core.data import load_data
from autofit.core.evaluate import (
    _ROWWISE_CHECK_ROWS,
    _extract_fold_column,
    transform_steps,
)
from autofit.core.metrics import display_name
from autofit.core.report_facts import build_facts
from autofit.core.report_html import scores_chart
from autofit.records import FINAL_MODEL_FILE, experiment_dir_name
from autofit.session import scoring, sessions
from autofit.session.progress import find_session_dir

# The model settings Autofit sets outside an experiment's script: the seed
# `get_model` draws, and the aggregation `evaluate` saves on a regressor.
_SAVED_SETTINGS = ("random_state", "output_type")
# The packages a recipe pins to the session's versions: the ones a prediction's
# numbers depend on.
_PINNED = ("numpy", "pandas", "scikit-learn", "tabpfn-client")
# The marimo release the notebook's layout was written for and checked with.
_MARIMO = "0.26.1"
_REPOSITORY = "https://github.com/PriorLabs/autofit"
# Where the Python package sits in that repository.
_SUBDIRECTORY = "plugins/autofit"
# `check_recipe`: the training rows it predicts, how far a number may be from the
# session's model's, and the command that runs a recipe as its header says.
_CHECK_ROWS = 200
_CHECK_TOLERANCE = 1e-6
_RUN_RECIPE = ("uv", "run")
# The memory address in the text of a function: another one in every process.
_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")
# `scores_chart` leaves a point's label to its page's stylesheet, which shows it on
# hover. A notebook has no such stylesheet, so the drawing carries the rules.
_HOVER = (
    "<style>.hv .tip{opacity:0;pointer-events:none}"
    ".hv:hover .tip,.hv:focus .tip{opacity:1}</style>"
)


class RecipeExists(ValueError):
    """A recipe was not written: its file is there with other content.

    It says the fact alone. How to replace the file depends on who asked (a flag
    in a shell, an argument of a tool), so each caller adds that.
    """


def export_recipe(
    session_dir: str | Path,
    experiment: str | None = None,
    output: str | Path | None = None,
    *,
    force: bool = False,
    absolute: bool = False,
) -> dict:
    """Write the recipe of the session's final model, or of one `experiment`.

    `output` is the file to write, or a folder for a file named after the
    recipe; without it, the current folder. Returns the recipe's path, its
    experiments, the commands that open it as a notebook (`open`) and that
    predict with it (`command`), and a `warning` when the recipe may install
    another Autofit than this one. The commands name their files from the
    current folder, or with `absolute` by their full paths, for a caller whose
    shell is elsewhere.

    Raises ValueError for a session a recipe cannot reproduce, for one saved
    with other versions than the ones here, for an experiment whose script no
    longer builds the pipeline the session scored, and RecipeExists, without
    `force`, for a file that is there with other content.
    """
    session_dir = Path(session_dir)
    meta = sessions.read_meta_strict(session_dir)
    work = session_dir / "work"
    exp = find_session_dir(work)
    if exp is None or not (exp / FINAL_MODEL_FILE).exists():
        raise ValueError("the session has no final model yet")
    final = json.loads((exp / FINAL_MODEL_FILE).read_text())
    data = meta["data"]
    # A recipe fits through the TabPFN API. A session on the user's own endpoint
    # is refused, so that a recipe never sends its rows to the API.
    for what, has in (
        ("with lookup tables", data.get("tables")),
        ("with a fixed test set", data.get("test_set")),
        ("with a post-processing step", final["postprocess"]),
        ("on your own TabPFN endpoint", settings.session_endpoint(meta) is not None),
    ):
        if has:
            raise ValueError(
                f"a recipe cannot reproduce a session {what} yet: predict with "
                "`autofit predict`, which uses the session's model"
            )
    # The recipe installs this Autofit next to the packages the session recorded,
    # and export loads the session's pipelines: both need the same versions.
    sessions.check_model_versions(session_dir)
    try:
        versions = json.loads((session_dir / sessions.MODEL_VERSIONS).read_text())
    except OSError:
        raise ValueError(
            "the session did not record the versions of its packages, so a recipe "
            "cannot name them: start a new session on the same data"
        ) from None

    final_weights = final["weights"] or {final["best"]: 1.0}
    if experiment is None:
        weights = final_weights
    else:
        weights = {experiment_dir_name(exp, experiment, succeeded=True): 1.0}
    # The session, then the experiment's number, or `blend`: short, and another
    # model of the session gets another name.
    slug = meta["session_id"] + (
        "_blend" if len(weights) > 1 else f"_{next(iter(weights)).split('_')[0]}"
    )
    names = [f"{key} (weight {weight:g})" for key, weight in sorted(weights.items())]
    if len(weights) > 1:
        exported = (
            "The session's final model: a blend of "
            f"{', '.join(names[:-1])} and {names[-1]}."
        )
    elif weights.keys() == final_weights.keys():
        exported = f"The session's final model: experiment {next(iter(weights))} alone."
    else:
        exported = (
            f"Experiment {next(iter(weights))} alone, not the session's final model."
        )
    is_final = experiment is None or weights.keys() == final_weights.keys()
    X, y = load_data(str(work / "train.csv"), target="target")
    # A `fold` column only assigns the rows to validation folds. Autofit fits and
    # predicts without it, so it is no feature of a recipe either.
    X, folds = _extract_fold_column(X)
    # On the API's model classes, whatever TabPFN this machine is set to.
    with settings.using(None):
        members = [
            _member(exp / key, weight, X, y) for key, weight in sorted(weights.items())
        ]
    task = meta["config"]["task"]
    # A final model of one experiment has no blend score.
    score = final["score"] if len(members) > 1 else members[0]["score"]
    path = Path(output) if output else Path.cwd()
    if path.is_dir():
        path = path / f"af_recipe_{slug}.py"
    train_file = Path(data["csv"]).name
    requirement, warning = _autofit_requirement()
    text = _notebook(
        members,
        session=meta["session_id"],
        data=train_file,
        target=data["target"],
        features=list(X.columns),
        task=task,
        metric=display_name(meta["metric"]),
        score=score,
        chart=_chart(exp, task, members, score if len(members) > 1 else None),
        versions=versions,
        requirement=requirement,
        is_final=is_final,
        own_folds=folds is not None,
        file=path.name,
        slug=slug,
    )
    # A name from the data or the session (a target with a quote in it) can break
    # the text it is written into.
    try:
        compile(text, path.name, "exec")
    except SyntaxError as e:
        raise ValueError(f"the recipe would not be valid Python: {e}") from e
    if path.exists() and not force and path.read_text() != text:
        raise RecipeExists(
            f"{path} is there with other content (edited, or another model)"
        )
    path.write_text(text)
    return {
        "recipe": str(path.resolve()),
        "experiments": [m["key"] for m in members],
        "exported": exported,
        **({"warning": warning} if warning else {}),
        "open": f"uvx marimo edit --sandbox {_shell_path(path, absolute)}",
        "command": (
            f"uv run {_shell_path(path, absolute)} "
            f"--train {_shell_path(data['csv'], absolute)} new_rows.csv"
        ),
    }


def recipe_model(recipe: str | Path) -> tuple[str, str]:
    """The session a recipe was exported from, and its model.

    The model is an experiment's number, or `blend`. A recipe keeps both in its
    `RECIPE` line, also after the file is renamed or edited.

    Raises ValueError for a file without that line.
    """
    # The model has no underscore in it; a session's id may.
    named = re.search(r"^ +RECIPE = '(.+)_([^_']+)'$", Path(recipe).read_text(), re.M)
    if named is None:
        raise ValueError(f"{recipe} is not a recipe that `autofit export` wrote")
    return named[1], named[2]


def check_recipe(session_dir: str | Path, recipe: str | Path) -> dict:
    """Run a recipe and compare its predictions with the session's model's.

    The recipe runs as its command does (`uv run`), fits on the session's
    training CSV and predicts that file's first rows. The model the recipe was
    exported from (`recipe_model`) predicts the same rows: the session's final
    model, or one experiment. This calls the TabPFN API: a fit for each of the
    recipe's experiments, and one for an experiment outside the final model.

    Returns the number of rows, the largest difference between two predictions
    (probabilities for classification), and which model it compared with
    (`against`).

    Raises ValueError when the recipe is of another session or of an earlier
    final model of it, when Autofit is set to the user's own endpoint here, when
    the recipe does not run, and when a prediction differs or is missing.
    """
    session_dir, recipe = Path(session_dir), Path(recipe).resolve()
    meta = sessions.read_meta_strict(session_dir)
    session, number = recipe_model(recipe)
    if session != meta["session_id"]:
        raise ValueError(f"{recipe} is a recipe of session {session}")
    # A recipe stops where Autofit is set to an own endpoint, and the session's
    # model would be refused there: say why, before either runs.
    if settings.endpoint() is not None:
        raise ValueError(
            "This machine's Autofit is set to your own TabPFN endpoint. A recipe "
            "fits through the Prior Labs TabPFN API, so it cannot be checked here: "
            "run the check where Autofit uses the API"
        )
    exp = find_session_dir(session_dir / "work")
    final = json.loads((exp / FINAL_MODEL_FILE).read_text())
    final_weights = final["weights"] or {final["best"]: 1.0}
    # A blend's recipe names only the session. After more experiments, or a pin,
    # the session's final model is another one: the recipe is not wrong, but
    # there is no model left to compare it with. `EXPORTED` says which blend the
    # recipe was exported as, also after an edit of the weights that run.
    written = recipe.read_text()
    recorded = re.search(r"^ +EXPORTED = (\{.*\})$", written, re.M)
    if recorded:
        blended = ast.literal_eval(recorded[1])
    else:
        # A recipe from before `EXPORTED` holds the blend in `build_model` only.
        blended = {
            key: float(weight)
            for key, weight in re.findall(
                r"^ +\(member_(\w+), ([\d.]+), ", written, re.M
            )
        }
    if number == "blend" and blended != final_weights:
        raise ValueError(
            f"{recipe} holds an earlier final model of session {session} "
            f"({_weights(blended)}). The final model is now {_weights(final_weights)}: "
            "export it again to check it"
        )
    data = meta["data"]
    csv = Path(data["csv"])
    if not csv.is_file():
        raise ValueError(
            f"the check needs the session's training CSV, and {csv} is gone"
        )
    # The first rows as text, so the copy holds each value as the CSV writes it.
    rows = pd.read_csv(csv, dtype=str, keep_default_na=False, nrows=_CHECK_ROWS)
    with tempfile.TemporaryDirectory() as folder:
        sample, got = Path(folder) / "rows.csv", Path(folder) / "predictions.csv"
        rows.drop(columns=[data["target"]]).to_csv(sample, index=False)
        run = subprocess.run(
            [
                *_RUN_RECIPE,
                str(recipe),
                "--train",
                str(csv),
                str(sample),
                "-o",
                str(got),
            ],
            capture_output=True,
            text=True,
            cwd=folder,
        )
        if run.returncode:
            raise ValueError(
                f"{recipe} did not run: {(run.stderr or run.stdout).strip()[-800:]}"
            )
        predicted = pd.read_csv(got)
        # The rows as the recipe reads them: text columns of the training rows as text.
        train = pd.read_csv(csv)
        text = dict.fromkeys(train.select_dtypes(include="object").columns, str)
        new = pd.read_csv(sample, dtype=text or None)
    model = scoring.load_model(session_dir)
    training = scoring._training(session_dir)
    X, _ = scoring._features(session_dir, new, training[0])
    against = "the session's final model"
    if number != "blend":
        key = experiment_dir_name(exp, number, succeeded=True)
        # A final model of that one experiment is fitted already.
        if final_weights.keys() != {key}:
            model, _ = scoring.experiment_model(model, key, training)
            against = f"the session's experiment {key}"
    labels, proba = model._outputs(X)
    if proba is None:
        ours, theirs = predicted[["prediction"]].to_numpy(float), labels.reshape(-1, 1)
    else:
        columns = [f"proba_{label}" for label in model.classes_]
        ours, theirs = predicted[columns].to_numpy(float), proba
    # A missing prediction is no agreement, and a missing number compares as
    # neither larger nor smaller than the tolerance.
    blank = int(np.isnan(ours).any(axis=1).sum())
    if len(predicted) != len(new):
        found = f"it wrote {len(predicted)} predictions for {len(new)} training rows"
    elif blank:
        found = f"it wrote no prediction for {blank} of {len(new)} training rows"
    else:
        largest = float(np.abs(ours - theirs).max())
        if largest <= _CHECK_TOLERANCE:
            return {"rows": len(new), "largest_difference": largest, "against": against}
        found = f"on {len(new)} training rows the largest difference is {largest:.2e}"
    raise ValueError(
        f"{recipe} does not predict as {against} does: {found}. Do not use it; "
        "`autofit feedback` reports this to the Autofit team"
    )


def _weights(weights: dict[str, float]) -> str:
    """A model's experiments and their weights, in a sentence."""
    return ", ".join(
        f"{key} (weight {weight:g})" for key, weight in sorted(weights.items())
    )


def _autofit_requirement() -> tuple[str, str | None]:
    """The line of a recipe that installs this Autofit, and a warning if it may not.

    It names the commit this Autofit was installed from. An install from git
    records it in the package (`direct_url.json`); Claude Code records it for a
    plugin (`_plugin_source`). Without either, as in a development checkout, the
    line names the release of this version, which can be older than the code
    here.
    """
    origin = _install_origin()
    url, commit = origin.get("url", ""), (origin.get("vcs_info") or {}).get("commit_id")
    subdirectory = origin.get("subdirectory", _SUBDIRECTORY)
    if not commit and url.startswith("file:"):
        url, commit = _plugin_source(Path(unquote(urlparse(url).path)))
        subdirectory = _SUBDIRECTORY
    if commit:
        return f"autofit @ git+{url}@{commit}#subdirectory={subdirectory}", None
    release = f"v{metadata.version('autofit')}"
    return (
        f"autofit @ git+{_REPOSITORY}@{release}#subdirectory={_SUBDIRECTORY}",
        "This Autofit does not know the commit it was installed from, so the recipe "
        f"installs the release {release}. If this Autofit is newer than that "
        "release, the recipe may run other code than the session did.",
    )


def _install_origin() -> dict:
    """What the installer recorded about where this Autofit came from."""
    return json.loads(
        metadata.distribution("autofit").read_text("direct_url.json") or "{}"
    )


def _plugin_source(installed_from: Path) -> tuple[str, str | None]:
    """The repository and commit of the Claude Code plugin in `installed_from`.

    Claude Code lists its plugins in `installed_plugins.json`, each with its
    folder and the commit of its marketplace's repository, and the repositories
    in `known_marketplaces.json` next to it. Returns ("", None) for a folder
    that is no such plugin.
    """
    listed = next(
        (
            folder / "installed_plugins.json"
            for folder in installed_from.parents
            if (folder / "installed_plugins.json").is_file()
        ),
        None,
    )
    if listed is None:
        return "", None
    try:
        plugins = json.loads(listed.read_text())["plugins"]
        marketplaces = json.loads(
            listed.with_name("known_marketplaces.json").read_text()
        )
    except (OSError, ValueError, KeyError):
        return "", None
    for name, installs in plugins.items():
        url = marketplaces.get(name.rpartition("@")[2], {}).get("source", {}).get("url")
        for install in installs:
            folder = Path(install.get("installPath", ""))
            inside = folder in (installed_from, *installed_from.parents)
            if inside and url and install.get("gitCommitSha"):
                return url, install["gitCommitSha"]
    return "", None


def _chart(exp: Path, task: str, members: list[dict], blend_score: float | None) -> str:
    """The session's experiments by score, as the report draws them.

    A ring marks the recipe's experiments, and a line its score when it blends
    several.
    """
    facts = build_facts(exp, task=task)
    keys = {m["key"] for m in members}
    points = [
        {
            "number": x["number"],
            "score": x["score"],
            "baseline": x["baseline"],
            "up": bool(x["beats_baseline"]),
            "member": x["id"] in keys,
            "label": f"{x['id']}: {x['score_text']}"
            + (f" · {x['change_text']}" if x["change_text"] else ""),
        }
        for x in facts["experiments"]
    ]
    svg = scores_chart(
        points,
        baseline=(facts.get("baseline") or {}).get("score"),
        final=blend_score,
        final_label="this recipe",
        greater=facts["metric"]["greater_is_better"],
    )
    # One element on a line, so the file stays readable as text.
    return svg.replace(">", ">" + _HOVER, 1).replace("><", ">\n<")


def _shell_path(path: str | Path, absolute: bool) -> str:
    """A path as a shell word: from the current folder when it is inside it.

    With `absolute`, always the full path.
    """
    path, here = Path(path).resolve(), Path.cwd().resolve()
    inside = not absolute and path.is_relative_to(here)
    return shlex.quote(str(path.relative_to(here) if inside else path))


def _member(directory: Path, weight: float, X: pd.DataFrame, y: pd.Series) -> dict:
    """One experiment of a recipe: its code as a function, and its record.

    Raises ValueError when that function does not build the pipeline the
    session saved for the experiment.
    """
    key = directory.name
    with open(directory / "pipeline.pkl", "rb") as f:
        saved = cloudpickle.load(f)  # noqa: S301 — a session the user created
    script = directory / "train.py"
    if script.exists():
        body, result = _without_scoring(script.read_text(), key)
    else:
        body, result = _plain_tabpfn(saved, key), "pipeline"
    source = (
        f"def member_{key}():\n{textwrap.indent(body, '    ')}\n\n    return {result}\n"
    )
    try:
        namespace: dict = {}
        exec(compile(source, f"member_{key}", "exec"), namespace)  # noqa: S102
        built = namespace[f"member_{key}"]()
    except Exception as e:
        raise ValueError(
            f"{key}'s script does not build its pipeline inside a function "
            f"({type(e).__name__}: {e})"
        ) from e
    model, saved_model = built.steps[-1][1], saved.steps[-1][1]
    settings = {
        k: saved_model.get_params(deep=False)[k]
        for k in _SAVED_SETTINGS
        if k in _differing(model, saved_model)
    }
    model.set_params(**settings)
    try:
        same = _same(built, saved, X, y)
    except Exception as e:
        raise ValueError(
            f"{key}'s feature steps do not fit on the session's training rows, so "
            f"the recipe cannot be compared with the session ({type(e).__name__}: {e})"
        ) from e
    if not same:
        raise ValueError(
            f"{key}'s script no longer builds the pipeline the session scored: "
            "it changed since the experiment ran"
        )
    record = json.loads((directory / "result.json").read_text())
    return {
        "key": key,
        "weight": weight,
        "source": source,
        "settings": settings,
        "score": record["metrics"]["score"],
        "description": record.get("description") or "",
    }


def _without_scoring(script: str, key: str) -> tuple[str, str]:
    """The script up to its final `evaluate(...)` call, and the pipeline's name."""
    last = ast.parse(script).body[-1]
    call = last.value if isinstance(last, ast.Expr) else None
    if not (
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == "evaluate"
        and call.args
        and isinstance(call.args[0], ast.Name)
    ):
        raise ValueError(f"{key}'s script does not end with evaluate(pipeline, ...)")
    lines = script.splitlines()[: last.lineno - 1]
    return "\n".join(lines).rstrip(), call.args[0].id


def _plain_tabpfn(saved: Pipeline, key: str) -> str:
    """The code of a run Autofit made itself, without a script: plain TabPFN."""
    model = saved.steps[-1][1]
    kinds = [
        kind
        for kind in ("tabpfn", "tabpfn-regressor")
        if type(get_model(kind)) is type(model)
    ]
    plain = (
        len(saved.steps) == 1
        and kinds
        and not _differing(get_model(kinds[0]), model) - set(_SAVED_SETTINGS)
    )
    if not plain:
        raise ValueError(f"{key} has no script and is not plain TabPFN")
    return (
        "from sklearn.pipeline import Pipeline\n\n"
        "from autofit.core import get_model\n\n"
        f'pipeline = Pipeline([("model", get_model("{kinds[0]}"))])'
    )


def _differing(a: object, b: object) -> set[str]:
    """The names of the settings two estimators differ in.

    A setting counts by its text, without the address a function's text holds:
    the same function has another one in every process.
    """
    ours, theirs = (
        {k: _ADDRESS.sub("", repr(v)) for k, v in x.get_params(deep=False).items()}
        for x in (a, b)
    )
    return {k for k in ours.keys() | theirs.keys() if ours.get(k) != theirs.get(k)}


def _same(built: Pipeline, saved: Pipeline, X: pd.DataFrame, y: pd.Series) -> bool:
    """Whether two pipelines have the same steps, settings and features.

    The features are compared on the first training rows, fitted on those rows,
    or on all rows when the first ones cannot be fitted alone.
    """
    if [name for name, _ in built.steps] != [name for name, _ in saved.steps]:
        return False
    for (_, a), (_, b) in zip(built.steps, saved.steps):
        # A step can be "passthrough" or None, which has no settings.
        if not (hasattr(a, "get_params") and hasattr(b, "get_params")):
            if a != b:
                return False
        elif _differing(a, b):
            return False
    if len(saved.steps) == 1:
        return True
    try:
        made = _features(
            (built, saved), X[:_ROWWISE_CHECK_ROWS], y[:_ROWWISE_CHECK_ROWS]
        )
    except Exception:  # noqa: BLE001 — whatever the agent's feature code raises
        # The first rows alone may not fit (a class that only comes later). All
        # rows do: the session fitted on them.
        made = _features((built, saved), X, y)
    return made[0].equals(made[1])


def _features(
    pipelines: tuple[Pipeline, ...], X: pd.DataFrame, y: pd.Series
) -> list[pd.DataFrame]:
    """The features each pipeline's steps make of `X`, fitted on it."""
    made = []
    for pipeline in pipelines:
        features = transform_steps(pipeline[:-1].fit(X, y), X)
        made.append(
            pd.DataFrame(features.toarray() if sparse.issparse(features) else features)
        )
    return made


def _text(markdown: str) -> str:
    """A notebook cell that shows `markdown`."""
    # Three quotes in a name from the data would end the cell's text.
    body = textwrap.indent(markdown.replace('"""', "'''"), "    ")
    return f'@app.cell(hide_code=True)\ndef _():\n    mo.md(r"""\n{body}\n    """)\n'


def _notebook(
    members: list[dict],
    *,
    chart: str,
    session: str,
    data: str,
    target: str,
    features: list[str],
    task: str,
    metric: str,
    score: float,
    versions: dict,
    requirement: str,
    is_final: bool,
    own_folds: bool,
    file: str,
    slug: str,
) -> str:
    """The recipe's text: a marimo notebook that is also a script."""
    blend = len(members) > 1
    total = sum(m["weight"] for m in members)
    what = (
        f"a blend of {len(members)} experiments"
        if blend
        else f"experiment `{members[0]['key']}`"
    )
    command = f"uv run {file} --train {data} new_rows.csv"
    found = (
        f"The model that Autofit session `{session}` found on `{data}`: {what}"
        if is_final
        else f"One experiment of Autofit session `{session}` on `{data}`, not the "
        f"session's final model: {what}"
    )
    cells = [
        _text(
            f"# Autofit recipe: predicts {target}\n\n"
            f"{found}, {metric} {score:.4f} in cross-validation.\n\n"
            "This file holds everything the model needs but the data: the feature "
            "code as Autofit's agent wrote it, the TabPFN settings, and the code "
            "that fits and predicts. Read the feature code before you run it.\n\n"
            f"```\n{command}\n```\n\n"
            "It fits on the training rows through the TabPFN API, predicts the new "
            f"rows and writes `new_rows.{slug}.predictions.csv`. The API key comes "
            "from the `TABPFN_TOKEN` environment variable, or from your "
            "`autofit login` sign-in on this machine. Where Autofit is set to your "
            "own TabPFN endpoint, the recipe stops and says so: a recipe is for the "
            "API only."
            + (
                "\n\nThe session scored its experiments on the folds of the `fold` "
                "column. The model does not read that column: the recipe ignores "
                "it in the training CSV, and the new rows do not need it."
                if own_folds
                else ""
            )
        ),
        _text(
            "## Where it comes from\n\n"
            f"Every experiment of session `{session}`, in the order it ran, by "
            f"{metric}; up is better. A ring marks the ones in this recipe, the "
            "dashed line is plain TabPFN, and the stepped line is the best so far. "
            "Hover a point for its name and score."
        ),
        "@app.cell(hide_code=True)\ndef _():\n"
        f'    mo.Html(r"""\n{textwrap.indent(chart, "    ")}\n    """)\n',
        _text(
            "## 1. The experiments\n\n"
            "Each function below builds one experiment's pipeline: its feature "
            "steps, then TabPFN with the experiment's settings."
        ),
    ]
    for m in members:
        share = f"Weight {m['weight']:g} of {total:g}. " if blend else ""
        said = html.escape(m["description"], quote=False)
        cells.append(
            _text(
                f"### {m['key']}\n\n"
                f"{share}{metric} {m['score']:.4f} alone.\n\n{said}".rstrip()
            )
        )
        cells.append("@app.function\n" + m["source"])
    how = (
        "The model is the weighted mean of the experiments' predictions, as "
        "Autofit blends its final model."
        if blend
        else "The model is the one experiment."
    )
    cells.append(
        _text(f"## 2. The model\n\n{how} It is fitted on the training rows each time.")
    )
    cells.append(_BLEND)
    table = "".join(
        f"        (member_{m['key']}, {m['weight']!r}, {m['settings']!r}),\n"
        for m in members
    )
    cells.append(_BUILD.replace("{table}", table))
    cells.append(
        _text(
            "## 3. Run it\n\n"
            "As a command, where the last cell runs `main()`:\n\n"
            f"```\n{command} [-o predictions.csv]\n```\n\n"
            "Every run fits again. To predict several files, put their rows in "
            "one CSV, or fit once from your own code (below).\n\n"
            "As a notebook, to read and change it:\n\n"
            f"```\nuvx marimo edit --sandbox {file}\n```\n\n"
            "From your own code:\n\n"
            "```python\n"
            f"from {Path(file).stem} import FEATURES, TARGET, build_model\n"
            f"from {Path(file).stem} import read_rows\n\n"
            'train, new_rows = read_rows("train.csv", "new_rows.csv")\n'
            "model = build_model().fit(train[FEATURES], train[TARGET])\n"
            "model.predict(new_rows[FEATURES])\n"
            "```\n\n"
            "`read_rows` keeps a column that is text in the training rows as text "
            "in the new rows, so a code such as `001` does not become the number 1."
        )
    )
    # Written as code, with `%` doubled: argparse fills its help texts with `%`.
    sentences = {
        "{description}": (
            f"Predict new rows with a recipe of Autofit session {session}."
        ),
        "{train_help}": f"CSV of the training rows, with the {target} column",
    }
    main = _MAIN
    for placeholder, sentence in sentences.items():
        main = main.replace(
            placeholder, json.dumps(sentence.replace("%", "%%"), ensure_ascii=False)
        )
    cells.append(main)
    cells.append(_RUN)
    requirements = [
        f"marimo>={_MARIMO}",
        requirement,
        *(f"{package}=={versions[package]}" for package in _PINNED),
    ]
    header = (
        "# /// script\n"
        f'# requires-python = "=={versions["python"]}.*"\n'
        "# dependencies = [\n"
        + "".join(f'#     "{requirement}",\n' for requirement in requirements)
        + "# ]\n# ///\n\nimport marimo\n\n"
        f'__generated_with = "{_MARIMO}"\napp = marimo.App()\n\n'
    )
    setup = (
        _SETUP.replace("{exported}", repr({m["key"]: m["weight"] for m in members}))
        .replace("{target}", repr(target))
        .replace("{slug}", repr(slug))
        .replace("{features}", repr(features))
        .replace("{task}", repr(task))
    )
    blocks = [header + setup.rstrip(), *(cell.rstrip() for cell in cells), _FOOTER]
    return "\n\n\n".join(blocks)


_SETUP = """with app.setup:
    import argparse
    import sys
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import pandas as pd
    from sklearn.base import BaseEstimator, clone

    # marimo keeps a name that starts with an underscore inside its cell.
    from autofit import settings as autofit_settings
    from autofit.core.autofit import _align_to_fit_dtypes as align_to_fit_dtypes
    from autofit.core.autofit import _allnull_columns as allnull_columns
    from autofit.core.data import canonical_frame, canonical_target
    from autofit.core.evaluate import transform_steps
    from autofit.prerequisites import tabpfn_token

    TARGET = {target}
    FEATURES = {features}
    TASK = {task}
    # Names this recipe's predictions file, apart from Autofit's own.
    RECIPE = {slug}
    # The experiments and their weights as exported. `autofit check` reads this
    # record to see whether they are still the session's final model.
    # `build_model` holds the weights that run.
    EXPORTED = {exported}
    # A recipe fits through the TabPFN API. Where Autofit is set to the user's own
    # TabPFN endpoint it stops, so that no rows go to the API from there.
    OWN_ENDPOINT = (
        "This machine's Autofit is set to your own TabPFN endpoint. A recipe fits "
        "through the Prior Labs TabPFN API, so it does not run here. Run it where "
        "Autofit uses the API, or switch Autofit to the API with "
        "`autofit configure --tabpfn-api`."
    )
"""

_BLEND = '''@app.class_definition
class Blend(BaseEstimator):
    """The weighted mean of the experiments' predictions.

    It takes a table as Autofit's own model does. `fit` and the predictions read
    it as a CSV holds it, which gives the columns the types the experiments were
    written for, and the predictions give each column the type it had in the
    training rows.
    """

    def __init__(self, pipelines, weights, task):
        self.pipelines = pipelines
        self.weights = weights
        self.task = task

    def fit(self, X, y):
        X, y = canonical_frame(X), canonical_target(y)
        self.dtypes_ = dict(X.dtypes)
        self.empty_ = allnull_columns(X)
        self.pipelines_ = [clone(pipeline).fit(X, y) for pipeline in self.pipelines]
        if self.task != "regression":
            self.classes_ = np.asarray(self.pipelines_[0].classes_)
        return self

    def _blend(self, X, method):
        text = [column for column, dtype in self.dtypes_.items() if dtype == object]
        X = canonical_frame(X[list(self.dtypes_)], str_cols=text)
        X = align_to_fit_dtypes(X, self.dtypes_, self.empty_)
        total = 0.0
        for pipeline, weight in zip(self.pipelines_, self.weights):
            features = X
            if len(pipeline.steps) > 1:
                # An infinite feature (a ratio over zero) counts as missing.
                features = transform_steps(pipeline[:-1], X)
                if isinstance(features, pd.DataFrame):
                    features = features.replace([np.inf, -np.inf], np.nan)
                elif np.issubdtype(np.asarray(features).dtype, np.floating):
                    features = np.where(np.isinf(features), np.nan, features)
            output = getattr(pipeline.steps[-1][1], method)(features)
            total = total + np.asarray(output, dtype=float) * weight
        return total / sum(self.weights)

    def predict_proba(self, X):
        return self._blend(X, "predict_proba")

    def predict(self, X):
        if self.task == "regression":
            return self._blend(X, "predict")
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
'''

_BUILD = '''@app.function
def build_model():
    """The recipe's model, not fitted yet. `fit` and `predict` call the TabPFN API."""
    if autofit_settings.endpoint() is not None:
        raise RuntimeError(OWN_ENDPOINT)
    # Each experiment's pipeline, its weight, and the model settings Autofit saved
    # with it.
    members = [
{table}    ]
    pipelines = []
    for build, _, settings in members:
        pipeline = build()
        pipeline.steps[-1][1].set_params(**settings)
        pipelines.append(pipeline)
    return Blend(pipelines, [weight for _, weight, _ in members], TASK)
'''

_MAIN = '''@app.function
def read_rows(train_csv, new_rows_csv):
    """The training rows and the new rows of two CSVs, as Autofit reads them.

    A column that is text in the training rows stays text in the new rows: a
    code such as 001 does not become the number 1.
    """
    train = pd.read_csv(train_csv)
    text = dict.fromkeys(train.columns[train.dtypes == object], str)
    return train, pd.read_csv(new_rows_csv, dtype=text or None)


@app.function
def main():
    """The command: fit on the training rows, predict the new rows, write them."""
    parser = argparse.ArgumentParser(description={description})
    parser.add_argument("new_rows", type=Path, help="CSV of the rows to predict")
    parser.add_argument(
        "--train",
        type=Path,
        required=True,
        help={train_help},
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="where to write (default: <new_rows>.<recipe>.predictions.csv)",
    )
    args = parser.parse_args()
    if autofit_settings.endpoint() is not None:
        sys.exit(OWN_ENDPOINT)
    if not tabpfn_token():
        sys.exit("No TabPFN API key: set TABPFN_TOKEN, or run `autofit login`.")

    train, new = read_rows(args.train, args.new_rows)
    missing = [c for c in [*FEATURES, TARGET] if c not in train.columns]
    if missing:
        sys.exit(f"{args.train} has no column: {', '.join(missing)}.")
    X, y = train[FEATURES], train[TARGET]
    missing = [c for c in FEATURES if c not in new.columns]
    if missing:
        sys.exit(f"{args.new_rows} has no column: {', '.join(missing)}.")

    print(f"Fitting on {len(X)} rows, predicting {len(new)}.", file=sys.stderr)
    model = build_model().fit(X, y)
    out = pd.DataFrame(index=new.index)
    if TASK == "regression":
        out["prediction"] = model.predict(new)
    else:
        proba = model.predict_proba(new)
        out["prediction"] = model.classes_[proba.argmax(axis=1)]
        for i, label in enumerate(model.classes_):
            out[f"proba_{label}"] = proba[:, i]
    # The columns the model does not read (an id) go first, so each prediction
    # keeps its row. The target and a `fold` column, when the new rows have them,
    # stay out.
    left_out = [*FEATURES, TARGET, *out.columns]
    kept = [c for c in new.columns if c not in left_out and c.lower() != "fold"]
    path = args.output or args.new_rows.with_suffix(f".{RECIPE}.predictions.csv")
    pd.concat([new[kept], out], axis=1).to_csv(path, index=False)
    print(f"{len(out)} predictions written to {path}")
'''

_RUN = """@app.cell
def _():
    if mo.app_meta().mode == "script":
        main()
"""

_FOOTER = """if __name__ == "__main__":
    app.run()
"""
