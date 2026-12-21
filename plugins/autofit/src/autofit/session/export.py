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
import shlex
import textwrap
from importlib import metadata
from pathlib import Path

import cloudpickle
import pandas as pd
from sklearn.pipeline import Pipeline

from autofit.core import get_model
from autofit.core.data import load_data
from autofit.core.evaluate import _ROWWISE_CHECK_ROWS, transform_steps
from autofit.core.metrics import display_name
from autofit.core.report_facts import build_facts
from autofit.core.report_html import scores_chart
from autofit.records import FINAL_MODEL_FILE, experiment_dir_name
from autofit.session import sessions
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
# `scores_chart` leaves a point's label to its page's stylesheet, which shows it on
# hover. A notebook has no such stylesheet, so the drawing carries the rules.
_HOVER = (
    "<style>.hv .tip{opacity:0;pointer-events:none}"
    ".hv:hover .tip,.hv:focus .tip{opacity:1}</style>"
)


def export_recipe(
    session_dir: str | Path,
    experiment: str | None = None,
    output: str | Path | None = None,
) -> dict:
    """Write the recipe of the session's final model, or of one `experiment`.

    Without `output`, into the current folder. Returns the recipe's path, its
    experiments, and the commands that open it as a notebook (`open`) and that
    predict with it (`command`).

    Raises ValueError for a session a recipe cannot reproduce, and for an
    experiment whose script no longer builds the pipeline the session scored.
    """
    session_dir = Path(session_dir)
    meta = sessions.read_meta(session_dir)
    work = session_dir / "work"
    exp = find_session_dir(work)
    if exp is None or not (exp / FINAL_MODEL_FILE).exists():
        raise ValueError("the session has no final model yet")
    final = json.loads((exp / FINAL_MODEL_FILE).read_text())
    data = meta["data"]
    for what, has in (
        ("lookup tables", data.get("tables")),
        ("a fixed test set", data.get("test_set")),
        ("a fold column", meta["profile"].get("fold_column")),
        ("a post-processing step", final["postprocess"]),
    ):
        if has:
            raise ValueError(f"a recipe cannot reproduce a session with {what} yet")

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
    elif weights == final_weights:
        exported = f"The session's final model: experiment {next(iter(weights))} alone."
    else:
        exported = (
            f"Experiment {next(iter(weights))} alone, not the session's final model."
        )
    X, y = load_data(str(work / "train.csv"), target="target")
    members = [
        _member(exp / key, weight, X, y) for key, weight in sorted(weights.items())
    ]
    task = meta["config"]["task"]
    # A final model of one experiment has no blend score.
    score = final["score"] if len(members) > 1 else members[0]["score"]
    path = Path(output) if output else Path.cwd() / f"af_recipe_{slug}.py"
    train_file = Path(data["csv"]).name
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
        versions=json.loads((session_dir / sessions.MODEL_VERSIONS).read_text()),
        file=path.name,
        slug=slug,
    )
    # A name from the data or the session (a target with a quote in it) can break
    # the text it is written into.
    try:
        compile(text, path.name, "exec")
    except SyntaxError as e:
        raise ValueError(f"the recipe would not be valid Python: {e}") from e
    path.write_text(text)
    return {
        "recipe": str(path.resolve()),
        "experiments": [m["key"] for m in members],
        "exported": exported,
        "open": f"uvx marimo edit --sandbox {_from_here(path)}",
        "command": (
            f"uv run {_from_here(path)} --train {_from_here(data['csv'])} new_rows.csv"
        ),
    }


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


def _from_here(path: str | Path) -> str:
    """A path as a shell word: relative to the current folder when it is inside it."""
    path, here = Path(path).resolve(), Path.cwd().resolve()
    return shlex.quote(
        str(path.relative_to(here) if path.is_relative_to(here) else path)
    )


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
    if not _same(built, saved, X, y):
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
    """The names of the settings two estimators differ in."""
    ours, theirs = a.get_params(deep=False), b.get_params(deep=False)
    return {
        k
        for k in ours.keys() | theirs.keys()
        if repr(ours.get(k)) != repr(theirs.get(k))
    }


def _same(built: Pipeline, saved: Pipeline, X: pd.DataFrame, y: pd.Series) -> bool:
    """Whether two pipelines have the same steps, settings and features.

    The features are compared on the first training rows, fitted on those rows.
    """
    if [name for name, _ in built.steps] != [name for name, _ in saved.steps]:
        return False
    if any(_differing(a, b) for (_, a), (_, b) in zip(built.steps, saved.steps)):
        return False
    if len(saved.steps) == 1:
        return True
    X, y = X[:_ROWWISE_CHECK_ROWS], y[:_ROWWISE_CHECK_ROWS]
    made = [
        pd.DataFrame(transform_steps(pipeline[:-1].fit(X, y), X))
        for pipeline in (built, saved)
    ]
    return made[0].equals(made[1])


def _text(markdown: str) -> str:
    """A notebook cell that shows `markdown`."""
    body = textwrap.indent(markdown, "    ")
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
    cells = [
        _text(
            f"# Autofit recipe: predicts {target}\n\n"
            f"The model that Autofit session `{session}` found on `{data}`: {what}, "
            f"{metric} {score:.4f} in cross-validation.\n\n"
            "This file holds everything the model needs but the data: the feature "
            "code as Autofit's agent wrote it, the TabPFN settings, and the code "
            "that fits and predicts. Read the feature code before you run it.\n\n"
            f"```\n{command}\n```\n\n"
            "It fits on the training rows through the TabPFN API, predicts the new "
            f"rows and writes `new_rows.{slug}.predictions.csv`. The API key comes "
            "from the `TABPFN_TOKEN` environment variable."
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
        said = html.escape(m["description"], quote=False).replace('"""', "'''")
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
            "As a notebook, to read and change it:\n\n"
            f"```\nuvx marimo edit --sandbox {file}\n```\n\n"
            "From your own code:\n\n"
            "```python\n"
            f"from {Path(file).stem} import FEATURES, TARGET, build_model\n\n"
            "model = build_model().fit(train[FEATURES], train[TARGET])\n"
            "model.predict(new_rows[FEATURES])\n"
            "```"
        )
    )
    cells.append(_MAIN.replace("{session}", session).replace("{target}", target))
    cells.append(_RUN)
    release = metadata.version("autofit")
    requirements = [
        f"marimo>={_MARIMO}",
        f"autofit @ git+{_REPOSITORY}@v{release}#subdirectory=plugins/autofit",
        *(f"{package}=={versions[package]}" for package in _PINNED),
    ]
    header = (
        "# /// script\n"
        f'# requires-python = "{metadata.metadata("autofit")["Requires-Python"]}"\n'
        "# dependencies = [\n"
        + "".join(f'#     "{requirement}",\n' for requirement in requirements)
        + "# ]\n# ///\n\nimport marimo\n\n"
        f'__generated_with = "{_MARIMO}"\napp = marimo.App()\n\n'
    )
    setup = (
        _SETUP.replace("{target}", repr(target))
        .replace("{slug}", repr(slug))
        .replace("{features}", repr(features))
        .replace("{task}", repr(task))
    )
    blocks = [header + setup.rstrip(), *(cell.rstrip() for cell in cells), _FOOTER]
    return "\n\n\n".join(blocks)


_SETUP = """with app.setup:
    import argparse
    import os
    import sys
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import pandas as pd
    from sklearn.base import BaseEstimator, clone

    # marimo keeps a name that starts with an underscore inside its cell.
    from autofit.core.autofit import _align_to_fit_dtypes as align_to_fit_dtypes
    from autofit.core.autofit import _allnull_columns as allnull_columns
    from autofit.core.evaluate import transform_steps

    TARGET = {target}
    FEATURES = {features}
    TASK = {task}
    # Names this recipe's predictions file, apart from Autofit's own.
    RECIPE = {slug}
    # How Autofit reads a table: the columns get the types the experiments were
    # written for.
    READ_CSV = {"low_memory": False, "float_precision": "round_trip"}
"""

_BLEND = '''@app.class_definition
class Blend(BaseEstimator):
    """The weighted mean of the experiments' predictions."""

    def __init__(self, pipelines, weights, task):
        self.pipelines = pipelines
        self.weights = weights
        self.task = task

    def fit(self, X, y):
        self.dtypes_ = dict(X.dtypes)
        self.empty_ = allnull_columns(X)
        self.pipelines_ = [clone(pipeline).fit(X, y) for pipeline in self.pipelines]
        if self.task != "regression":
            self.classes_ = np.asarray(self.pipelines_[0].classes_)
        return self

    def _blend(self, X, method):
        # New rows as Autofit hands them to a fitted model: each column in the type
        # it had in the training rows, and an infinite feature (a ratio over zero)
        # as missing.
        X = align_to_fit_dtypes(X[list(self.dtypes_)], self.dtypes_, self.empty_)
        outputs = []
        for pipeline in self.pipelines_:
            features = X
            if len(pipeline.steps) > 1:
                features = transform_steps(pipeline[:-1], X)
            if isinstance(features, pd.DataFrame):
                features = features.replace([np.inf, -np.inf], np.nan)
            elif np.issubdtype(np.asarray(features).dtype, np.floating):
                features = np.where(np.isinf(features), np.nan, features)
            outputs.append(getattr(pipeline.steps[-1][1], method)(features))
        return np.average(outputs, axis=0, weights=self.weights)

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
def main():
    """The command: fit on the training rows, predict the new rows, write them."""
    parser = argparse.ArgumentParser(
        description="Predict new rows with a recipe of Autofit session {session}."
    )
    parser.add_argument("new_rows", type=Path, help="CSV of the rows to predict")
    parser.add_argument(
        "--train",
        type=Path,
        required=True,
        help="CSV of the training rows, with the {target} column",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="where to write (default: <new_rows>.<recipe>.predictions.csv)",
    )
    args = parser.parse_args()
    if not os.getenv("TABPFN_TOKEN"):
        sys.exit("No TabPFN API key: set the TABPFN_TOKEN environment variable.")

    train = pd.read_csv(args.train, **READ_CSV)
    missing = [c for c in [*FEATURES, TARGET] if c not in train.columns]
    if missing:
        sys.exit(f"{args.train} has no column: {', '.join(missing)}.")
    X, y = train[FEATURES], train[TARGET]
    # A column that is text in the training rows stays text, whatever the new rows
    # hold.
    text = dict.fromkeys(X.columns[X.dtypes == object], str)
    new = pd.read_csv(args.new_rows, dtype=text or None, **READ_CSV)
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
    # keeps its row. The target, when the new rows have it, stays out.
    kept = [c for c in new.columns if c not in [*FEATURES, TARGET, *out.columns]]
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
