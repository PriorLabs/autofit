"""`autofit export`: a session's model as a recipe that predicts (fake TabPFN)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import cloudpickle
import numpy as np
import pandas as pd
import pytest
from session_helpers import CONFIG, churn_csv, fit_session
from sklearn.base import clone

import autofit.core
from autofit.core.data import _READ_CSV_KWARGS
from autofit.records import FINAL_MODEL_FILE
from autofit.session import control, scoring
from autofit.session.export import export_recipe
from autofit.session.progress import find_session_dir

SCRIPT = '''\
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model

MONTHS = 12


class TenureYears(BaseEstimator, TransformerMixin):
    """Tenure in years, and each plan's share of the training rows."""

    def fit(self, X, y=None):
        self.share_ = X["plan"].value_counts(normalize=True).to_dict()
        return self

    def transform(self, X):
        X = X.copy()
        X["tenure_years"] = X["tenure"] / MONTHS
        X["plan_share"] = X["plan"].map(self.share_)
        return X


pipeline = Pipeline([("years", TenureYears()), ("model", get_model("tabpfn"))])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="classification",
    metric="roc_auc",
    experiment_name="tenure_years",
)
'''
SCRIPTED = "090_tenure_years"


@pytest.fixture(scope="module")
def churn(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """A fitted churn session, its fakes in place for the module; copy to change."""
    with pytest.MonkeyPatch.context() as patch:
        yield fit_session(tmp_path_factory.mktemp("churn"), patch)


@pytest.fixture
def blend(churn: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A copy of the session that blends its baseline with a scripted experiment.

    The experiment has what a real one leaves: its script, the pipeline the script
    built with the seed the session drew, and its record.
    """
    session = tmp_path / "session"
    _copy(churn, session)
    exp = find_session_dir(session / "work")
    directory = exp / SCRIPTED
    directory.mkdir()
    (directory / "train.py").write_text(SCRIPT)
    built: dict = {}
    monkeypatch.setattr(
        autofit.core, "evaluate", lambda pipeline, **_: built.update(pipeline=pipeline)
    )
    exec(compile(SCRIPT, "train.py", "exec"), {"__name__": "__main__"})  # noqa: S102
    built["pipeline"].steps[-1][1].set_params(random_state=7)
    with open(directory / "pipeline.pkl", "wb") as f:
        cloudpickle.dump(built["pipeline"], f)
    record = {
        "name": "tenure_years",
        "status": "success",
        "dir": str(directory),
        "metrics": {"score": 0.9},
        "description": "Tenure in years, and how common each plan is.",
    }
    (directory / "result.json").write_text(json.dumps(record))
    with open(exp / "experiments.jsonl", "a") as f:
        f.write(json.dumps(record) + "\n")
    final = json.loads((exp / FINAL_MODEL_FILE).read_text())
    final |= {"weights": {"001_baseline": 1.0, SCRIPTED: 3.0}, "score": 0.91}
    (exp / FINAL_MODEL_FILE).write_text(json.dumps(final))
    return session


def _copy(session: Path, to: Path) -> None:
    """A copy of a session to change; its host may still write a file's next version."""
    shutil.copytree(session, to, ignore=shutil.ignore_patterns("*.tmp"))


def _run(recipe: str | Path, *args: object) -> subprocess.CompletedProcess:
    """The recipe as a script, as `uv run` starts it."""
    return subprocess.run(
        [sys.executable, str(recipe), *map(str, args)], capture_output=True, text=True
    )


def _predictions(folder: Path) -> Path:
    """The file a recipe wrote for `new.csv`, named after the recipe."""
    (path,) = folder.glob("new.*.predictions.csv")
    assert path.name != "new.predictions.csv"
    return path


def _train_csv(session: Path) -> Path:
    return Path(json.loads((session / "session.json").read_text())["data"]["csv"])


def test__export__final_model__recipe_predicts_what_autofit_predict_does(
    churn: Path, tmp_path: Path
) -> None:
    new = churn_csv(tmp_path / "new.csv", n=50)
    want = scoring.predict_csv(churn, new, tmp_path / "want.csv")

    out = export_recipe(churn, output=tmp_path / "recipe.py")
    run = _run(out["recipe"], "--train", _train_csv(churn), new)

    assert run.returncode == 0, run.stderr
    assert "50 predictions written" in run.stdout
    pd.testing.assert_frame_equal(
        pd.read_csv(_predictions(tmp_path)), pd.read_csv(want["predictions"])
    )


def test__export__one_experiment__recipe_predicts_what_that_experiment_does(
    churn: Path, tmp_path: Path
) -> None:
    new = churn_csv(tmp_path / "new.csv", n=50)
    want = scoring.predict_csv(churn, new, tmp_path / "want.csv", experiment="2")

    out = export_recipe(churn, "2", tmp_path / "recipe.py")
    run = _run(
        out["recipe"], "--train", _train_csv(churn), new, "-o", tmp_path / "got.csv"
    )

    assert run.returncode == 0, run.stderr
    assert out["experiments"] == [want["experiment"]["experiment"]]
    pd.testing.assert_frame_equal(
        pd.read_csv(tmp_path / "got.csv"), pd.read_csv(want["predictions"])
    )


def test__export__regression_session__recipe_predicts_what_autofit_predict_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 260)
    rows = pd.DataFrame({"a": a, "b": rng.normal(0, 1, 260), "price": 3 * a})
    rows.iloc[:200].to_csv(tmp_path / "train.csv", index=False)
    rows.iloc[200:].drop(columns="price").to_csv(tmp_path / "new.csv", index=False)
    session = fit_session(
        tmp_path,
        monkeypatch,
        csv=tmp_path / "train.csv",
        target="price",
        config={**CONFIG, "metric": "rmse"},
    )
    want = scoring.predict_csv(session, tmp_path / "new.csv", tmp_path / "want.csv")

    out = export_recipe(session, output=tmp_path / "recipe.py")
    run = _run(out["recipe"], "--train", tmp_path / "train.csv", tmp_path / "new.csv")

    assert run.returncode == 0, run.stderr
    pd.testing.assert_frame_equal(
        pd.read_csv(_predictions(tmp_path)), pd.read_csv(want["predictions"])
    )


def test__export__blend_with_a_scripted_experiment__weighted_mean_of_both_pipelines(
    blend: Path, tmp_path: Path
) -> None:
    exp = find_session_dir(blend / "work")
    train = pd.read_csv(_train_csv(blend), **_READ_CSV_KWARGS)
    new = pd.read_csv(churn_csv(tmp_path / "new.csv", n=50), **_READ_CSV_KWARGS)
    X, y = train.drop(columns="churn"), train["churn"]
    probas = []
    for key in ("001_baseline", SCRIPTED):
        with open(exp / key / "pipeline.pkl", "rb") as f:
            fitted = clone(cloudpickle.load(f)).fit(X, y)
        probas.append(fitted.predict_proba(new[X.columns]))
    want = (probas[0] + 3 * probas[1]) / 4

    out = export_recipe(blend, output=tmp_path / "recipe.py")
    run = _run(out["recipe"], "--train", _train_csv(blend), tmp_path / "new.csv")

    assert run.returncode == 0, run.stderr
    assert out["experiments"] == ["001_baseline", SCRIPTED]
    got = pd.read_csv(_predictions(tmp_path))
    np.testing.assert_allclose(got[["proba_False", "proba_True"]].to_numpy(), want)
    assert not np.allclose(probas[0], probas[1])  # the weights matter


def test__export__recipe__a_valid_marimo_notebook_with_a_chapter_for_each_experiment(
    blend: Path, tmp_path: Path
) -> None:
    recipe = Path(export_recipe(blend, output=tmp_path / "recipe.py")["recipe"])

    check = subprocess.run(
        [sys.executable, "-m", "marimo", "check", "--strict", str(recipe)],
        capture_output=True,
        text=True,
    )

    assert check.returncode == 0, check.stdout + check.stderr
    text = recipe.read_text()
    assert "### 001_baseline\n\n    Weight 1 of 4." in text
    assert f"### {SCRIPTED}\n\n    Weight 3 of 4." in text
    assert "Tenure in years, and how common each plan is." in text
    assert "class TenureYears(BaseEstimator, TransformerMixin):" in text
    assert "uvx marimo edit --sandbox recipe.py" in text
    assert "evaluate(" not in text
    # The chart of the session's experiments: a ring on each of the recipe's two.
    assert text.count("<svg ") == 1 and text.count('r="11"') == 2
    assert "this recipe 0.9100" in text


def test__export__recipe__build_model_imports_from_other_code(
    blend: Path, tmp_path: Path
) -> None:
    export_recipe(blend, output=tmp_path / "recipe.py")
    code = (
        "from recipe import FEATURES, TARGET, build_model\n"
        "model = build_model()\n"
        "print(TARGET, FEATURES, type(model).__name__, model.weights,"
        " model.pipelines[1].steps[-1][1].random_state)"
    )

    run = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True
    )

    assert run.returncode == 0, run.stderr
    assert run.stdout.split() == (
        "churn ['tenure', 'monthly', 'plan'] Blend [1.0, 3.0] 7".split()
    )


def test__export__twice__same_bytes(churn: Path, tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()

    first, second = (
        control.export(
            churn.name, output=tmp_path / to / "recipe.py", session_root=churn.parent
        )
        for to in "ab"
    )

    assert Path(first["recipe"]).read_bytes() == Path(second["recipe"]).read_bytes()
    assert first["text"].startswith(f"Wrote {first['recipe']}\n{first['exported']}\n")
    assert (
        f"  Open the notebook     {first['open']}\n"
        f"  Run it on new rows    {first['command']}\n"
    ) in first["text"]


def test__export__command__paths_that_work_from_the_current_folder(
    churn: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train = _train_csv(churn).resolve()
    recipe = (tmp_path / "my recipe.py").resolve()

    monkeypatch.chdir(tmp_path)
    beside_the_recipe = export_recipe(churn, output=recipe)
    monkeypatch.chdir(train.parent)
    beside_the_data = export_recipe(churn, output=recipe)

    assert beside_the_recipe["command"] == (
        f"uv run 'my recipe.py' --train {train} new_rows.csv"
    )
    assert beside_the_recipe["open"] == "uvx marimo edit --sandbox 'my recipe.py'"
    assert beside_the_data["command"] == (
        f"uv run '{recipe}' --train train.csv new_rows.csv"
    )
    assert beside_the_data["open"] == f"uvx marimo edit --sandbox '{recipe}'"


def test__export__default_name_and_summary__say_what_the_recipe_holds(
    churn: Path, blend: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    sid = json.loads((churn / "session.json").read_text())["session_id"]

    final_one = export_recipe(churn)
    final_blend = export_recipe(blend)
    chosen = export_recipe(blend, SCRIPTED)

    assert Path(final_one["recipe"]).name == f"af_recipe_{sid}_001.py"
    assert final_one["exported"] == (
        "The session's final model: experiment 001_baseline alone."
    )
    assert Path(final_blend["recipe"]).name == f"af_recipe_{sid}_blend.py"
    assert final_blend["exported"] == (
        "The session's final model: a blend of 001_baseline (weight 1) and "
        f"{SCRIPTED} (weight 3)."
    )
    assert Path(chosen["recipe"]).name == f"af_recipe_{sid}_090.py"
    assert chosen["exported"] == (
        f"Experiment {SCRIPTED} alone, not the session's final model."
    )
    assert f"RECIPE = '{sid}_blend'" in Path(final_blend["recipe"]).read_text()


def test__export__script_changed_since_the_run__refused(
    blend: Path, tmp_path: Path
) -> None:
    script = find_session_dir(blend / "work") / SCRIPTED / "train.py"
    script.write_text(script.read_text().replace("MONTHS = 12", "MONTHS = 10"))

    with pytest.raises(ValueError, match=f"{SCRIPTED}'s script no longer builds"):
        export_recipe(blend, output=tmp_path / "recipe.py")

    assert not (tmp_path / "recipe.py").exists()


def test__export__session_with_lookup_tables__refused(
    churn: Path, tmp_path: Path
) -> None:
    session = tmp_path / "session"
    _copy(churn, session)
    meta = json.loads((session / "session.json").read_text())
    meta["data"]["tables"] = {"orders": "orders.csv"}
    (session / "session.json").write_text(json.dumps(meta))

    with pytest.raises(ValueError, match="a session with lookup tables"):
        export_recipe(session, output=tmp_path / "recipe.py")


def test__recipe__new_rows_without_a_training_column__stops_naming_it(
    churn: Path, tmp_path: Path
) -> None:
    out = export_recipe(churn, output=tmp_path / "recipe.py")
    new = pd.read_csv(churn_csv(tmp_path / "new.csv", n=5)).drop(columns="plan")
    new.to_csv(tmp_path / "new.csv", index=False)

    run = _run(out["recipe"], "--train", _train_csv(churn), tmp_path / "new.csv")

    assert run.returncode == 1
    assert "new.csv has no column: plan." in run.stderr
    assert not list(tmp_path.glob("new.*.predictions.csv"))
