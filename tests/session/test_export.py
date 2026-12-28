"""`autofit export`: a session's model as a recipe that predicts (fake TabPFN)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import cloudpickle
import numpy as np
import pandas as pd
import pytest
from session_helpers import CONFIG, churn_csv, fit_session
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

import autofit.core
from autofit import settings
from autofit.core.data import _READ_CSV_KWARGS
from autofit.records import FINAL_MODEL_FILE
from autofit.session import control, scoring, sessions
from autofit.session import export as recipes
from autofit.session.export import export_recipe
from autofit.session.progress import find_session_dir

SCRIPT = '''\
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model

MONTHS = 12


class TenureYears(BaseEstimator, TransformerMixin):
    """Tenure in years and per fee, and each plan's share of the training rows."""

    def fit(self, X, y=None):
        self.share_ = X["plan"].value_counts(normalize=True).to_dict()
        return self

    def transform(self, X):
        X = X.copy()
        X["tenure_years"] = X["tenure"] / MONTHS
        X["tenure_per_fee"] = X["tenure"] / X["monthly"]
        X["plan_share"] = X["plan"].map(self.share_)
        X["plan_length"] = X["plan"].str.len()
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
    """A copy of the session that blends its baseline with a scripted experiment."""
    session = tmp_path / "session"
    _copy(churn, session)
    _add_scripted_experiment(session, monkeypatch)
    return session


def _add_scripted_experiment(session: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Add `SCRIPT` to a session as an experiment, three parts of four of its blend.

    The experiment has what a real one leaves: its script, the pipeline the script
    built with the seed the session drew, and its record.
    """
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


def _copy(session: Path, to: Path) -> None:
    """A copy of a session to change; its host may still write a file's next version."""
    shutil.copytree(session, to, ignore=shutil.ignore_patterns("*.tmp"))


def _run(
    recipe: str | Path, *args: object, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess:
    """The recipe as a script, as `uv run` starts it."""
    return subprocess.run(
        [sys.executable, str(recipe), *map(str, args)],
        capture_output=True,
        text=True,
        env=env,
    )


def _messy_rows(path: Path, n: int = 50) -> Path:
    """New rows as a user's file has them.

    An id and a `Fold` column the model never saw, blanks, text in a numeric
    column, and a zero fee, which the scripted experiment divides by.
    """
    new = pd.read_csv(churn_csv(path, n=n, ids=True))
    new["Fold"] = 0
    new["monthly"] = new["monthly"].astype(object)
    new.loc[0, "monthly"] = "unknown"
    new.loc[1, "monthly"] = 0
    new.loc[2, "tenure"] = np.nan
    new.loc[3, "plan"] = np.nan
    new.to_csv(path, index=False)
    return path


def _edit(path: Path, change: Callable[[dict], None]) -> None:
    """Rewrite a JSON file of a session with `change` applied to its content."""
    content = json.loads(path.read_text())
    change(content)
    path.write_text(json.dumps(content))


def _predictions(folder: Path) -> Path:
    """The file a recipe wrote for `new.csv`, named after the recipe."""
    (path,) = folder.glob("new.*.predictions.csv")
    assert path.name != "new.predictions.csv"
    return path


def _predictions_of(folder: Path, name: str) -> Path:
    (path,) = folder.glob(f"{name}.*.predictions.csv")
    return path


def _train_csv(session: Path) -> Path:
    return Path(json.loads((session / "session.json").read_text())["data"]["csv"])


def test__export__final_model__recipe_predicts_what_autofit_predict_does(
    churn: Path, tmp_path: Path
) -> None:
    new = _messy_rows(tmp_path / "new.csv")
    want = scoring.predict_csv(churn, new, tmp_path / "want.csv")

    out = export_recipe(churn, output=tmp_path / "recipe.py")
    run = _run(out["recipe"], "--train", _train_csv(churn), new)

    assert run.returncode == 0, run.stderr
    assert "50 predictions written" in run.stdout
    got = pd.read_csv(_predictions(tmp_path))
    pd.testing.assert_frame_equal(got, pd.read_csv(want["predictions"]))
    assert list(got.columns[:2]) == ["customer_id", "prediction"]


def test__export__scripted_experiment__recipe_predicts_what_that_experiment_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = fit_session(tmp_path, monkeypatch)
    _add_scripted_experiment(session, monkeypatch)
    new = _messy_rows(tmp_path / "new.csv")
    want = scoring.predict_csv(session, new, tmp_path / "want.csv", experiment=SCRIPTED)

    out = export_recipe(session, SCRIPTED, tmp_path / "recipe.py")
    run = _run(out["recipe"], "--train", _train_csv(session), new)

    assert run.returncode == 0, run.stderr
    pd.testing.assert_frame_equal(
        pd.read_csv(_predictions(tmp_path)), pd.read_csv(want["predictions"])
    )


def test__export__session_scored_on_a_fold_column__recipe_predicts_without_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = pd.read_csv(churn_csv(tmp_path / "train.csv", n=400))
    # Four folds, and some rows for training only.
    rows["fold"] = np.where(rows.index % 10 == 0, -1, rows.index % 4)
    rows.to_csv(tmp_path / "train.csv", index=False)
    session = fit_session(tmp_path, monkeypatch, csv=tmp_path / "train.csv")
    _add_scripted_experiment(session, monkeypatch)
    new = _messy_rows(tmp_path / "new.csv")
    want = scoring.predict_csv(session, new, tmp_path / "want.csv", experiment=SCRIPTED)

    out = export_recipe(session, SCRIPTED, tmp_path / "recipe.py")
    run = _run(out["recipe"], "--train", tmp_path / "train.csv", new)

    assert json.loads((session / "session.json").read_text())["profile"]["fold_column"]
    assert run.returncode == 0, run.stderr
    pd.testing.assert_frame_equal(
        pd.read_csv(_predictions(tmp_path)), pd.read_csv(want["predictions"])
    )
    text = Path(out["recipe"]).read_text()
    assert "FEATURES = ['tenure', 'monthly', 'plan']" in text
    assert "scored its experiments on the folds of the `fold` column" in text


def test__recipe__text_column_with_only_digits_in_the_new_rows__read_as_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codes = {"basic": "001", "pro": "002", "max": "A03"}
    rows = pd.read_csv(churn_csv(tmp_path / "train.csv", n=400))
    rows["plan"] = rows["plan"].map(codes)
    rows.to_csv(tmp_path / "train.csv", index=False)
    session = fit_session(tmp_path, monkeypatch, csv=tmp_path / "train.csv")
    _add_scripted_experiment(session, monkeypatch)
    digits = rows[rows["plan"] != "A03"].head(30).drop(columns="churn")
    digits.to_csv(tmp_path / "digits.csv", index=False)
    with_a_letter = pd.concat([digits, rows[rows["plan"] == "A03"].head(1)])
    with_a_letter.drop(columns="churn").to_csv(tmp_path / "mixed.csv", index=False)
    out = export_recipe(session, SCRIPTED, tmp_path / "recipe.py")

    runs = [
        _run(out["recipe"], "--train", tmp_path / "train.csv", tmp_path / name)
        for name in ("digits.csv", "mixed.csv")
    ]

    assert [run.returncode for run in runs] == [0, 0], runs[0].stderr + runs[1].stderr
    only_digits = pd.read_csv(next(tmp_path.glob("digits.*.predictions.csv")))
    mixed = pd.read_csv(next(tmp_path.glob("mixed.*.predictions.csv")))
    pd.testing.assert_frame_equal(only_digits, mixed.head(30))
    # The same reading is there for a caller's own code. Rows read another way,
    # with the codes as numbers, still reach the feature code as text.
    code = (
        "import pandas as pd\n"
        "from recipe import FEATURES, TARGET, build_model, read_rows\n"
        "train, new = read_rows('train.csv', 'digits.csv')\n"
        "print(sorted(set(new['plan'])))\n"
        "model = build_model().fit(train[FEATURES], train[TARGET])\n"
        "print(len(model.predict(pd.read_csv('digits.csv')[FEATURES])))"
    )
    from_code = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True
    )
    assert from_code.stdout.split("\n")[:2] == ["['001', '002']", "30"], (
        from_code.stderr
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
        config={**CONFIG, "metric": "mae"},
    )
    want = scoring.predict_csv(session, tmp_path / "new.csv", tmp_path / "want.csv")

    out = export_recipe(session, output=tmp_path / "recipe.py")
    run = _run(out["recipe"], "--train", tmp_path / "train.csv", tmp_path / "new.csv")

    assert run.returncode == 0, run.stderr
    pd.testing.assert_frame_equal(
        pd.read_csv(_predictions(tmp_path)), pd.read_csv(want["predictions"])
    )
    assert "{'random_state': 0, 'output_type': 'median'}" in (
        Path(out["recipe"]).read_text()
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
    assert (
        f'# requires-python = "=={sys.version_info[0]}.{sys.version_info[1]}.*"' in text
    )
    assert "class TenureYears(BaseEstimator, TransformerMixin):" in text
    assert "uvx marimo edit --sandbox recipe.py" in text
    assert "evaluate(" not in text
    # The chart of the session's experiments: a ring on each of the recipe's two.
    assert text.count("<svg ") == 1 and text.count('r="11"') == 2
    assert "this recipe 0.9100" in text
    assert f"\n    EXPORTED = {{'001_baseline': 1.0, '{SCRIPTED}': 3.0}}\n" in text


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


def test__export__folder_and_absolute__named_by_the_exporter_with_full_paths(
    churn: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    sid = json.loads((churn / "session.json").read_text())["session_id"]
    (tmp_path / "out").mkdir()

    out = export_recipe(churn, output=tmp_path / "out", absolute=True)

    recipe = (tmp_path / "out" / f"af_recipe_{sid}_001.py").resolve()
    assert out["recipe"] == str(recipe) and recipe.is_file()
    assert out["open"] == f"uvx marimo edit --sandbox {recipe}"
    assert out["command"] == (
        f"uv run {recipe} --train {_train_csv(churn).resolve()} new_rows.csv"
    )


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
    not_final = "not the session's final model: experiment `"
    assert not_final in Path(chosen["recipe"]).read_text()
    assert not_final not in Path(final_one["recipe"]).read_text()


def test__export__script_changed_since_the_run__refused(
    blend: Path, tmp_path: Path
) -> None:
    script = find_session_dir(blend / "work") / SCRIPTED / "train.py"
    script.write_text(script.read_text().replace("MONTHS = 12", "MONTHS = 10"))

    with pytest.raises(ValueError, match=f"{SCRIPTED}'s script no longer builds"):
        export_recipe(blend, output=tmp_path / "recipe.py")

    assert not (tmp_path / "recipe.py").exists()


@pytest.mark.parametrize(
    ("file", "change", "what"),
    [
        (
            "session.json",
            lambda meta: meta["data"].update(tables={"orders": "orders.csv"}),
            "with lookup tables",
        ),
        (
            "session.json",
            lambda meta: meta["data"].update(test_set="test.csv"),
            "with a fixed test set",
        ),
        (
            FINAL_MODEL_FILE,
            lambda final: final.update(postprocess={"name": "threshold", "state": 0.4}),
            "with a post-processing step",
        ),
        (
            "session.json",
            lambda meta: meta.update(
                tabpfn=settings.parse("http://gpu:8080").to_dict()
            ),
            "on your own TabPFN endpoint",
        ),
    ],
)
def test__export__session_a_recipe_cannot_reproduce__refused_and_points_to_predict(
    churn: Path, tmp_path: Path, file: str, change: Callable[[dict], None], what: str
) -> None:
    session = tmp_path / "session"
    _copy(churn, session)
    (path,) = [p for p in session.rglob(file) if p.parent.name != "home"]
    _edit(path, change)

    with pytest.raises(ValueError, match=f"a session {what} yet: predict with"):
        export_recipe(session, output=tmp_path / "recipe.py")

    assert not (tmp_path / "recipe.py").exists()


def test__export__session_saved_with_other_versions__refused(
    churn: Path, tmp_path: Path
) -> None:
    session = tmp_path / "session"
    _copy(churn, session)
    _edit(
        session / sessions.MODEL_VERSIONS,
        lambda versions: versions.update({"tabpfn-client": "0.0.1"}),
    )

    with pytest.raises(ValueError, match="was saved with tabpfn-client 0.0.1"):
        export_recipe(session, output=tmp_path / "recipe.py")


def test__export__session_without_recorded_versions__refused_with_the_reason(
    churn: Path, tmp_path: Path
) -> None:
    session = tmp_path / "session"
    _copy(churn, session)
    (session / sessions.MODEL_VERSIONS).unlink()

    with pytest.raises(ValueError, match="did not record the versions"):
        export_recipe(session, output=tmp_path / "recipe.py")


def test__export__autofit_installed_from_git__recipe_installs_that_commit(
    churn: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    origin = {
        "url": "https://github.com/someone/autofit",
        "vcs_info": {"vcs": "git", "commit_id": "0123abc"},
        "subdirectory": "plugins/autofit",
    }
    monkeypatch.setattr(recipes, "_install_origin", lambda: origin)

    out = export_recipe(churn, output=tmp_path / "recipe.py")

    assert "warning" not in out
    assert (
        '#     "autofit @ git+https://github.com/someone/autofit@0123abc'
        '#subdirectory=plugins/autofit",\n'
    ) in Path(out["recipe"]).read_text()


def test__export__autofit_of_a_claude_code_plugin__recipe_installs_its_commit(
    churn: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plugins = tmp_path / "claude" / "plugins"
    plugin = plugins / "cache" / "priorlabs" / "autofit" / "0.1.3"
    plugin.mkdir(parents=True)
    listed = {
        "autofit@priorlabs": [{"installPath": str(plugin), "gitCommitSha": "fed987"}]
    }
    (plugins / "installed_plugins.json").write_text(json.dumps({"plugins": listed}))
    source = {"source": "git", "url": "https://github.com/PriorLabs/autofit.git"}
    (plugins / "known_marketplaces.json").write_text(
        json.dumps({"priorlabs": {"source": source}})
    )
    origin = {"url": plugin.as_uri(), "dir_info": {"editable": False}}
    monkeypatch.setattr(recipes, "_install_origin", lambda: origin)

    out = export_recipe(churn, output=tmp_path / "recipe.py")

    assert "warning" not in out
    assert (
        '#     "autofit @ git+https://github.com/PriorLabs/autofit.git@fed987'
        '#subdirectory=plugins/autofit",\n'
    ) in Path(out["recipe"]).read_text()


def test__export__autofit_from_a_checkout__release_tag_and_a_warning(
    churn: Path, tmp_path: Path
) -> None:
    out = control.export(
        churn.name, output=tmp_path / "recipe.py", session_root=churn.parent
    )

    release = f"v{recipes.metadata.version('autofit')}"
    assert f"autofit@{release}#subdirectory" in Path(out["recipe"]).read_text()
    assert f"installs the release {release}" in out["warning"]
    assert out["text"].endswith(out["warning"])


def test__export__file_there_with_other_content__kept_unless_forced(
    churn: Path, tmp_path: Path
) -> None:
    recipe = Path(export_recipe(churn, output=tmp_path / "recipe.py")["recipe"])
    written = recipe.read_text()
    recipe.write_text(written + "# my change\n")

    with pytest.raises(recipes.RecipeExists, match=r"other content \(.*\)$"):
        export_recipe(churn, output=recipe)
    assert recipe.read_text() == written + "# my change\n"

    export_recipe(churn, output=recipe, force=True)
    assert recipe.read_text() == written


def test__recipe__no_token_variable__uses_the_sign_in_or_stops(
    churn: Path, tmp_path: Path
) -> None:
    out = export_recipe(churn, output=tmp_path / "recipe.py")
    new = churn_csv(tmp_path / "new.csv", n=5)
    sign_in = tmp_path / "login_token"
    env = {k: v for k, v in os.environ.items() if k != "TABPFN_TOKEN"}
    env["AUTOFIT_LOGIN_TOKEN_FILE"] = str(sign_in)

    without = _run(out["recipe"], "--train", _train_csv(churn), new, env=env)
    sign_in.write_text("a-saved-sign-in")
    signed_in = _run(out["recipe"], "--train", _train_csv(churn), new, env=env)

    assert without.returncode == 1
    assert "No TabPFN API key: set TABPFN_TOKEN, or run `autofit login`." in (
        without.stderr
    )
    assert signed_in.returncode == 0, signed_in.stderr


def test__recipe__autofit_set_to_an_own_endpoint__stops_before_it_reads_any_data(
    churn: Path, tmp_path: Path
) -> None:
    export_recipe(churn, output=tmp_path / "recipe.py")
    env = {**os.environ, settings.URL_VARIABLE: "http://gpu-box:8080"}

    run = _run(tmp_path / "recipe.py", "--train", "no.csv", "none.csv", env=env)
    from_code = subprocess.run(
        [sys.executable, "-c", "from recipe import build_model; build_model()"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env=env,
    )

    assert run.returncode == 1
    assert run.stderr.strip().startswith(
        "This machine's Autofit is set to your own TabPFN endpoint. A recipe fits "
        "through the Prior Labs TabPFN API, so it does not run here."
    )
    assert from_code.returncode == 1
    assert "RuntimeError: This machine's Autofit is set to your own" in from_code.stderr


def test__export__target_with_a_quote_and_a_percent__recipe_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = 'left "early" 100%'
    rows = pd.read_csv(churn_csv(tmp_path / "train.csv", n=300))
    rows.rename(columns={"churn": target}).to_csv(tmp_path / "train.csv", index=False)
    session = fit_session(
        tmp_path, monkeypatch, csv=tmp_path / "train.csv", target=target
    )
    out = export_recipe(session, output=tmp_path / "recipe.py")

    usage = _run(out["recipe"], "--help")
    run = _run(out["recipe"], "--train", tmp_path / "train.csv", tmp_path / "train.csv")

    assert usage.returncode == 0, usage.stderr
    assert f"with the {target} column" in " ".join(usage.stdout.split())
    assert run.returncode == 0, run.stderr
    assert target not in pd.read_csv(_predictions_of(tmp_path, "train")).columns


def test__export__final_model_of_one_experiment_chosen_twice__named_the_final_model(
    churn: Path, tmp_path: Path
) -> None:
    session = tmp_path / "session"
    _copy(churn, session)
    (final,) = session.rglob(FINAL_MODEL_FILE)
    _edit(final, lambda content: content.update(weights={"001_baseline": 2.0}))

    out = export_recipe(session, "1", tmp_path / "recipe.py")

    assert (
        out["exported"] == "The session's final model: experiment 001_baseline alone."
    )


def _double(X: pd.DataFrame) -> pd.DataFrame:
    return X * 2


def _triple(X: pd.DataFrame) -> pd.DataFrame:
    return X * 3


class _NeedsRows(BaseEstimator, TransformerMixin):
    """A step that cannot be fitted on fewer than `rows` rows."""

    def __init__(self, rows: int = 5) -> None:
        self.rows = rows

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> _NeedsRows:
        if len(X) < self.rows:
            raise ValueError(f"needs {self.rows} rows, got {len(X)}")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X * 2


@pytest.mark.parametrize(("needs", "fits"), [(5, True), (50, False)])
def test__same__first_rows_cannot_be_fitted_alone__compared_on_all_rows(
    monkeypatch: pytest.MonkeyPatch, needs: int, fits: bool
) -> None:
    monkeypatch.setattr(recipes, "_ROWWISE_CHECK_ROWS", 3)
    X = pd.DataFrame({"a": np.arange(8.0)})
    y = pd.Series([0, 1] * 4)
    model = autofit.core.get_model("tabpfn")
    built, saved = (
        Pipeline([("features", _NeedsRows(needs)), ("model", clone(model))])
        for _ in range(2)
    )

    if fits:
        assert recipes._same(built, saved, X, y)
    else:
        with pytest.raises(ValueError, match="needs 50 rows, got 8"):
            recipes._same(built, saved, X, y)


@pytest.mark.parametrize(
    ("step", "other", "same"),
    [
        (FunctionTransformer(_double), FunctionTransformer(_double), True),
        (FunctionTransformer(_double), FunctionTransformer(_triple), False),
        ("passthrough", "passthrough", True),
        ("passthrough", FunctionTransformer(_double), False),
        (OneHotEncoder(), OneHotEncoder(), True),
    ],
    ids=["function", "other function", "passthrough", "step gone", "sparse features"],
)
def test__same__steps_without_comparable_settings__compared_by_what_they_do(
    step: object, other: object, same: bool
) -> None:
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [0.0, 1.0, 0.0, 1.0]})
    y = pd.Series([0, 1, 0, 1])
    model = autofit.core.get_model("tabpfn")
    built, saved = (
        Pipeline([("features", s), ("model", clone(model))]) for s in (step, other)
    )

    assert recipes._same(built, saved, X, y) is same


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


@pytest.mark.parametrize("experiment", [None, SCRIPTED])
def test__export__check__recipe_run_and_compared_with_the_sessions_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, experiment: str | None
) -> None:
    session = fit_session(tmp_path, monkeypatch)
    _add_scripted_experiment(session, monkeypatch)
    _edit(
        next(session.rglob(FINAL_MODEL_FILE)),
        lambda final: final.update(weights=None, score=None),
    )
    monkeypatch.setattr(recipes, "_RUN_RECIPE", (sys.executable,))

    out = control.export(
        session.name,
        experiment=experiment,
        output=tmp_path / "recipe.py",
        check=True,
        session_root=session.parent,
    )

    assert out["check"]["rows"] == 200
    # A prediction written to a CSV and read back can differ in its last digit.
    assert out["check"]["largest_difference"] < 1e-12
    against = f"experiment {SCRIPTED}" if experiment else "final model"
    assert (
        f"\n\nChecked: on 200 training rows the recipe predicts as the session's "
        f"{against} does (largest difference "
    ) in out["text"]


def test__export__check__recipe_that_predicts_otherwise__an_error_that_names_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = fit_session(tmp_path, monkeypatch)
    monkeypatch.setattr(recipes, "_RUN_RECIPE", (sys.executable,))
    recipe = Path(export_recipe(session, output=tmp_path / "recipe.py")["recipe"])
    wrong = recipe.read_text().replace(
        "return total / sum(self.weights)", "return total * 0 + 0.5"
    )
    assert wrong != recipe.read_text()
    recipe.write_text(wrong)

    with pytest.raises(
        ValueError, match="does not predict as the session's final model does"
    ):
        recipes.check_recipe(session, recipe)


@pytest.mark.parametrize(
    ("was", "now", "found"),
    [
        (
            "return total / sum(self.weights)",
            'return total * float("nan")',
            "it wrote no prediction for 200 of 200 training rows",
        ),
        (
            "pd.concat([new[kept], out], axis=1).to_csv(",
            "pd.concat([new[kept], out], axis=1).head(5).to_csv(",
            "it wrote 5 predictions for 200 training rows",
        ),
    ],
    ids=["blank predictions", "too few rows"],
)
def test__check__recipe_that_leaves_predictions_out__an_error_not_an_agreement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, was: str, now: str, found: str
) -> None:
    session = fit_session(tmp_path, monkeypatch)
    monkeypatch.setattr(recipes, "_RUN_RECIPE", (sys.executable,))
    recipe = Path(export_recipe(session, output=tmp_path / "recipe.py")["recipe"])
    assert was in recipe.read_text()
    recipe.write_text(recipe.read_text().replace(was, now))

    with pytest.raises(ValueError, match=found):
        recipes.check_recipe(session, recipe)


@pytest.mark.parametrize(
    "recorded", [True, False], ids=["with EXPORTED", "exported before EXPORTED"]
)
def test__check__blend_of_an_earlier_final_model__named_as_that_not_as_wrong(
    blend: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorded: bool
) -> None:
    recipe = Path(export_recipe(blend, output=tmp_path / "recipe.py")["recipe"])
    if not recorded:
        lines = recipe.read_text().splitlines(keepends=True)
        kept = [line for line in lines if not line.startswith("    EXPORTED = ")]
        assert len(kept) == len(lines) - 1
        recipe.write_text("".join(kept))
    monkeypatch.setattr(recipes, "_RUN_RECIPE", ("recipe-must-not-run",))

    # The blend the recipe holds is the final model: the check goes on to run it.
    with pytest.raises(FileNotFoundError, match="recipe-must-not-run"):
        recipes.check_recipe(blend, recipe)

    _edit(
        next(blend.rglob(FINAL_MODEL_FILE)),
        lambda final: final.update(weights={"001_baseline": 1.0, SCRIPTED: 1.0}),
    )
    with pytest.raises(ValueError) as stopped:
        recipes.check_recipe(blend, recipe)

    assert "holds an earlier final model of session" in str(stopped.value)
    assert f"(001_baseline (weight 1), {SCRIPTED} (weight 3))" in str(stopped.value)
    assert f"now 001_baseline (weight 1), {SCRIPTED} (weight 1)" in str(stopped.value)


def test__check__blend_with_a_weight_edited_by_hand__run_not_named_an_earlier_model(
    blend: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe = Path(export_recipe(blend, output=tmp_path / "recipe.py")["recipe"])
    was, now = f"(member_{SCRIPTED}, 3.0, ", f"(member_{SCRIPTED}, 1.0, "
    assert was in recipe.read_text()
    recipe.write_text(recipe.read_text().replace(was, now))
    monkeypatch.setattr(recipes, "_RUN_RECIPE", ("recipe-must-not-run",))

    # The blend the recipe was exported as is the final model: the check goes on
    # to run the recipe.
    with pytest.raises(FileNotFoundError, match="recipe-must-not-run"):
        recipes.check_recipe(blend, recipe)


def test__check__autofit_set_to_an_own_endpoint__stops_before_the_recipe_runs(
    churn: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe = export_recipe(churn, output=tmp_path / "recipe.py")["recipe"]
    monkeypatch.setattr(recipes, "_RUN_RECIPE", ("recipe-must-not-run",))
    monkeypatch.setenv(settings.URL_VARIABLE, "http://gpu-box:8080")

    with pytest.raises(ValueError, match="so it cannot be checked here"):
        recipes.check_recipe(churn, recipe)


def test__check__recipe_edited_and_renamed__checked_against_its_own_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = fit_session(tmp_path, monkeypatch)
    _add_scripted_experiment(session, monkeypatch)
    monkeypatch.setattr(recipes, "_RUN_RECIPE", (sys.executable,))
    exported = Path(export_recipe(session, SCRIPTED, tmp_path / "recipe.py")["recipe"])
    mine = tmp_path / "mine.py"
    mine.write_text(exported.read_text() + "# my note\n")

    out = control.check(mine, session_root=session.parent)

    assert out["session_id"] == session.name and out["rows"] == 200
    assert out["largest_difference"] < 1e-12
    assert out["text"].startswith("Checked: on 200 training rows the recipe predicts")


def test__check__file_that_is_no_recipe__an_error_that_says_so(tmp_path: Path) -> None:
    script = tmp_path / "script.py"
    script.write_text("print('hello')\n")

    with pytest.raises(ValueError, match="is not a recipe that `autofit export` wrote"):
        control.check(script)
