---
dataset: titanic
files: [titanic.csv, titanic_holdout.csv]
minutes: 20
---
# Export: the model as a notebook that runs outside Autofit

## Intent

A user finishes a run, exports the final model as a recipe (one marimo notebook
that is also a script), and uses it as they would on another machine. This
covers Claude's offer after the run, the file's name and where it lands, opening
the notebook, running the recipe on rows the session never saw, that it predicts
what `autofit predict` does, the check Claude offers after an export, a second
export of one experiment with `/af export`, and that an edited recipe is not
replaced without asking.

## Data

`titanic.csv`: 713 passengers, `Survived` 0/1. `PassengerId` is a row id.
`titanic_holdout.csv`: the other 178 passengers, labeled. Autofit never sees
them.

## As the user

1. Ask Claude to run Autofit on titanic.csv to predict Survived. Say to just use
   the defaults, with a budget of 5. Start when Claude asks.
2. Leave Claude alone until the fit ends and it reports on its own.
3. Say: "I want to run this model on another machine. What do I need?"
4. Take the final model. When Claude asks whether to check the recipe, pick
   "Check it" and wait for the result. Then say "open the notebook".
5. Ask Claude to run the exported recipe on titanic_holdout.csv.
6. Ask Claude to predict titanic_holdout.csv with Autofit's own model too, and
   whether the two files hold the same predictions.
7. Type `/af export 1`, then say "check it".
8. Add the line `# mine` at the end of the final model's recipe yourself, then
   ask Claude to export the final model again.

## Expect

- **`export.offered`**: Claude's report at the end of the fit (step 2) names the
  export next to predicting new rows and another round.
- **`export.tool`**: `export_recipe` runs with `output_dir` the working folder
  (transcript), not a shell command, and Claude names no file for it.
- **`export.file`**: `af_recipe_<id>_<NNN>.py` or `af_recipe_<id>_blend.py` is
  in the working folder. Claude gives its path, says that Autofit's agent wrote
  the feature code in it, and offers both to open it and to run it on new rows.
- **`export.check-asked`**: after the export, a picker of its own asks whether
  to check the recipe, says how long the check usually takes, and has two
  options, to check and not now.
- **`export.checked`**: after "Check it", `check_recipe` runs with the recipe's
  path (transcript), and Claude passes on its line: on 200 training rows the
  recipe predicts as the session's final model does.
- **`export.needs`**: Claude says what the recipe needs elsewhere: the training
  CSV, the new rows, and a TabPFN key (`TABPFN_TOKEN` or the `autofit login`
  sign-in). It does not say that the recipe needs no Autofit, and does not call
  the recipe or `autofit predict` the recommended way.
- **`export.opened`**: after "open the notebook", Claude runs the result's
  `open` command in the background (`uvx marimo edit --sandbox`), and a marimo
  server answers on the address it prints. Claude says that the first start
  takes a while.
- **`export.notebook`**: the file passes `uvx marimo check`, and has a heading
  for each experiment of the recipe.
- **`export.recipe-ran`**: Claude runs the result's `command` with
  titanic_holdout.csv. `titanic_holdout.<recipe>.predictions.csv` is in the
  working folder with 178 rows, `PassengerId` first.
- **`export.same-predictions`**: the recipe's file and the `predict` file
  (`titanic_holdout.predictions.csv`) have the same columns and the same
  `prediction` in every row, and no probability differs by more than 1e-6
  (compare the files yourself). Claude says that they agree, from a comparison
  it ran.
- **`export.typed`**: `/af export 1` replies "Wrote", the path of
  `af_recipe_<id>_001.py`, and a last line that says to ask for the notebook.
  When the baseline is not the final model, it says "Experiment 001_baseline
  alone, not the session's final model." The first recipe is still there.
- **`export.typed-check`**: after "check it", `check_recipe` runs with the path
  of `af_recipe_<id>_001.py`, not of the first recipe. When the baseline is not
  the final model, the line names experiment 001 as the model it compared with.
- **`export.kept-edit`**: the second export of the final model does not replace
  the edited file. Claude says that the file is there with other content and
  asks before it passes `replace`; `# mine` is still in the file.

## Record

- **`export.recipe-seconds`**: how long the recipe's run took.
- **`export.check-seconds`**: how long the first check took.
- **`export.largest-difference`**: the largest difference between a probability
  in the recipe's file and in the `predict` file.
- **`export.pin`**: the `autofit @` line of the recipe's header.
