---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# How an experiment runs: from one call to a grid of runs

`drevalpy.experiment` evaluates several models on all folds of one split mode, optionally with
stress tests, and returns every run as one `ExperimentResult`. It owns little of the work
itself. It checks its arguments, splits the dataset once, builds the stress-test variants, and
then loads or fits one run per model, fold and variant, in an order that lets each stress-test
run reuse the hyperparameters of its original run. This page follows that orchestration on a
small synthetic dataset.

What one run does inside (preparing the fold, tuning, the final fit, scoring and saving) is the
subject of {doc}`results_flow`. Why the split modes and baselines exist is the subject of
{doc}`evaluation_design`, and how the fold's scopes are used during tuning is the subject of
{doc}`training_lifecycle`.

## The trajectory at a glance

```text
drevalpy.experiment(models, dataset, split_mode, ...)
  │  1. check the arguments: names, n_jobs, split mode, on_error, randomization modes
  │     resolve the models and then the dataset
  │  2. with output_dir: RunStore.open(settings): start, resume, or refuse the directory
  │  3. split(dataset, split_mode, ...) once: the same folds for every model
  │  4. fold groups: [fold, *robustness(fold, robustness_repeats)] for each fold
  ▼
for each model
  │  randomization(model, dataset, modes): the randomized datasets of this model's views
  ▼
  for each fold group
     │  original run: original fold × original dataset, tuned with `tuning`
     │  stress-test runs: every other fold × dataset pair, fitted with the original run's
     │                    best hyperparameters and no tuning
     │  each run: loaded from the store when saved, else fitted with fit(...) and saved
  ▼
store.finish(failures) ──► ExperimentResult(runs, failures)
```

## Step 1: Checks before any data is read

The first part of `experiment` rejects arguments it cannot run with, before it loads a
dataset that may be large or have to be downloaded. It looks up `on_error` and every
randomization mode in their enums (`OnError`, `RandomizationMode`), so a typo raises a
`ValueError`. It resolves each model, a model spec or a zoo name,
and rejects two models with the same name, an unusable `n_jobs`, and a model the split mode
cannot score. A single-drug model, for example, has no prediction for the unseen drugs of LDO.
Only then does it load or concatenate the dataset.

```{code-cell} ipython3
import drevalpy
from drevalpy import ModelSpec, Tuning
from drevalpy.errors import InvalidInputError

dataset = drevalpy.synthetic()

rejected = [
    {"models": ["Ridge", "Ridge"], "split_mode": "LPO"},
    {"models": ["SingleDrugElasticNet"], "split_mode": "LDO"},
    {"models": ["Ridge"], "split_mode": "LPO", "randomization_modes": ["SVXX"]},
]
for arguments in rejected:
    try:
        drevalpy.experiment(dataset="not-loaded-yet", **arguments)
    except (InvalidInputError, ValueError) as error:
        print(f"{type(error).__name__}: {str(error).split(';')[0]}")
```

The dataset argument above is a name that does not exist. None of the three calls gets far
enough to look it up.

## Step 2: One split for every model

`experiment` splits the dataset once, with the root `seed` as the random state, and every model
trains and is scored on the same folds. Scores of different models on a fold are therefore
scores on the same test pairs, which is what lets a report compare them fold by fold and
normalize them against a baseline. The fold records how it was made, including the measure
it was split on.

```{code-cell} ipython3
folds = drevalpy.split(dataset, "LSO", n_splits=2, random_state=42)

print(len(folds), "folds")
print({key: folds[0].metadata[key] for key in ("split_mode", "fold_index", "random_state", "measure")})
```

## Step 3: The stress-test variants

A stress test changes the data a model sees and keeps everything else, so that the change in
score can be put down to the change in data. There are two kinds, and they vary different
things.

A **robustness test** varies the fold. `robustness(fold, n)` returns `n` copies of a fold with
the same training, validation and test pairs, each with its pairs in another order and its
`robustness_repeat` in the metadata. The repeat index is part of the run's identity and so of
its derived seed, which changes the model's own randomness and the early-stopping holdout as
well. `experiment` puts each original fold first in its **fold group**, followed by its copies.

```{code-cell} ipython3
copies = drevalpy.robustness(folds[0], 2)

print([copy.metadata["robustness_repeat"] for copy in copies])
print("same test pairs:", all((copy.test.mask == folds[0].test.mask).all() for copy in copies))
```

A **randomization test** varies the dataset. `randomization(model, dataset, modes)` returns
one copy of the dataset per test, with a view permuted (or replaced, depending on
`randomization_type`) and `randomization = (mode, view)` set. Which tests exist depends on
the views the model reads, so `experiment` builds them per model. `NaiveMeanEffectsPredictor`
reads no view, so it has no randomization test at all. A mode that has nothing to randomize for a model,
such as `SVCC` with a single sample view, is skipped with a warning.

```{code-cell} ipython3
:tags: [remove-stderr]

for name in ("ElasticNet", "NaiveMeanEffectsPredictor"):
    randomized = drevalpy.randomization(ModelSpec.from_name(name), dataset, ["SVRC", "SVCC"])
    print(name, [copy.randomization for copy in randomized])
```

The seed of each randomization test is derived from the root `seed`, the randomization type,
the mode and the view, so the same experiment permutes the same way every time, and each test
has its own seed.

## Step 4: The grid of runs, and why the original run comes first

For each model, `experiment` walks the fold groups. In each group the first pair, the original
fold with the original dataset, is the **original run**. It is the only run that is tuned, with
the `tuning` of the experiment. Every other pair of the group is a stress-test run: the original
dataset on a robustness copy, or a randomized dataset on the original fold or on a copy. Each
is fitted with the best hyperparameters of the original run and with tuning off.

This is what makes a stress test measure the data and nothing else. If a stress-test run were
tuned again, a changed score could come from the data or from a different configuration that
the search happened to find. Reusing the original run's values removes the second explanation.
It is also why the order matters: the original run must have finished before its stress-test
runs start. When it failed, its stress-test runs are recorded as failures instead of being
fitted (Step 5).

The model count, the fold count, the number of repeats and the randomization tests of each
model multiply. Below, `ElasticNet` has 2 folds × (1 + 1 repeat) × (1 + 1 randomization test) =
8 runs, of which 2 are tuned. The baseline has no randomization test, so it has 4 runs.

```{code-cell} ipython3
:tags: [remove-stderr]

import pandas as pd

result = drevalpy.experiment(
    ["NaiveMeanEffectsPredictor", "ElasticNet"],
    dataset,
    "LSO",
    n_splits=2,
    tuning=Tuning(n_trials=2),
    randomization_modes=["SVRC"],
    robustness_repeats=1,
)

rows = [
    {
        "model": model.model_name,
        "fold": run.fold_index,
        "repeat": run.robustness_repeat,
        "randomization": run.randomization,
        "alpha": run.best_hyperparameters.get("predictor.elasticNet.alpha"),
    }
    for model in result.models
    for run in model.runs
]
pd.DataFrame(rows)
```

Within a fold, every `ElasticNet` run has the alpha that the tuned original run found, and the
two folds found different ones. The summary table compares models on their original runs only.
The stress-test runs are kept on the result for the plots that compare them with their originals.

```{code-cell} ipython3
result.summary_table()[["RMSE", "Pearson"]]
```

## Step 5: What happens when a run fails

A run can fail for reasons that say nothing about the others: a model that predicts NaN for
too many test pairs, a featurizer that cannot handle a fold's samples, a tuning budget in which
every trial raised. With the default `on_error=OnError.RECORD`, `experiment` catches the error,
logs a warning and stores a `RunFailure` with the run's identity and the error, then goes on
with the next run. With `OnError.RAISE` it re-raises the first error instead, which is the
setting for debugging a model. A `KeyboardInterrupt` always stops the experiment.

Three kinds of failure follow from the structure of Steps 3 and 4:

- A run that raises is one failure.
- A stress-test run whose original run failed is not fitted. It is recorded as an
  `OriginalRunFailedError`, because it has no hyperparameters to reuse.
- A randomization that cannot be built for a model is recorded as a failure on every fold of
  that model, original folds and copies alike, and its runs on the original dataset still run.

The failures are on `result.failures` next to the runs. Only an experiment in which every run
failed raises, with `ExperimentFailedError`, because there is no result to return. This
experiment had no failure:

```{code-cell} ipython3
result.failures
```

## Step 6: Saving as it goes, and resuming

With an `output_dir`, `experiment` opens a `RunStore` on it before it splits. The store writes
`metadata.json` with the **settings** of the experiment: every argument that can change a
result. These are the models with their configurations and hyperparameters, the dataset's
name and measure, the split settings, the curve-quality rule, the response transformation, the
stress-test settings, the tuning and the seed. Each
run is saved as soon as it finishes, and before a run is fitted, the store is asked whether it
already holds it. A killed experiment therefore resumes where it stopped when it is called again
with the same settings. A saved original run hands its best hyperparameters to its stress-test
runs just as a freshly fitted one does.

The settings leave out what cannot change a result, such as `n_jobs`, `wandb_project` and
`on_error`, and identify the dataset by its name and measure only, not by its content. Settings
that differ from the recorded ones are refused unless `overwrite=True` deletes the old
experiment, so a directory never mixes runs made with different settings. Failures are written
only at the end, so a resumed experiment retries them. {doc}`results_flow` describes how each
run file is written safely.

```{code-cell} ipython3
:tags: [remove-stderr]

import json
import tempfile

from upath import UPath

from drevalpy.errors import OutputDirectoryConflictError

with tempfile.TemporaryDirectory() as directory:
    output_dir = UPath(directory) / "results"
    settings = {"n_splits": 2, "tuning": None, "output_dir": str(output_dir)}
    drevalpy.experiment(["NaiveMeanEffectsPredictor"], dataset, "LSO", **settings)
    drevalpy.experiment(["NaiveMeanEffectsPredictor"], dataset, "LSO", **settings)  # loads both runs

    print(sorted(json.loads((output_dir / "metadata.json").read_text(encoding="utf-8"))["settings"]))
    print(sorted(path.name for path in (output_dir / "NaiveMeanEffectsPredictor").iterdir()))
    try:
        drevalpy.experiment(["NaiveMeanEffectsPredictor"], dataset, "LSO", seed=7, **settings)
    except OutputDirectoryConflictError:
        print("Refused: the directory holds an experiment with another seed")
```

## What comes back

`experiment` returns an `ExperimentResult` with every run that finished, grouped by model, and
the recorded failures. The same object comes back from `ExperimentResult.load` on the output
directory, so a saved experiment can be scored, normalized and reported later without fitting
anything. How the results are aggregated, normalized against `NaiveMeanEffectsPredictor` and
turned into a report is the second half of {doc}`results_flow`.
