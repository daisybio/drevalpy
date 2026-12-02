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

# How an experiment runs: the pipeline, step by step

`drevalpy.experiment` evaluates several models on all folds of one split mode, optionally with
stress tests, and returns every run as one `ExperimentResult`. Its body is the pipeline you
would run as separate jobs on a cluster, in one process: each step is a public function with a
command of the same name, and the steps pass their results to the next as values where the
commands pass them as files. This page walks through the steps in the order `experiment` runs
them, on a small synthetic dataset, and shows for each the Python call and the command.

What one run does inside (preparing the fold, tuning, the final fit, scoring and saving) is the
subject of {doc}`results_flow`. Why the split modes and baselines exist is the subject of
{doc}`evaluation_design`, and how the fold's scopes are used during tuning is the subject of
{doc}`training_lifecycle`. The recipe for running the steps as separate jobs is
{doc}`/how-to/run_folds_in_parallel`.

## The steps and the files between them

```text
              curation curate ─► dataset.h5mu ◄─ load / synthetic / concat
                                     │
             describe ──► models.tsv (routes CPU/GPU jobs; not part of experiment)
                                     │
                      split ──► folds/fold_k.npz
                                     │
          robustness ──► rob/fold_k_repeat_r.npz
          randomization (per model) ──► rand/<mode>__<view>.h5mu
                                     │
  run MODEL dataset fold_k          ──► runs/MODEL_k.npz      (tuned: original run)
  run MODEL <variant> --original runs/MODEL_k.npz ──► runs/... (stress tests, not tuned)
                                     │
                aggregate runs/*.npz ──► experiment/
                                     │
                      report experiment/ ──► report/ (HTML)

  experiment = everything between dataset.h5mu and experiment/, in one process
```

The body of `experiment` calls `split`, `robustness`, then for each model `randomization`, `run`
for each original run, `run(..., original=...)` for each stress-test run, and `aggregate`. A
pipeline job runs one of those calls, so a pipeline and an experiment run the same functions and
give the same runs. `tests/test_entry_points.py` checks this on the synthetic dataset, with
tuning, for the Python calls and for the commands.

What `experiment` adds on top is what only one process needs: it checks its arguments before
loading any data, runs the steps in an order that works, resumes from saved runs, and records
failures instead of stopping. The last three sections describe those.

## Step 1: The dataset

Every step reads the dataset: a registered name (`drevalpy.load`), the simulated data
(`drevalpy.synthetic`), several datasets joined (`drevalpy.concat`) or the output of curation.
The commands write it to a `.h5mu` file that the other commands take in place of a name:

```text
drevalpy synthetic -o toy.h5mu
```

Before it loads anything, `experiment` rejects arguments it cannot run with, so that a typo
does not cost the time of a large download. It looks up `on_error` and every randomization mode
in their enums (`OnError`, `RandomizationMode`), so a typo raises a `ValueError`. It resolves
each model, a model spec or a zoo name, and rejects two models with the same name, an unusable
`n_jobs`, and a model the split mode cannot score. A single-drug model, for example, has no
prediction for the unseen drugs of LDO.

```{code-cell} ipython3
import tempfile

import drevalpy
from drevalpy import ModelSpec, Tuning
from upath import UPath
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

## Step 2: Split

`split` makes the folds once, with the root `seed` as the random state, and every model trains
and is scored on the same folds. Scores of different models on a fold are therefore scores on
the same test pairs, which is what lets a report compare them fold by fold and normalize them
against a baseline. The fold records how it was made, including the measure it was split on.

```{code-cell} ipython3
folds = drevalpy.split(dataset, "LSO", n_splits=2, seed=42)

print(len(folds), "folds")
fold = folds[0]
print((fold.split_mode, fold.fold_index, fold.random_state, fold.measure))
```

The command writes one file per fold, and every later command that takes a fold reads one of them:

```text
drevalpy split toy.h5mu LSO -n 2 -o folds        # writes folds/fold_0.npz and folds/fold_1.npz
```

## Step 3: Robustness

A stress test changes the data a model sees and keeps everything else, so that the change in
score can be put down to the change in data. There are two kinds, and they vary different
things. A **robustness test** varies the fold. `robustness(fold, n)` returns `n` copies of a fold
with the same training, validation and test pairs, each with its pairs in another order and its
`robustness_repeat` set. The repeat index is part of the run's identity and so of
its derived seed, which changes the model's own randomness and the early-stopping holdout as
well. `experiment` puts each original fold first in its **fold group**, followed by its copies.

```{code-cell} ipython3
copies = drevalpy.robustness(folds[0], 2)

print([copy.robustness_repeat for copy in copies])
print("same test pairs:", all((copy.test.mask == folds[0].test.mask).all() for copy in copies))
```

The command takes one fold file and writes one file per copy:

```text
drevalpy robustness folds/fold_0.npz 2 -o rob    # writes rob/fold_0_repeat_0.npz and rob/fold_0_repeat_1.npz
```

## Step 4: Randomization

A **randomization test** varies the dataset. `randomization(model, dataset, modes)` returns one
copy of the dataset per test, with a view permuted (or replaced, depending on
`randomization_type`) and its `randomization` set: the mode, the view, the type, the replaced views and the seeds. Which tests exist depends on the
views the model reads, so the datasets are built per model. `NaiveMeanEffectsPredictor` reads no
view, so it has no randomization test at all. A mode that has nothing to randomize for a model,
such as `SVCC` with a single sample view, is skipped with a warning.

```{code-cell} ipython3
:tags: [remove-stderr]

for name in ("ElasticNet", "NaiveMeanEffectsPredictor"):
    randomized = drevalpy.randomization(ModelSpec.from_name(name), dataset, ["SVRC", "SVCC"])
    print(name, [copy.randomization.label for copy in randomized])
```

The seed of each randomization test is derived from the root `seed`, the randomization type,
the mode and the view, so the same experiment permutes the same way every time, and each test
has its own seed. The command writes one dataset file per test:

```text
drevalpy randomization ElasticNet toy.h5mu SVRC -o rand    # writes rand/SVRC__<view>.h5mu
```

## Step 5: The original runs

`run(model, dataset, fold)` trains one model on one fold and returns one run. The **original
run** of a fold is the original dataset on the original fold. It is the only run that is tuned,
with the `tuning` of the experiment. The model count, the fold count, the number of repeats and
the randomization tests of each model multiply into the grid of runs; the original run is the
first run of each fold group.

```{code-cell} ipython3
:tags: [remove-stderr]

spec = ModelSpec.from_name("ElasticNet")
tuning = Tuning(n_trials=2)
originals = [drevalpy.run(spec, dataset, fold, tuning=tuning) for fold in folds]

print([run.best_hyperparameters["predictor.elasticNet.alpha"] for run in originals])
```

The command writes the run to a file, which is what a stress-test job reads:

```text
drevalpy run ElasticNet toy.h5mu folds/fold_0.npz --tuning-trials 2 -o runs/ElasticNet_0.npz
```

## Step 6: The stress-test runs, and why the original run comes first

Every other pair of a fold group is a stress-test run: the original dataset on a robustness
copy, or a randomized dataset on the original fold or on a copy. `run(..., original=run)` fits it
with the best hyperparameters of the original run and with tuning off.

This is what makes a stress test measure the data and nothing else. If a stress-test run were
tuned again, a changed score could come from the data or from a different configuration that
the search happened to find. Reusing the original run's values removes the second explanation.

It is also the one ordering rule of the pipeline: a stress-test run needs the run, or the file,
of its original run, so the original run of a model and fold must have finished before its
stress tests start. `run` refuses `tuning` together with `original`, and an `original` that is
not the original run of the same model and fold. A workflow manager gets the rule by making the
stress-test jobs of a model and fold take the file of the original-run job as an input; in a
Nextflow pipeline, the stress-test process takes the output channel of the original-run process
of the same model and fold.

```{code-cell} ipython3
:tags: [remove-stderr]

fold = folds[0]
original = originals[0]
randomized = drevalpy.randomization(spec, dataset, ["SVRC"])
stress_runs = [
    drevalpy.run(spec, variant, copy, tuning=None, original=original)
    for copy in [fold, *drevalpy.robustness(fold, 1)]
    for variant in [dataset, *randomized]
    if not (copy is fold and variant is dataset)
]

for run in stress_runs:
    identity = run.identity
    print(identity.robustness_repeat, identity.randomization_key, run.best_hyperparameters == original.best_hyperparameters)
```

On the command line, `--original` names the file of the original run:

```text
drevalpy run ElasticNet toy.h5mu rob/fold_0_repeat_0.npz --original runs/ElasticNet_0.npz -o runs/ElasticNet_0_rob_0.npz
drevalpy run ElasticNet rand/SVRC__gene_expression.h5mu folds/fold_0.npz --original runs/ElasticNet_0.npz -o runs/ElasticNet_0_rand_0.npz
```

## Step 7: Aggregate

`aggregate(runs)` gathers runs, or the files of runs, into one `ExperimentResult`, grouped by
model, with the folds in order whatever the order of the files. The summary table compares
models on their original runs only. The stress-test runs are kept on the result for the plots
that compare them with their originals.

```{code-cell} ipython3
gathered = drevalpy.aggregate([*originals, *stress_runs])

print(len(gathered.models[0].runs), "runs")
gathered.summary_table()[["RMSE", "Pearson"]]
```

The command takes every run file and writes the experiment directory:

```text
drevalpy aggregate runs/ElasticNet_0.npz runs/ElasticNet_0_rob_0.npz runs/ElasticNet_0_rand_0.npz -o experiment
```

## Step 8: Report

`report(experiment)` turns an experiment into a `Report`, and `Report.save(directory)` writes it as a
MultiQC report; {doc}`results_flow` describes how it picks its plots. `experiment` does not write a
report: it returns the experiment, and the report is a step of its own.

```{code-cell} ipython3
:tags: [remove-stderr]

with tempfile.TemporaryDirectory() as directory:
    drevalpy.report(gathered).save(directory)
    print(sorted(path.name for path in UPath(directory).iterdir()))
```

```text
drevalpy report experiment -o report
```

## All steps in one call

Below, `experiment` runs every step above for two models. `ElasticNet` has 2 folds × (1 + 1
repeat) × (1 + 1 randomization test) = 8 runs, of which 2 are tuned. The baseline has no
randomization test, so it has 4 runs, and each of its runs is an original run.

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
        "fold": run.identity.fold_index,
        "repeat": run.identity.robustness_repeat,
        "randomization": run.identity.randomization_key,
        "alpha": run.best_hyperparameters.get("predictor.elasticNet.alpha"),
    }
    for model in result.models
    for run in model.runs
]
pd.DataFrame(rows)
```

Within a fold, every `ElasticNet` run has the alpha that the tuned original run found, and the
two folds found different ones. The runs are those of the calls in Steps 5 to 7 for the first
fold of `ElasticNet`, with the same predictions:

```{code-cell} ipython3
import numpy as np

experiment_runs = {
    (run.identity.robustness_repeat, run.identity.randomization_key): run
    for model in result.models
    if model.model_name == "ElasticNet"
    for run in model.select_runs(randomization="all", robustness="all")
    if run.identity.fold_index == 0
}
print(len(experiment_runs), "runs of fold 0")
print(
    all(
        np.array_equal(run.predictions, experiment_runs[(run.identity.robustness_repeat, run.identity.randomization_key)].predictions)
        for run in [original, *stress_runs]
    )
)
```

## What `experiment` adds: the order

`experiment` takes the order from the structure above, so the caller does not have to. For each
model it builds the randomized datasets first, and then walks the fold groups. In a group it
runs the original fold on the original dataset first, then the original fold on each randomized
dataset, then each robustness copy on the original dataset and on each randomized dataset. Every
stress-test run therefore starts after its original run has finished, and when that run failed,
its stress-test runs are recorded as failures instead of being fitted.

## What `experiment` adds: failures

A run can fail for reasons that say nothing about the others: a model that predicts NaN for
too many test pairs, a featurizer that cannot handle a fold's samples, a tuning budget in which
every trial raised. With the default `on_error=OnError.RECORD`, `experiment` catches the error,
logs a warning and stores a `RunFailure` with the run's identity and the error, then goes on
with the next run. With `OnError.RAISE` it re-raises the first error instead, which is the
setting for debugging a model. A `KeyboardInterrupt` always stops the experiment. A pipeline
has no such rule: a failed job is reported by the workflow manager, and `aggregate` on the
command line has no failures to record.

Three kinds of failure follow from the structure above:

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

## What `experiment` adds: saving as it goes, and resuming

With an `output_dir`, `experiment` opens a `RunStore` on it before it splits. The store writes
`metadata.json` with the **settings** of the experiment: every argument that can change a
result. These are the models with their configurations and hyperparameters, the dataset's
name and measure, the split settings, the curve-quality rule, the response transformation, the
stress-test settings, the tuning and the seed. Each
run is saved as soon as it finishes, and before a run is fitted, the store is asked whether it
already holds it. A killed experiment therefore resumes where it stopped when it is called again
with the same settings. A saved original run hands its best hyperparameters to its stress-test
runs just as a freshly fitted one does. Separate jobs resume through their output files: a
workflow manager does not run again a job whose file exists.

The settings leave out what cannot change a result, such as `n_jobs`, `wandb_project` and
`on_error`, and identify the dataset by its name and measure only, not by its content. Settings
that differ from the recorded ones are refused unless `overwrite=True` deletes the old
experiment, so a directory never mixes runs made with different settings. Failures are written
only at the end, so a resumed experiment retries them. {doc}`results_flow` describes how each
run file is written safely.

```{code-cell} ipython3
:tags: [remove-stderr]

import json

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

## What a pipeline adds: describe

`describe(models)` is no step of an experiment. A pipeline uses it to route jobs: its rows say,
for each model, whether it uses an accelerator (`none`, `optional` or `required`), so the
workflow manager sends the jobs of those models to GPU nodes and the others to CPU nodes.

```{code-cell} ipython3
for row in drevalpy.describe(["NaiveMeanEffectsPredictor", "SimpleNeuralNetwork"]):
    print(row["model"], row["accelerator"])
```

```text
drevalpy describe NaiveMeanEffectsPredictor SimpleNeuralNetwork -o models.tsv
```

## What comes back

`experiment` returns an `ExperimentResult` with every run that finished, grouped by model, and
the recorded failures. The same object comes back from `ExperimentResult.load` on the output
directory, so a saved experiment can be scored, normalized and reported later without fitting
anything. How the results are aggregated, normalized against `NaiveMeanEffectsPredictor` and
turned into a report is the second half of {doc}`results_flow`.
