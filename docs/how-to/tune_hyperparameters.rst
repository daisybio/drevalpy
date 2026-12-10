Tune hyperparameters
====================

.. interface: both

Models with hyperparameters are tuned inside every fold, on a validation part of the training
pairs, before the final model is fit. The search is controlled by the ``tuning`` parameter: a
``Tuning`` value with the metric, the number of trials and an optional seed, or ``None`` to turn
tuning off and fit the recipe's defaults. This page shows how to change the budget and the metric of
the search, narrow the search space, set the values yourself, and read what the search chose.
:doc:`/tutorials/tune_and_stress_test` walks through reading the trials of a tuned run.

The examples tune ``ElasticNet`` on the simulated dataset. Keep tuning on for this preset: on
this dataset it scores better tuned than with its default hyperparameters, as
:doc:`/tutorials/first_benchmark` shows.

Set the number of trials
------------------------

A **trial** is one configuration drawn from the search space and scored on the validation pairs.
The first trial of a search is the model's default configuration, so tuning can only match or beat it on
the validation pairs.
Tuning is on by default, with 16 trials per fold. Every trial is a model fit, so the number of trials
sets the cost of the experiment: 3 trials on 2 folds fit the model 2 × 3 times for tuning, plus
one final fit per fold. Use a small number to try something out and the default or more for a
result you report. The examples on this page use 2 folds instead of the default 5
(``--n-splits 2``, ``n_splits=2`` in Python) to keep every run short; this gives a rough estimate,
not a result to report.

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      .. code-block:: bash

         drevalpy synthetic --output toy.h5mu
         drevalpy experiment ElasticNet toy.h5mu LPO --n-splits 2 --tuning-trials 3

      The command logs one line per trial and fold, and ends with:

      .. code-block:: text

         ExperimentResult
             Dataset: SYNTHETIC
             Split mode: LPO
             Normalized by: None
             Models: 1
                 ElasticNet (2 folds): MSE=3.6657, RMSE=1.9145, MAE=1.5101, R^2=0.7422, Pearson=0.8672, Spearman=0.8763, Kendall=0.6876

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         import drevalpy
         from drevalpy import ModelSpec, Tuning

         dataset = drevalpy.synthetic()
         elastic_net = ModelSpec.from_name("ElasticNet")
         results = drevalpy.experiment([elastic_net], dataset, "LPO", n_splits=2, tuning=Tuning(n_trials=3))
         print(results)

      The call logs one line per trial and fold, and the ``print`` shows:

      .. code-block:: text

         ExperimentResult
             Dataset: SYNTHETIC
             Split mode: LPO
             Normalized by: None
             Models: 1
                 ElasticNet (2 folds): MSE=3.6657, RMSE=1.9145, MAE=1.5101, R^2=0.7422, Pearson=0.8672, Spearman=0.8763, Kendall=0.6876

``--robustness-repeats`` and ``--randomization-modes`` add final fits but no tuning: the runs of
a stress test reuse the best hyperparameters of the original run on the same fold; see
:doc:`/how-to/run_stress_tests`.

Tune a single-drug model
------------------------

A single-drug model, such as ``SingleDrugElasticNet``, ``MOLIR`` or ``SuperFELTR``, is tuned per
drug: every drug gets a search of its own, of ``--tuning-trials`` trials, scored on the drug's
validation pairs alone, so the drugs with many pairs do not choose the values of the others. A
trial fits its featurizers on the samples of the whole training set, as an untuned model does, and
its predictor on the drug's training pairs; featurizer fits with the same values are done once per
run and shared by the drugs and trials. A trial fits one drug, so 3 trials on 2 folds of a dataset with 100 drugs
are 2 × 100 × 3 fits of one drug each. ``--n-jobs`` runs the searches of the drugs in parallel
worker processes, as it does for the per-drug fits, and does not change their results. The final
model fits every drug as a model of its own, with the values of its search, featurizers included.

A drug that cannot be scored keeps the defaults of the recipe: one without a training or a
validation pair in the fold, or one on whose validation pairs no trial has a finite score, such as
``Pearson`` over a single pair. The log names these drugs.

Per drug, a featurizer entry (a PCA's ``n_components``, say) is drawn only from its ``grid``, a short
list of values declared beside its range, and from its default; a featurizer entry without a grid stays
at its default. This keeps the number of distinct featurizer fits small, since the fits of different
drugs and trials then coincide and are done once per fold. The log warns when an entry has no grid,
and when the featurizer entries multiply to more than 100 configurations. Multi-drug models ignore
grids. When every entry of a study is discrete and its combinations fit in the number of trials, the
study tries each combination once, as a grid search, instead of sampling; a combination drawn twice is
not trained twice.

Choose the tuning metric
------------------------

The search minimizes ``RMSE`` by default. ``--tuning-metric`` (``tuning=Tuning(metric=...)`` in Python)
takes any metric DrEvalPy computes: ``MSE``, ``RMSE`` and ``MAE`` are minimized, and ``R^2``,
``Pearson``, ``Spearman`` and ``Kendall`` are maximized. See :doc:`/reference/metrics`. Choose the
metric that matches the question of the experiment, for example ``Pearson`` if you care about ranking
and not about the scale of the response.

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      .. code-block:: bash

         drevalpy experiment ElasticNet toy.h5mu LPO --output results_pearson --n-splits 2 \
             --tuning-trials 3 --tuning-metric Pearson

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         by_pearson = drevalpy.experiment(
             [elastic_net], dataset, "LPO", n_splits=2, tuning=Tuning(n_trials=3, metric="Pearson")
         )

The metric only guides the search. The report and the summary always list all seven metrics.

Narrow the search space
-----------------------

Each hyperparameter of a component has a search space: its type, range and default. The
built-in spaces are wide. When you know a good region, narrow the space: the search then spends
its trials where they count. A ``hyperparameter_space`` on a component **replaces** the built-in
space of that component, so list every parameter of that component you still want to tune. The
entry types, keys and the exact rules are in :doc:`/reference/hyperparameters`.

This example restricts the penalty strength ``alpha`` of the predictor to 0.1 to 10 on a
logarithmic scale.

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      A recipe carries no hyperparameter space, so describe the model in a YAML file in an
      extension directory, here ``my_models/NarrowElasticNet.yaml``. The file name is the zoo name.

      .. code-block:: yaml

         sample_featurizer: scaledGeneExpression
         drug_featurizer: fingerprints
         predictor:
           name: elasticNet
           hyperparameter_space:
             alpha: {type: float, low: 0.1, high: 10.0, log: true, default: 1.0}
             l1_ratio: {type: float, low: 0.0, high: 1.0, default: 0.5}

      Load the directory with the global ``-e`` option and use the name like any other:

      .. snippet: skip

      .. code-block:: bash

         drevalpy -e my_models experiment NarrowElasticNet toy.h5mu LPO --n-splits 2 --tuning-trials 3

      See :doc:`/how-to/extend/load_extensions` for extension directories.

   .. tab-item:: Python
      :sync: python

      Build a ``ModelConfig`` from a dictionary and give it a name with ``ModelSpec``:

      .. code-block:: python

         from drevalpy.models.config import from_dict

         space = {
             "alpha": {"type": "float", "low": 0.1, "high": 10.0, "log": True, "default": 1.0},
             "l1_ratio": {"type": "float", "low": 0.0, "high": 1.0, "default": 0.5},
         }
         config = from_dict(
             {
                 "sample_featurizer": "scaledGeneExpression",
                 "drug_featurizer": "fingerprints",
                 "predictor": {"name": "elasticNet", "hyperparameter_space": space},
             }
         )
         narrow = ModelSpec("NarrowElasticNet", config)
         narrowed = drevalpy.experiment([narrow], dataset, "LPO", n_splits=2, tuning=Tuning(n_trials=3))
         print(narrowed)

      .. code-block:: text

         ExperimentResult
             Dataset: SYNTHETIC
             Split mode: LPO
             Normalized by: None
             Models: 1
                 NarrowElasticNet (2 folds): MSE=3.2772, RMSE=1.8103, MAE=1.4218, R^2=0.7696, Pearson=0.8830, Spearman=0.8933, Kendall=0.7124

The qualified key of a hyperparameter in a composed model, such as ``predictor.elasticNet.alpha``,
is also in ``narrow.hyperparameter_space``.

Set the values yourself
-----------------------

To skip the search, fit with fixed values. With tuning off, every fold uses the **defaults** of
the model. Set a default under ``defaults`` in the mapping form of the predictor, here
``alpha`` = 0.1. This does not change the range of the space, so it matters when tuning is
off. For a single fit with values of your choice, without any experiment, see
:doc:`/how-to/train_save_load`.

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      Put this in ``my_models/FixedElasticNet.yaml``:

      .. code-block:: yaml

         sample_featurizer: scaledGeneExpression
         drug_featurizer: fingerprints
         predictor:
           name: elasticNet
           defaults:
             alpha: 0.1

      Then run it with tuning off:

      .. snippet: skip

      .. code-block:: bash

         drevalpy -e my_models experiment FixedElasticNet toy.h5mu LPO --n-splits 2 --no-tuning

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         fixed_config = from_dict(
             {
                 "sample_featurizer": "scaledGeneExpression",
                 "drug_featurizer": "fingerprints",
                 "predictor": {"name": "elasticNet", "defaults": {"alpha": 0.1}},
             }
         )
         fixed = ModelSpec("FixedElasticNet", fixed_config)
         fixed_results = drevalpy.experiment([fixed], dataset, "LPO", n_splits=2, tuning=None)
         print(fixed_results)

      .. code-block:: text

         ExperimentResult
             Dataset: SYNTHETIC
             Split mode: LPO
             Normalized by: None
             Models: 1
                 FixedElasticNet (2 folds): MSE=3.7659, RMSE=1.9405, MAE=1.5269, R^2=0.7353, Pearson=0.8639, Spearman=0.8719, Kendall=0.6819

Reproduce a search
------------------

The sampler of the search is seeded with ``--seed``, the root seed of the experiment, so the same
command repeats the same trials. ``--tuning-seed`` (``tuning=Tuning(seed=...)`` in Python) sets
the seed of the sampler alone, to vary the search while the folds stay the same.

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      .. code-block:: bash

         drevalpy experiment ElasticNet toy.h5mu LPO --output results_tuning_seed7 --n-splits 2 \
             --tuning-trials 3 --tuning-seed 7

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         other_search = drevalpy.experiment([elastic_net], dataset, "LPO", n_splits=2, tuning=Tuning(n_trials=3, seed=7))

Read what the search chose
--------------------------

Every run stores the hyperparameters of its final model and the trials that led to them. They
are kept in the saved results, so you can read them after the experiment. Look at fold 0 of the
tuned ``ElasticNet``:

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      The command line prints no trials. Load the results directory in Python with
      ``ExperimentResult.load("results")`` and read the runs as in the Python tab.
      :doc:`/tutorials/tune_and_stress_test` shows the code.

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         run = results.models[0].select_runs()[0]
         print(len(run.trials), "trials, scored by", run.trials[0].optimization_metric)
         print({key: round(run.best_hyperparameters[f"predictor.elasticNet.{key}"], 4) for key in ("alpha", "l1_ratio")})

      .. code-block:: text

         3 trials, scored by RMSE
         {'alpha': 0.0029, 'l1_ratio': 0.3664}

``best_hyperparameters`` holds every hyperparameter of the model under its qualified key, such as
``predictor.elasticNet.alpha``; see :doc:`/reference/hyperparameters`. A single-drug model also has
``drug_hyperparameters``: for each tuned drug, the values its search chose, which it uses instead.
A drug without an entry used ``best_hyperparameters``. Each of its trials names its drug in
``drug_id``.

Each fold tunes on its own validation pairs, so different folds can choose different values. A
run without tuning has no trials. A big spread between folds, or a best value at the edge of the
range, suggests that the range is too narrow or the dataset too small to tell the configurations
apart.
