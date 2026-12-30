Run an experiment
=================

.. interface: both

An experiment evaluates one or more models on one dataset over the folds of one split mode. This
page shows how to run it, change what it does, and read the results back. :doc:`/tutorials/first_benchmark`
walks through a first run and what its numbers mean; this page is the reference-style recipe for
repeating it on your own data.

The examples use the simulated dataset and naive baselines, so they run offline in seconds.

Run models on a dataset
-----------------------

Give ``experiment`` the models, a dataset and a split mode. On the command line the models come first,
then the dataset and the split mode: ``drevalpy experiment MODEL... DATASET SPLIT_MODE``. The models are zoo names or recipes (see
:doc:`/how-to/choose_models`), or a grid of components (see
:doc:`/how-to/evaluate_component_grids`). The dataset is a registered name or the path to an
``.h5mu`` file (see :doc:`/how-to/load_and_split`); the datasets of several studies are combined for a
cross-study evaluation (see :doc:`/how-to/run_cross_study`). The split mode is ``LPO``, ``LSO``,
``LDO``, ``LTO``, ``LStO`` or ``LStOSeen``. ``experiment`` splits into 5 folds by default,
except for study holdouts which make one fold per study, and trains every model on every
fold. ``--n-splits`` (``-n``, ``n_splits=`` in Python) sets the number of folds, and
``--validation-ratio`` (``validation_ratio=``, 0.1 by default) the share of each fold's training
groups held out for validation, which tuning scores on and models that stop early watch. A model
that stops early needs at least two validation groups, so raise it when a small dataset has fewer.

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      .. code-block:: bash

         drevalpy synthetic --output toy.h5mu
         drevalpy experiment NaiveDrugMeanPredictor NaiveMeanEffectsPredictor toy.h5mu LPO \
             --output results_lpo --no-tuning

      The command writes the results to ``results_lpo`` and ends with the summary of the
      experiment:

      .. code-block:: text

         Wrote experiment results to results_lpo
         ExperimentResult
             Dataset: SYNTHETIC
             Split mode: LPO
             Normalized by: None
             Models: 2
                 NaiveDrugMeanPredictor (5 folds): MSE=4.1928, RMSE=2.0446, MAE=1.6566, R^2=0.7031, Pearson=0.8415, Spearman=0.8440, Kendall=0.6882
                 NaiveMeanEffectsPredictor (5 folds): MSE=4.4532, RMSE=2.1055, MAE=1.6620, R^2=0.6851, Pearson=0.8298, Spearman=0.8409, Kendall=0.6466

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         import drevalpy
         from drevalpy import ModelSpec

         dataset = drevalpy.synthetic()
         models = [ModelSpec.from_name(name) for name in ["NaiveDrugMeanPredictor", "NaiveMeanEffectsPredictor"]]
         results = drevalpy.experiment(models, dataset, "LPO", tuning=None)
         print(results)

      ``experiment`` returns an ``ExperimentResult``, and writes nothing to disk unless you pass
      ``output_dir``; see `Resume a killed run`_. The ``print`` shows the same summary as the command:

      .. code-block:: text

         ExperimentResult
             Dataset: SYNTHETIC
             Split mode: LPO
             Normalized by: None
             Models: 2
                 NaiveDrugMeanPredictor (5 folds): MSE=4.1928, RMSE=2.0446, MAE=1.6566, R^2=0.7031, Pearson=0.8415, Spearman=0.8440, Kendall=0.6882
                 NaiveMeanEffectsPredictor (5 folds): MSE=4.4532, RMSE=2.1055, MAE=1.6620, R^2=0.6851, Pearson=0.8298, Spearman=0.8409, Kendall=0.6466

Each metric in the summary is computed once per fold on the pooled test pairs and averaged over
the folds. Read it together with the within-drug scores; see :doc:`/explanation/metrics`.

``--no-tuning`` and ``tuning=None`` switch tuning off, which suits the naive baselines because
they have no hyperparameters. Leave tuning on for models that have them, and see
:doc:`/how-to/tune_hyperparameters`.

Use a built-in dataset
----------------------

Pass the registered name instead of a path. The first run downloads the dataset into the cache
directory.

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      .. snippet: network

      .. code-block:: bash

         drevalpy experiment NaiveDrugMeanPredictor NaiveMeanEffectsPredictor TOYv1 LPO \
             --output results_toyv1 --no-tuning

   .. tab-item:: Python
      :sync: python

      .. snippet: network

      .. code-block:: python

         results_toyv1 = drevalpy.experiment(models, "TOYv1", "LPO", tuning=None)

``experiment`` also accepts a path string in place of a name or a ``Dataset``.

Change the split mode
---------------------

The split mode decides what the models are asked to generalize to; see
:doc:`/reference/split_modes` and :doc:`/explanation/evaluation_design`. One run covers one split
mode, so run the experiment once per mode and keep the results apart.

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      .. code-block:: bash

         drevalpy experiment NaiveDrugMeanPredictor NaiveMeanEffectsPredictor toy.h5mu LSO \
             --output results_lso --no-tuning

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         by_mode = {
             mode: drevalpy.experiment(models, dataset, mode, tuning=None)
             for mode in ["LPO", "LSO"]
         }
         print({mode: result.split_mode for mode, result in by_mode.items()})

      .. code-block:: text

         {'LPO': 'LPO', 'LSO': 'LSO'}

Control the randomness
----------------------

``--seed`` (default 42) is the root seed of the splits, the tuning and every model fit. Runs with
the same seed, data and models use the same folds. Use a different seed to see how much the
scores depend on the particular folds. ``--tuning-seed`` overrides the seed of the tuning
sampler alone.

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      .. code-block:: bash

         drevalpy experiment NaiveDrugMeanPredictor NaiveMeanEffectsPredictor toy.h5mu LPO \
             --output results_seed7 --no-tuning --seed 7

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         reseeded = drevalpy.experiment(models, dataset, "LPO", tuning=None, seed=7)

Choose the response measure
---------------------------

The models train on one response measure and are scored on it. The default is ``LN_IC50``, as
in 1.x; a dataset without an ``LN_IC50`` layer trains on the pEC50 it holds in ``X``. Any other
measure can be chosen instead: ``pEC50``, ``AUC``, ``IC50``, ``EC50``, or a layer of your own dataset. ``--measure`` on the command line and
``dataset.with_measure(...)`` in Python choose it.

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      ``drevalpy experiment``, ``drevalpy final-model`` and ``drevalpy split`` take
      ``--measure``; ``drevalpy run`` uses the measure of its fold.

      .. code-block:: bash

         drevalpy experiment NaiveDrugMeanPredictor NaiveMeanEffectsPredictor toy.h5mu LPO \
             --output results_ln_ic50 --no-tuning --measure LN_IC50

   .. tab-item:: Python
      :sync: python

      ``dataset.measures()`` lists the names a dataset accepts: the measure in ``X``
      first, then every response layer. Call ``dataset.with_measure("LN_IC50")`` to get the same
      data with that measure as its ``response_matrix``, then pass it to ``drevalpy.experiment``,
      ``drevalpy.final_model`` or ``drevalpy.run``. An unknown name raises ``UnknownNameError``, which
      lists the available ones. Split on a measure with ``drevalpy.split(dataset.with_measure(...), mode)``.

      .. code-block:: python

         print(dataset.measures()[:2])
         ln_ic50 = drevalpy.experiment(models, dataset.with_measure("LN_IC50"), "LPO", tuning=None)
         print(ln_ic50.measure)

      .. code-block:: text

         ['pEC50', 'LN_IC50']
         LN_IC50

The measure changes the target and, through the range checks alone, the pairs the quality rule
keeps: an IC50 more than ten times outside the tested range is dropped when the measure is ``LN_IC50``
or ``IC50``, and an EC50 outside it when the measure is ``pEC50`` or ``EC50``. The other thresholds
read their own layers, and its pEC50 thresholds read the pEC50 in ``X``; see
:doc:`/reference/datasets`. Pairs without a value of the measure are left out.

The folds depend on the measure, because only the pairs that have it are split. A fold records
its measure in ``fold.measure``. Split with the measure you want to train on:
``drevalpy run`` and ``drevalpy.run`` train and score on the measure of the fold, whichever measure the
dataset is set to, so ``drevalpy run`` has no ``--measure`` option. The results
record the measure too, and runs of different measures cannot be combined into one experiment. A
fitted model remembers its measure: ``drevalpy predict`` compares the predictions with it, and
a dataset set to another measure is an error.

Raw ``IC50`` and ``EC50`` values in µM are heavy-tailed, so a few pairs dominate the squared
errors. Prefer ``LN_IC50``, or add a response transformation as in the next section. The
literature models train on whatever measure you choose, including those designed for
``LN_IC50``.

Scale the response
------------------

``--response-transformation`` transforms the response before the models train, with ``standard``,
``minmax`` or ``robust`` scaling, or with ``drug_mean`` or ``drug_tissue_mean``, which subtract the
mean of each drug, or of each drug and tissue. The default is ``none``. The transformation is
fitted on the training pairs of each fold, and the predictions are transformed back, so the
scores stay in the units of the response. In Python, pass an unfitted transformer to
``response_transformation``, such as a scikit-learn scaler or
``drevalpy.models.get_response_transformation("drug_mean")``; DrEvalPy clones and fits it for
every fit.

The scalers rescale every drug alike. ``drug_mean`` and ``drug_tissue_mean`` instead remove the
drug main effect, so a model that sees several drugs learns the residual sample-drug structure.
A (drug, tissue) combination that the training pairs do not contain is centred on the mean of its
drug, and an unseen drug on the global training mean. ``drug_tissue_mean`` reads the tissue from
the sample metadata, so the dataset needs a ``tissue`` column. ``NaiveMeanEffectsPredictor``, the
reference of the normalized metrics, is always fitted on the untransformed response, so runs with
different transformations stay on the same normalization scale.

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      .. code-block:: bash

         drevalpy experiment NaiveMeanEffectsPredictor toy.h5mu LPO --output results_scaled \
             --no-tuning --response-transformation standard

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         from sklearn.preprocessing import StandardScaler

         scaled = drevalpy.experiment(
             models[1:], dataset, "LPO", tuning=None, response_transformation=StandardScaler()
         )

Choose the CPUs a fit uses
--------------------------

``--n-jobs`` (default 1) is the number of CPUs each fit may use; ``-1`` uses all CPUs the process
may run on. A single-drug model, such as ``SingleDrugElasticNet``, ``SingleDrugRandomForest``,
``MOLIR`` or ``SuperFELTR``, fits one separate model per drug and is tuned per drug: it fits these
per-drug models, and runs their tuning searches, in that many worker processes, each
single-threaded. Every other model fits in one process with that many threads: the thread pools of
BLAS and OpenMP and the ``n_jobs=-1`` of a random forest, LightGBM or XGBoost are kept to it. So
``--n-jobs`` is the only knob for the number of CPUs in use. Give it the CPUs a job is allotted on a
shared machine, such as a node of AWS Batch or Kubernetes, where every container sees all the CPUs
of the node: without it, each library starts one thread per CPU of the node, and fits that share
the node slow each other down many times over. The built-in single-drug models run on the CPU even
when torch finds a GPU, and ``drevalpy describe`` reports their accelerator as ``none``.

The option changes the speed, not the result. Runs of a single-drug model with the same seed give
identical predictions for any value: each drug is seeded from the root seed and its own identifier,
not from the order in which the drugs are fitted. Another model's predictions can differ in the
last bits, where a library sums in parallel threads. Starting workers has a cost, so ``--n-jobs``
pays off for a single-drug model only when the fit of a drug takes longer than that, as it does on
a full dataset. The examples are not run as tests because they need a dataset with several drugs
and omics data.

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      ``drevalpy experiment``, ``drevalpy run`` and ``drevalpy final-model`` take ``--n-jobs``.

      .. snippet: skip

      .. code-block:: bash

         drevalpy experiment SingleDrugElasticNet gdsc.h5mu LPO --no-tuning --n-jobs 4

   .. tab-item:: Python
      :sync: python

      ``drevalpy.experiment``, ``drevalpy.run`` and ``drevalpy.final_model`` take ``n_jobs``.

      .. snippet: skip

      .. code-block:: python

         drevalpy.experiment(["SingleDrugElasticNet"], dataset, "LPO", tuning=None, n_jobs=4)

Log to Weights & Biases
-----------------------

Give a project name to log the experiment to `Weights & Biases <https://wandb.ai>`_. Every
tuning trial gets a run named ``<model>_split<fold>_trial<n>`` with its hyperparameters and
its validation metrics, and every fold gets a final run named ``<model>_split<fold>_final``
whose summary holds the test metrics as ``test_<metric>``. Every model that trains in epochs logs
``epoch``, ``train_loss`` and, when it has early-stopping pairs, ``val_loss`` to the run, once per
epoch. Fits that share a run put their name in front of the keys: the drug for a single-drug model
(``1003/train_loss``), and the part being fitted for a model of several parts
(``autoencoder/train_loss``, SuperFELTR's ``regressor/val_loss``, EnsembleMF's ``member3/val_loss``).
The curves are the same with any ``n_jobs``. Without a project nothing is imported or logged. The ``wandb`` package is a dependency of DrEvalPy, and you need to be logged in
(```wandb login``) or to set ``WANDB_API_KEY``. The examples are not run as tests because they need
an account.

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      ``drevalpy experiment`` and ``drevalpy run`` take ``--wandb-project``.

      .. snippet: skip

      .. code-block:: bash

         drevalpy experiment NaiveDrugMeanPredictor toy.h5mu LPO --no-tuning --wandb-project drevalpy-demo

   .. tab-item:: Python
      :sync: python

      ``drevalpy.experiment`` and ``drevalpy.run`` take ``wandb_project``.

      .. snippet: skip

      .. code-block:: python

         drevalpy.experiment(models, dataset, "LPO", tuning=None, wandb_project="drevalpy-demo")

See progress and warnings
-------------------------

DrEvalPy reports what it is doing through the ``logging`` module: warnings such as a failed run,
and progress messages. Importing the package does not configure logging, so in a script or
notebook these messages stay hidden until you ask for them. The command line does it for you.

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      ``drevalpy`` sets up logging itself, so the messages appear without further steps. The global
      option ``--verbose`` (``-v``) adds debug detail, such as one line per training epoch with the
      losses W&B gets and the timing of every plot of the report, and ``--quiet`` (``-q``) shows only
      warnings and errors. Put either one before the subcommand,
      as in ``drevalpy -v report ...``. They cannot be combined.

   .. tab-item:: Python
      :sync: python

      Call ``setup_logging`` once, before the first ``drevalpy.experiment``. Pass ``level`` to change the
      default ``logging.INFO``, for example ``setup_logging(logging.WARNING)`` to show only warnings
      or ``setup_logging(logging.DEBUG)`` for debug detail.

      .. code-block:: python

         from drevalpy.log import setup_logging

         setup_logging()

Resume a killed run
-------------------

``drevalpy experiment`` saves each run in the output directory as soon as it finishes, so a run that is
killed, for example at the time limit of a cluster job, keeps the runs it finished. Run the same
command again to resume it: the runs that are already saved are loaded, not fitted again, and only
the missing ones are fitted. The runs that failed are retried. In Python, pass ``output_dir`` to
``experiment`` for the same behaviour.

A run resumes only a directory written with the same settings: the same models, dataset name,
measure, split mode, number of folds, validation ratio, quality rule, response transformation,
tuning, stress tests and seeds. ``--n-jobs``, ``--wandb-project`` and ``on_error`` may differ.
``LStOSeen`` also checks study fold digests, responses and feature data before reusing a run.
If you change data under the same name, start in a fresh directory or pass
``--overwrite``. A directory with runs of other settings is refused with an error; use another
directory, or add ``--overwrite`` (``overwrite=True``) to delete the experiment in it and start
again. ``--overwrite`` deletes only
``metadata.json``, ``failures.json`` and the model directories, and a directory that holds other
files but no drevalpy experiment is always refused. A directory of a run that crashed before any
run finished holds no runs, so the next run starts it again with its own settings.

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      .. code-block:: bash

         drevalpy experiment NaiveDrugMeanPredictor NaiveMeanEffectsPredictor toy.h5mu LSO \
             --output results_resumed --no-tuning
         drevalpy experiment NaiveDrugMeanPredictor NaiveMeanEffectsPredictor toy.h5mu LSO \
             --output results_resumed --no-tuning
         drevalpy experiment NaiveDrugMeanPredictor NaiveMeanEffectsPredictor toy.h5mu LSO \
             --output results_resumed --no-tuning --seed 7 --overwrite

      The second command loads all ten runs and fits nothing. The third has another seed, so it
      needs ``--overwrite``.

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         resumed = drevalpy.experiment(models, dataset, "LSO", tuning=None, output_dir="results_resumed_py")
         again = drevalpy.experiment(models, dataset, "LSO", tuning=None, output_dir="results_resumed_py")
         print(again.summary_table().equals(resumed.summary_table()))
         reseeded = drevalpy.experiment(
             models, dataset, "LSO", tuning=None, seed=7, output_dir="results_resumed_py", overwrite=True
         )

      .. code-block:: text

         True

      Without ``overwrite=True`` the last call raises ``OutputDirectoryConflictError``.

Read the results
----------------

The command line saves the results for you, and so does ``experiment`` with ``output_dir``. Otherwise
save them yourself with ``results.save(directory)``. All write the layout in
:doc:`/reference/results`: one subdirectory per model with one ``.npz`` file per run. Load a directory back into an
``ExperimentResult`` to recompute tables or build a report, even in a later session:

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      ``drevalpy report`` and ``drevalpy aggregate`` read the directories directly; see
      :doc:`/how-to/make_report`. Add ``--group-by drug``, ``--group-by sample`` or ``--group-by study`` to ``experiment`` to
      print the metrics computed within each drug, sample or study as well. ``--group-by tissue`` or
      ``--group-by ncit_class`` groups by a sample or drug annotation of the run's dataset instead.

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         from drevalpy.types.results import ExperimentResult

         results.save("results_lpo")
         loaded = ExperimentResult.load("results_lpo")
         print(loaded.model_names)
         print(round(loaded.summary_table().loc["NaiveDrugMeanPredictor", "Pearson"], 3))

      .. code-block:: text

         ['NaiveDrugMeanPredictor', 'NaiveMeanEffectsPredictor']
         0.842

      ``summary_table()`` returns a ``pandas.DataFrame`` of the pooled metrics, one row per model.
      ``summary_table(group_by="drug")`` computes them within each drug, as in the tutorial.
      To group by an annotation of the dataset, such as the tissue of the samples, pass the dataset too:

      .. code-block:: python

         per_tissue = results.summary_table(group_by="tissue", dataset=dataset)
         print(per_tissue["Pearson"].round(3).to_string())

      .. code-block:: text

         NaiveDrugMeanPredictor       0.840
         NaiveMeanEffectsPredictor    0.829

      A tissue pools many drugs, so this score still rewards knowing which drugs are potent; see
      :doc:`/reference/metrics`.

Where to go next
----------------

- :doc:`/how-to/tune_hyperparameters` for models that have hyperparameters.
- :doc:`/how-to/run_stress_tests` to test whether a model uses its features.
- :doc:`/how-to/run_folds_in_parallel` to train the folds as separate jobs.
- :doc:`/how-to/make_report` for the HTML report.
