Migrate command-line runs from 1.x
==================================

.. interface: cli

In 1.x, ``drevalpy`` with flags ran a whole experiment, and 17 ``drevalpy-*``
scripts ran its steps one by one for the Nextflow pipeline. In v2 the
``drevalpy`` command only has subcommands, and it is the only script. This page
maps every 1.x flag and script to its v2 command.

Run an experiment
-----------------

The 1.x call below ran two models and the baselines on GDSC1, in
leave-cell-line-out mode, without tuning.

.. snippet: skip

.. code-block:: bash

   drevalpy --run_id my_first_run --models ElasticNet RandomForest --baselines NaiveMeanEffectsPredictor --dataset_name GDSC1 --test_mode LCO --no_hyperparameter_tuning --path_out results

The v2 call names the dataset file, one split mode, each model and the output directory. The
baselines are ordinary models in the same list. This version makes a synthetic
dataset first, so it runs without a download:

.. code-block:: bash

   drevalpy synthetic --output toy.h5mu
   drevalpy experiment NaiveTissueMeanPredictor NaiveDrugMeanPredictor NaiveMeanEffectsPredictor toy.h5mu LSO --no-tuning --output results/my_first_run

The split mode ``LCO`` was renamed ``LSO``. To cover several split
modes, as the 1.x ``--test_mode LPO LCO`` did, call ``experiment`` once per mode with
its own output directory:

.. code-block:: bash

   drevalpy experiment NaiveTissueMeanPredictor NaiveDrugMeanPredictor NaiveMeanEffectsPredictor toy.h5mu LPO --no-tuning --output results/my_first_run_lpo

Then write the report from one results directory. ``--reference-model`` plays
the part of the 1.x ``NaiveMeanEffectsPredictor`` normalization:

.. code-block:: bash

   drevalpy report results/my_first_run --reference-model NaiveMeanEffectsPredictor --output report

What changed in how a run behaves:

- ``experiment`` makes five folds by default. 1.x made ``--n_cv_splits`` folds, seven by
  default.
- ``experiment`` saves each run as it finishes and resumes a killed run when you run the
  same command again. An output directory written with other settings is refused;
  ``--overwrite`` deletes it and starts again. See
  :ref:`how-to/run_experiment:Resume a killed run`.
- v2 does not add ``NaiveMeanEffectsPredictor`` for you, and the response
  transformation applies to every model you list.
- ``--no-tuning`` trains each model with its default hyperparameters. 1.x used the
  first entry of ``hyperparameters.yaml``.
- With tuning on (``--tuning``, the default), each fold gets an Optuna search of
  ``--tuning-trials`` trials (16 by default), not a full grid.

Map the ``drevalpy`` flags
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - 1.x flag
     - v2
   * - ``--run_id``
     - Removed. Name the run with ``--output``.
   * - ``--path_data``
     - Removed. Pass the dataset file as the ``DATASET`` argument. Datasets downloaded
       by name are cached under ``DREVALPY_CACHE_DIR``
       (:doc:`/reference/environment`).
   * - ``--models``
     - The ``MODEL...`` arguments of ``experiment``, which come before ``DATASET``. Names are in
       :ref:`how-to/migrate/index:Map 1.x model names to v2`.
   * - ``--baselines``
     - Add the baseline as another ``MODEL`` argument.
   * - ``--test_mode``
     - The ``SPLIT_MODE`` argument of ``experiment``. One mode per call. See
       :doc:`/reference/split_modes`.
   * - ``--randomization_mode``
     - ``--randomization-modes``, with no short form. Repeat the flag for several modes:
       ``--randomization-modes SVCC --randomization-modes SVRC``. A space-separated list is not read
       as several modes.
   * - ``--randomization_type``
     - ``--randomization-type``. The default is unchanged.
   * - ``--n_trials_robustness``
     - ``--robustness-repeats``. The default is ``0``.
   * - ``--dataset_name``
     - The ``DATASET`` argument of ``experiment``, now required. It takes a ``.h5mu`` path, or the
       name of a built-in dataset: ``BeatAML2``, ``CTRPv1``, ``CTRPv2``,
       ``GDSC1``, ``GDSC2``, ``PDX_Bruna`` or ``TOYv1``. See
       ``drevalpy list datasets``. There is no default dataset.
   * - ``--cross_study_datasets``
     - Combine the datasets with ``drevalpy concat`` and use the split mode ``LStO``, which tests
       on one study per fold. See
       :doc:`/how-to/run_cross_study`.
   * - ``--path_out``
     - ``--output`` (``-o``), default ``results``.
   * - ``--no_refitting``
     - Removed. Nothing replaces it.
   * - ``--curve_curator_cores``, ``--curve_curator_normalize``
     - ``drevalpy curation curate --max-workers`` and ``--normalize``. See
       `Fit your own raw data`_.
   * - ``--measure``
     - ``--measure`` on ``experiment``, ``final-model`` and ``split``; ``run`` trains on the measure of its fold. The default
       is still ``LN_IC50`` (``LN_IC50_curvecurator`` in 1.6); ``--measure pEC50`` trains on
       the measure ``X`` holds. See
       :ref:`how-to/run_experiment:Choose the response measure`.
   * - ``--overwrite``
     - ``--overwrite``. It deletes the experiment in the output directory first (its
       ``metadata.json``, ``failures.json`` and model directories, nothing else) and
       refuses a directory of other files. Without it, ``experiment`` resumes a directory of the
       same run and refuses one of another run. See above.
   * - ``--optim_metric``
     - ``--tuning-metric``, default ``RMSE``.
   * - ``--wandb_project``
     - ``--wandb-project`` on ``experiment`` and ``run``. See :doc:`/how-to/run_experiment`.
   * - ``--n_cv_splits``
     - ``--n-splits`` (``-n``) on ``experiment`` and ``split``, default 5 instead of 7.
   * - ``--response_transformation``
     - ``--response-transformation`` with ``none`` (default), ``standard``,
       ``minmax``, ``robust``, ``drug_mean`` or ``drug_tissue_mean``. See
       :doc:`/how-to/run_experiment`.
   * - ``--multiprocessing``
     - Removed (it started Ray). Run folds in parallel with ``run``; see
       :doc:`/how-to/run_folds_in_parallel`.
   * - ``--n_jobs``
     - ``--n-jobs`` on ``experiment``, ``run`` and ``final-model``: the CPUs a fit may use.
       Single-drug models fit their per-drug models in parallel, every other model with that many
       threads. See :doc:`/how-to/run_experiment`.
   * - ``--model_checkpoint_dir``
     - Removed from the command line. Saved models are zip archives written
       with ``DRPModel.save``; see :doc:`/how-to/train_save_load`.
   * - ``--final_model_on_full_data``
     - ``drevalpy final-model`` and ``drevalpy predict``. See `Replace the pipeline scripts`_.
   * - ``--no_hyperparameter_tuning``
     - ``--no-tuning``. The default is ``--tuning``.
   * - ``--custom_splitter_path``, ``--custom_split_name``
     - Removed. Register a splitter in an extension file and load it with
       ``drevalpy -e DIR``. See :doc:`/how-to/extend/write_splitter`.
   * - ``--clean_min_responders``, ``--clean_min_responder_frac``
     - Removed. ``split`` drops pairs that fail the curve-quality rule, by default two
       significance thresholds and a check of the measure against the tested concentration range;
       change the thresholds with ``--min-relevance-score`` and ``--min-abs-fold-change``,
       or switch it off with ``--no-quality-filter``. That is a filter on pairs, not on drugs.
   * - ``--version``
     - ``drevalpy --version`` prints ``drevalpy <version>``. ``-v`` is now ``--verbose``.

New options that 1.x did not have: ``--seed`` (default ``42``)
and ``--tuning-seed``.

Replace the pipeline scripts
----------------------------

Each 1.x script was a deprecated alias of a subcommand with the same name
without ``drevalpy-``. v2 has none of them, and the pipeline they served no
longer has a counterpart: v2 does not split a run into cross-validation,
hyperparameter, randomization and final-model jobs. The table shows which v2
command covers the job.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - 1.x script
     - v2
   * - ``drevalpy-report``
     - ``drevalpy report EXPERIMENT``. It takes the directory ``experiment`` or
       ``aggregate`` wrote, not ``--run_id``, ``--dataset_name`` and
       ``--path_data``. See `Read the results`_.
   * - ``drevalpy-viability-preprocess``, ``drevalpy-viability-postprocess``
     - ``drevalpy curation curate``. See `Fit your own raw data`_.
   * - ``drevalpy-load-response``
     - ``drevalpy load`` reads a dataset. ``drevalpy concat`` builds a cross-study
       dataset (:doc:`/how-to/run_cross_study`). There is no responder filter.
   * - ``drevalpy-make-cv-pkls``
     - ``drevalpy split DATASET MODE --output OUTPUT_DIR``. It writes
       ``fold_N.npz`` files, not pickles. ``--validation_ratio`` is
       ``--validation-ratio`` there and on ``experiment``, default 0.1 as before; the 1.x
       ``drevalpy`` command had no such flag.
   * - ``drevalpy-make-hpam-yamls``, ``drevalpy-evaluate-hpams``
     - Removed. Tuning runs inside ``experiment`` and ``run``; see
       :doc:`/how-to/tune_hyperparameters`.
   * - ``drevalpy-train-cv``, ``drevalpy-test-cv``
     - ``drevalpy run MODEL DATASET FOLD --output FILE``, which trains, tunes and
       scores one model on one fold.
   * - ``drevalpy-make-randomization-yamls``
     - ``drevalpy randomization MODEL DATASET MODES... --output OUTPUT_DIR`` writes
       the randomized datasets.
   * - ``drevalpy-make-final-split-pkls``, ``drevalpy-tune-final-model``,
       ``drevalpy-train-final-model``
     - ``drevalpy final-model MODEL DATASET --output MODEL_DIR`` trains on all
       pairs of the dataset. It tunes on a 10% validation slice, random pairs
       or, with ``--split-mode LSO``, whole samples; it sets aside
       the early-stopping set that a run uses and applies
       ``--response-transformation``, so no split or hyperparameter files are
       needed. ``drevalpy predict MODEL_DIR DATASET --output FILE``
       applies the saved model. See :doc:`/how-to/train_save_load`.
   * - ``drevalpy-consolidate-single-drug``
     - Removed. A single-drug model is one model in v2 and needs no
       consolidation.
   * - ``drevalpy-evaluate-test``
     - Removed. ``experiment`` and ``run`` score the test fold themselves.
   * - ``drevalpy-collect-results``
     - ``drevalpy aggregate RUNS... --output experiment_results``.
   * - ``drevalpy-make-pipeline-report``
     - ``drevalpy report``.

Split a run into jobs
---------------------

To spread a run over a cluster, as the scripts did, split the dataset once, run
``run`` for each fold and model, and gather the outputs with ``aggregate``.
This example uses three folds of leave-sample-out on the synthetic dataset:

.. code-block:: bash

   drevalpy split toy.h5mu LSO --output splits --n-splits 3
   drevalpy run NaiveTissueMeanPredictor toy.h5mu splits/fold_0.npz --output out/f0.npz --no-tuning
   drevalpy run NaiveTissueMeanPredictor toy.h5mu splits/fold_1.npz --output out/f1.npz --no-tuning
   drevalpy run NaiveTissueMeanPredictor toy.h5mu splits/fold_2.npz --output out/f2.npz --no-tuning
   drevalpy aggregate out/f0.npz out/f1.npz out/f2.npz --output experiment_results

``run`` has the same ``--tuning``, ``--tuning-metric``, ``--tuning-trials``,
``--seed`` and ``--response-transformation`` options as ``experiment``. It has no
option for a hyperparameter file; ``--no-tuning`` uses the preset's defaults.
:doc:`/how-to/run_folds_in_parallel` shows how to hand these commands to a
scheduler. The stress tests have their own commands, ``robustness`` and ``randomization``, covered in
:doc:`/how-to/run_stress_tests`.

Fit your own raw data
---------------------

The 1.x raw-data scripts read a CSV with the columns ``dose``, ``response``,
``sample``, ``drug`` and an optional ``replicate``, with concentrations in µM. ``drevalpy
curation curate`` reads a table with one row per well and the columns ``drug``,
``sample``, ``concentration`` and ``intensity``, again in µM, and optional
columns for the replicates. A 1.x ``replicate`` numbered extra measurements of
one curve; in v2 it labels one concentration series, such as a plate. It fits a
concentration-response curve per pair and writes an ``.h5ad`` file. ``experiment`` needs an
``.h5mu`` file with the feature tables added, as
:doc:`/how-to/bring_your_own_data` describes.

The 1.x "prefit" CSV with the columns ``cell_line_name``, ``pubchem_id`` and a
measure has no direct reader. Rebuild it as a dataset by that guide.

Read the results
----------------

The 1.x layout was ``results/<run_id>/<dataset>/<mode>/<model>/predictions/``
and a report ``index.html`` next to four ``evaluation_results*.csv`` and
``true_vs_pred.csv`` files. In v2:

- ``experiment`` writes ``metadata.json`` and, for each model, a directory with
  one ``fold_N.npz`` per fold. See :doc:`/reference/results`.
- ``report`` writes ``<title>_multiqc_report.html`` and, next to it, a
  ``..._multiqc_report_data`` directory. Its
  ``dreval_summary_table.txt`` and ``dreval_summary_table_per_drug.txt`` replace
  ``evaluation_results.csv`` and ``evaluation_results_per_drug.csv``.
  ``evaluation_results_per_cl.csv`` and ``true_vs_pred.csv`` have no file
  replacement. Load the results in Python to get them; see
  :doc:`python`.
- The report is MultiQC, which is installed with DrEvalPy. No extra is needed.
- ``report`` has ``--title`` (``-t``) and ``--reference-model`` (``-r``). It reads only the
  experiment directory, so it has no ``--dataset``.

:doc:`/how-to/make_report` covers the report in full.

Old files
---------

No 1.x output loads in v2: not the prediction CSVs, not the split files and not
the model directories. Re-run the experiment. The table of what v2 does when you
try is at :ref:`how-to/migrate/index:Which 1.x files still load`.
