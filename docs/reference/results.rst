Results layout
===============

``drevalpy experiment`` and ``drevalpy aggregate`` write an ``ExperimentResult`` directory.
``drevalpy run`` and ``drevalpy.run`` produce one ``RunResult`` file, and so does
``drevalpy predict``.
``ExperimentResult.load(directory)`` reads a directory and ``ExperimentResult.save(directory)``
writes one. ``RunResult.load(path)`` and ``RunResult.save(path)`` do the same for a file.

Experiment directory
--------------------

.. code-block:: text

   <output dir>/
     metadata.json
     failures.json       (only when a run failed)
     <model dir>/
       fold-0_<digest>.npz
       fold-0_SVRC_gene_expression_<digest>.npz
       fold-0_repeat-0_<digest>.npz
       ...

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - File
     - Content
   * - ``<output dir>/metadata.json``
     - ``normalized_by`` (``null`` unless normalized) and ``models``, the list of model names in
       the order they were written. A directory that ``drevalpy experiment`` wrote also has ``settings``;
       see `Resumed runs`_
   * - ``<output dir>/failures.json``
     - Written only when at least one run failed; see `Recorded failures`_
   * - ``<model dir>/<run>.npz``
     - One run; see `Run file`_

Nothing is stored twice. The dataset name, the split mode and the model name are those of the
runs, and the runs of a model are the ``.npz`` files of its directory. They are read in the order
``drevalpy experiment`` makes them: by fold, the original split before its robustness variants, and the
original dataset before the randomized ones. The mean and sample standard deviation of each metric
across folds are computed when a result is read. A model in ``models`` that has no run file, because
all its runs failed, is left out.

An experiment holds one dataset name and one split mode; ``ExperimentResult`` rejects runs
that disagree. A model that comes from a grid or a recipe is named by its recipe, such as
``view[gene_expression]:fingerprints:ridge``. Its directory is that name with each character
Windows forbids in file names (``<>:"/\|?*``) replaced by ``_``, here
``view[gene_expression]_fingerprints_ridge``; when two names give the same directory, the later
ones get the suffix ``-2``, ``-3``, and so on, so the directories follow from the list ``models``
alone. The rule is the same on every operating system, so a result tree copies between machines
unchanged. The dataset name of a concatenated dataset is the study names joined by ``+``.

Recorded failures
~~~~~~~~~~~~~~~~~

``drevalpy.experiment`` keeps going when a run raises and keeps a ``RunFailure`` for it, in the tuple
``ExperimentResult.failures``. ``ExperimentResult.save`` writes the records to ``failures.json``
only when there is at least one, and ``ExperimentResult.load`` reads them back. The file is a
JSON list; each entry has the keys ``identity``, ``error_type`` and ``message``.
``identity`` is the identity of the run that failed:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - ``identity`` key
     - Content
   * - ``model_name``, ``dataset_name``, ``split_mode``
     - Names
   * - ``fold_index``, ``fold_id``
     - The fold of the run
   * - ``randomization``
     - The randomization test of the randomized dataset, or ``null``; see `Run file`_
   * - ``robustness_repeat``
     - The index of the robustness variant, or ``null`` for an ordinary run
   * - ``measure``, ``test_study``
     - The response measure, and the study of the test set for study holdouts (else ``null``)

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Key
     - Content
   * - ``error_type``
     - The class name of the exception, such as ``KeyError``
   * - ``message``
     - ``str(exception)``

A failed run writes no run file. The runs of the other models and folds are saved
as usual. ``drevalpy experiment`` exits with status 1 when ``failures`` is not empty, and
``drevalpy.experiment(..., on_error="raise")`` raises the first error instead of recording it; see
:doc:`/how-to/evaluate_component_grids`.

Run file names
~~~~~~~~~~~~~~

A run file is named after the run: ``fold-<fold index>``, then the randomization ``<mode>_<view>``
of a randomized dataset and ``repeat-<i>`` of a robustness variant, then a digest of the run's
model, dataset, measure, split mode, fold, randomization and robustness repeat. The name does not
depend on the order the runs finished in, and saving a result again writes the same files.
``ExperimentResult.save`` also removes the run files of runs that the result no longer holds.

For example, take two models, five folds, ``--robustness-repeats 1`` and ``--randomization-modes SVRC --randomization-modes SVCC``.
A model with one sample view gets 5 folds x 2 splits x 2 datasets = 20 files: the original
dataset and the ``SVRC`` dataset. ``SVCC`` would randomize nothing when there is a single view,
so it is skipped with a warning and gives no dataset. A model with two sample views gets both
``SVRC`` datasets and both ``SVCC`` datasets, 5 x 2 x 5 = 50 files. A model without views gets
no randomized datasets and 5 x 2 = 10 files.

``drevalpy aggregate RESULTS... -o DIR`` loads run ``.npz`` files and writes the same layout.
Its output directory defaults to ``experiment_results``. Two input runs of the same model, fold
and stress test are an error.

Resumed runs
~~~~~~~~~~~~

``drevalpy experiment`` and ``drevalpy.experiment(..., output_dir=...)`` write ``metadata.json`` before the first
fit, with ``settings``: every argument that decides the results, that is the models (name,
configuration and hyperparameters), the dataset (its name and measure, not its content), the
split mode, number of folds and validation ratio, the curve-quality rule, the response
transformation (class name and parameters), the tuning, randomization and robustness settings, and
the seeds, with every default filled in. Each run file is written as soon as the run finishes.
``ExperimentResult.save`` writes no ``settings``.

A later run with equal ``settings`` loads the run files it finds instead of fitting those runs
again, and fits the rest. A directory that holds only ``metadata.json`` and ``failures.json`` holds
no runs, and a run starts it again with its own ``settings``. A directory with runs is refused
with ``OutputDirectoryConflictError`` when its ``settings`` differ or it has none, as after
``ExperimentResult.save``, unless ``--overwrite`` (``overwrite=True``) deletes the experiment first.
``--overwrite`` deletes ``metadata.json``, ``failures.json`` and the directories of the models in
``models``, and leaves other files alone. A directory that holds files but no readable
``metadata.json`` with a ``models`` list is always refused. ``failures.json`` is
written at the end of a run, also when every run failed, and a resumed run retries the runs that
failed.

Run file
--------

A run file is a compressed ``.npz`` archive.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Array
     - Content
   * - ``predictions``
     - Predicted response of each test pair
   * - ``ground_truth``
     - Observed response, in the same order
   * - ``sample_ids``, ``drug_ids``
     - The sample and drug of each pair, as strings
   * - ``trial_<i>_predictions``
     - Predictions of tuning trial ``i``; present only when the run has tuning trials
   * - ``_metadata``
     - A JSON string with the keys below

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - ``_metadata`` key
     - Content
   * - ``identity``
     - What the run is, stored once: ``model_name``, ``dataset_name``, ``split_mode``, ``fold_index`` and
       ``fold_id`` (the fold of the split, see :doc:`split_modes`), ``randomization``, ``robustness_repeat``,
       ``measure`` and ``test_study``; described below
   * - ``best_hyperparameters``
     - Every hyperparameter value of the final fit, under qualified keys such as
       ``predictor.elasticNet.alpha``; see :doc:`hyperparameters`
   * - ``drug_hyperparameters``
     - For a single-drug model tuned per drug, the values of each tuned drug, which it was fitted with
       instead of ``best_hyperparameters``; empty for every other run
   * - ``metrics``
     - The seven metrics of this run; see :doc:`metrics`
   * - ``execution``
     - How the run was made, described below
   * - ``raw_metrics``, ``raw_per_drug_pearson``
     - Empty and ``null`` until the experiment is normalized: the metrics and the mean
       per-drug Pearson correlation before normalization
   * - ``trials``
     - For each tuning trial its ``hyperparameters``, ``metrics``, ``optimization_metric`` and
       ``drug_id`` (the drug a single-drug model's trial tuned, else ``null``), or ``null``

The ``identity`` entries ``randomization`` is ``null`` for an unrandomized dataset and otherwise an object with
the ``mode`` and the ``view`` of the test, its ``type``, the ``views`` that were replaced, and the ``root_seed`` and
``effective_seed``. ``robustness_repeat`` is the index of the robustness variant, ``measure`` the response measure
the run was trained and scored on, such as ``LN_IC50``, and ``test_study`` the study of the test set for study
holdouts. The curve-quality rule and the split arguments are in the fold file, not repeated in the run file.

``execution`` records how the run was made: ``config`` (the model configuration), ``scopes``, ``tuning`` and ``seed``.

In ``execution``, ``scopes`` maps each of ``training``, ``stopping``, ``validation``,
``final_training`` and ``test`` to ``null`` or to an object with ``shape``, ``count``,
``pair_seed`` and ``sha256``. ``tuning`` is ``null`` when tuning is off, or an object with
``metric``, ``n_trials`` and ``seed`` when tuning is on.

For ``LStOSeen``, ``run.execution["study_coverage"]`` gives the usable target count
(``target_pairs``) and the number of labelled pairs passed to the final predictor
(``fitted_pairs``). Compare the target count with the retained count
(``run.execution["scopes"]["test"]["count"]``) and the finite pairs scored (``run.n_scored``).
Of the retained measurements, ``repeated_pairs`` counts source sample and drug combinations
also measured in any usable source pair, including validation and stopping. Subtract it
from the retained count to get the number of new combinations. ``repeated_in_fit`` counts
repeats among the final predictor's labelled inputs only.

.. _predictions-file:

Predictions file
----------------

``drevalpy predict MODEL_DIR -d DATASET -o OUT`` applies a model saved by ``drevalpy final-model`` to
every sample-drug pair of the dataset, measured or not; ``drevalpy.predict`` is the Python function. It writes a run file, so ``RunResult.load``
reads it and the arrays are those of `Run file`_. The differences are in the content:

- ``predictions``, ``ground_truth``, ``sample_ids`` and ``drug_ids`` hold one entry for each
  pair of the dataset's sample by drug grid, in the row-major order of the response matrix.
  ``ground_truth`` is ``NaN`` for a pair without an observed value of the model's response measure. Predictions are in
  the units of the response, because the model inverts its response transformation. A pair the model
  cannot predict, for example because its features are missing, has ``NaN``.
- ``identity.model_name`` is the model, ``identity.dataset_name`` is the dataset that was predicted, which need not be
  the dataset the model was trained on, and ``best_hyperparameters`` are the model's
  hyperparameters.
- ``metrics`` score the predictions against the observed responses, on the pairs that have both a
  finite prediction and a finite ground truth. For the
  dataset the model was trained on they are in-sample scores.
- ``split_mode`` and ``fold_id`` of the identity are empty, ``fold_index`` is ``0``, its ``measure`` is that of the
  model, ``execution`` is empty, and ``trials`` is empty. The file is not a fold of an experiment,
  so ``drevalpy aggregate`` and ``drevalpy report``, which expect fold files, should not be given
  it.

The file uses the run-file layout rather than a table so that no new reader is needed and the ids,
predictions and observed responses stay aligned in one archive. To get a table, build one from the
arrays, for example with ``pandas.DataFrame``.

The model directory that ``drevalpy final-model`` writes holds ``model.zip``, the archive that
``DRPModel.save`` writes, and ``metadata.json`` with the model name, dataset name, ``measure``,
``seed``, ``response_transformation``, ``tuning`` (the ``Tuning`` value as JSON or ``null``) and
``drevalpy_version``.

Split file
----------

``drevalpy split`` writes fold files, and ``drevalpy robustness`` writes the ``fold_<i>_repeat_<r>.npz``
robustness copies of one, with the
arrays ``train``, ``test`` and ``val`` and the JSON entries ``pair_seeds`` and
``_metadata``. They are the input of ``drevalpy run``. :doc:`split_modes` describes the contents.

Report
------

``drevalpy report EXPERIMENT -o DIR`` reads an experiment directory and writes a MultiQC
report into ``DIR``, which defaults to ``report``. It never reads the dataset, so it has no
``--dataset`` option.
