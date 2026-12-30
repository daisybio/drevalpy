Split modes and stress tests
============================

Split modes
-----------

A split mode decides what is held out of training. ``drevalpy.split(dataset, mode)`` and
``drevalpy split`` produce one set of masks per fold. ``drevalpy split`` takes a
registered dataset name or the path of a ``.h5mu`` file.

.. list-table::
   :header-rows: 1
   :widths: 14 30 56

   * - Split mode
     - Held out together
     - Test set
   * - ``LPO``
     - Observed sample-drug pairs
     - Pairs; the sample and the drug may occur in training
   * - ``LPOSeen``
     - Observed sample-drug pairs
     - Pairs whose source sample and drug both occur in training
   * - ``LSO``
     - Samples
     - Samples that never occur in training; drugs may overlap
   * - ``LTO``
     - Tissues
     - Tissues that never occur in training
   * - ``LDO``
     - Drugs
     - Drugs that never occur in training; samples may overlap
   * - ``LStO``
     - Studies
     - One study per fold; the study never occurs in training, but its cell lines and drugs may
       occur under another study

.. image:: /_static/img/LPO.png
   :width: 24%
   :alt: Leave-Pair-Out split mode

.. image:: /_static/img/LSO.png
   :width: 24%
   :alt: Leave-Sample-Out split mode

.. image:: /_static/img/LTO.png
   :width: 24%
   :alt: Leave-Tissue-Out split mode

.. image:: /_static/img/LDO.png
   :width: 24%
   :alt: Leave-Drug-Out split mode

Both ``LPO`` and ``LPOSeen`` group measurements by source sample and drug. Rows with the
same ``source_sample_id`` count as one sample across studies. Without that column each
row is a separate sample.

``LPOSeen`` keeps every source sample and drug with a usable response in every training
set, even after setting aside validation pairs. If a sample or drug has only one pair
after filtering, that pair stays in training and a warning reports how many such groups
and measurements are excluded from evaluation. Each other group is tested exactly once.
The guarantee applies to the fold masks, before any model-specific filtering.

``LStO`` needs a dataset with a ``study`` sample column, which ``drevalpy.data.concat`` builds;
see :doc:`/how-to/run_cross_study`. It raises ``KeyError`` without the column and ``ValueError``
with fewer than two studies.

``LCO`` was renamed ``LSO``; the name ``LCO`` is no longer accepted.

Folds
~~~~~

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Property
     - Value
   * - Signature
     - ``split(dataset, mode, *, n_splits=5, validation_ratio=0.1, seed=42, quality=CurveQuality())``
   * - Fold assignment
     - ``KFold(shuffle=True)`` over pairs, samples, tissues or drugs. ``LPOSeen`` starts with
       the eligible pairs and reassigns groups as needed, preserving group counts in each
       part of a fold. The number of measurements can vary across folds.
       ``LStO`` makes one fold per study and ignores ``n_splits``
   * - Validation set
     - Empty for a ratio of zero. Otherwise ``max(1, int(n * validation_ratio))`` of the
       ``n`` non-test groups. ``LPOSeen`` excludes groups reserved for training from ``n``.
       For ``LStO`` the groups are the pairs of the training studies: a random
       share of them, so a validation pair may come from any training study
   * - Pairs considered
     - Pairs with a finite value of the response measure that pass the curve-quality rule in
       :doc:`datasets`
   * - Response measure
     - The measure of the dataset: ``LN_IC50`` unless it was set, ``pEC50`` or a response layer with
       ``dataset.with_measure(...)`` (``--measure`` on the command line)
   * - Curve-quality rule
     - ``quality``, a ``CurveQuality``, by default ``CurveQuality()``. ``split``
       passes it to the splitter, and the built-in modes leave out the pairs that fail it
   * - Leakage check
     - Each fold is validated; a violation raises ``SplitValidationError``
   * - Returned value
     - A list of ``Fold``, each holding ``train``, ``test`` and ``val`` masks
   * - ``drevalpy experiment`` and ``drevalpy.experiment``
     - Use the same defaults as ``split``

``LPOSeen`` raises ``InvalidInputError`` if it cannot meet the requested sizes. For example,
with all four pairs of two samples and two drugs, two folds and a positive validation
ratio leave only one training pair per fold. One pair cannot cover both samples and drugs.

When a draw lacks training coverage, ``LPOSeen`` uses integer programming to find a
feasible assignment. This can take longer on sparse data. Feasible assignments are
not sampled uniformly and the solver can choose a different one across versions.
The saved masks preserve the exact split (see :ref:`how-to/load_and_split:Save and reload folds`).

Each fold records where it comes from, in these fields:

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Field
     - Content
   * - ``split_mode``
     - The split mode
   * - ``fold_index``
     - Position of the fold in the list
   * - ``n_splits``, ``validation_ratio``, ``random_state``
     - The number of folds of the split and the ``validation_ratio`` of ``split``; ``seed`` is recorded as
       ``random_state``
   * - ``quality``
     - The curve-quality rule of the split, as written by ``CurveQuality.to_metadata()``: a
       mapping from each threshold that is set to its value, such as ``min_abs_fold_change``
       ``0.45``; empty for ``CurveQuality.off()``
   * - ``measure``
     - The response measure of the split, such as ``LN_IC50``. A run on the fold trains and scores on
       this measure, whichever measure the dataset is set to
   * - ``test_study``
     - ``LStO`` only: the name of the study the fold tests on
   * - ``support_digest``
     - ``LPOSeen`` checks the ordered sample, source sample and drug IDs against this checksum before fitting
   * - ``labels``
     - What a custom splitter records about the fold beyond these fields, such as its position in a grid; empty
       for the built-in modes

``Fold.digest`` is the first 12 characters of the SHA-256 of the train, test and validation masks; a run's
``fold_id`` is that digest. In ``LStO`` folds ``n_splits`` is the number of studies. A fold of a robustness test also has
``robustness_repeat``. Folds are ordered by study name. The
sample IDs of a concatenated dataset are ``<study>::<sample_id>``, so a cell line measured in
two studies is two samples, one per study, and the test study's cell lines may appear in training
under the other studies' prefixes.

``drevalpy split DATASET MODE -o OUTPUT_DIR`` writes one ``fold_<i>.npz`` per fold with the
boolean arrays ``train``, ``test`` and ``val``, and two JSON entries: ``pair_seeds``, the pair-order seed of each mask, and
``_metadata``, the JSON of the fields above.

Randomization tests
-------------------

A randomization test trains a model with some of its views shuffled, to show how much the
model depends on them.
``drevalpy.randomization(model, dataset, modes, *, randomization_type="permutation",
seed=42)`` returns the randomized datasets; ``drevalpy experiment --randomization-modes MODE`` runs them.

.. list-table::
   :header-rows: 1
   :widths: 20 12 68

   * - Randomization mode
     - Views of
     - Datasets produced
   * - ``SVRC``
     - samples
     - One per sample view, with only that view randomized
   * - ``SVCC``
     - samples
     - One per sample view, with all other sample views randomized
   * - ``SVRD``
     - drugs
     - One per drug view, with only that view randomized
   * - ``SVCD``
     - drugs
     - One per drug view, with all other drug views randomized

The views come from the model's configuration. ``SVCC`` and ``SVCD`` on a model with a single
view would change nothing, because no other view is left to randomize: such a test is skipped
with a warning and produces no dataset and no run.

A randomized dataset holds the same data as the original. It records which views to randomize,
and a model trained on it randomizes the output of each featurizer that reads one of those views,
leaving the other featurizers alone, inside a concatenation too. The featurizer is fitted on
the real input and runs at its own settings, so ``fingerprints`` tuned to another ``n_bits``
randomizes fingerprints of that length, and a view the featurizer computes, such as a drug
graph from the SMILES, is randomized as well. A featurizer that computes only from the SMILES,
such as ``bpePharmaformer`` and ``smilesTokens``, reads no view, so a model built on it has no
drug view to randomize. A featurizer that reads several views, such as ``molirOmics`` and
``superfeltrOmics``, is randomized as a whole, so a test of one of its views randomizes the others
too, and the model logs a warning. A model with no views, such as ``NaiveMeanEffectsPredictor``, gets no
randomization runs. A mode code that is not in the table raises ``ValueError``.
``drevalpy.experiment`` applies the tests to every model it is given.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Type
     - Effect
   * - ``permutation``
     - The default. Each sample or drug gets the featurizer output of another, its donor, by one
       seeded permutation of the samples or drugs the featurizer can use. A sample or drug has the
       same donor when the model is fitted and when it predicts
   * - ``invariant``
     - Each row of the output (the row of a sample or drug, or of each atom of a graph or
       per-atom matrix) is drawn from a Gaussian with that row's mean and standard deviation
       (at least ``1e-8``), seeded per sample or drug. The bonds of drug graphs are also
       rewired, keeping the degree of every atom

Each randomized dataset has a ``Randomization`` as its ``randomization``, which holds the ``mode``, the ``view``,
the ``type``, the ``views``, the ``root_seed`` and the ``effective_seed``; a model trained on the dataset
randomizes the featurizer output of the ``views`` by the ``type`` and the ``effective_seed``. The effective
seed is derived from the SHA-256 of ``[seed, type, mode, view, sorted views]``, so the same inputs give the
same shuffle. ``seed`` is ``--seed``.

``drevalpy randomization MODEL DATASET MODES... -o OUTPUT_DIR`` takes a registered dataset
name or the path of a ``.h5mu`` file. It writes one file per randomized dataset with
``Dataset.save``, named ``<MODE>__<view>.h5mu``, and prints the number of files. When every test is
skipped it writes 0 files and exits with status 0. ``Dataset.load`` restores the ``randomization`` of
such a file, so ``drevalpy run`` randomizes the same views and records the randomization in the run,
and ``drevalpy aggregate`` keeps those runs apart from the ordinary ones.

Robustness tests
----------------

A robustness test repeats training on the same fold with the order of the pairs shuffled, to
show how much the result depends on it.

``drevalpy.robustness(fold, n_repeats)`` returns ``n_repeats`` copies of a
fold. Copy ``repeat`` has its ``train``, ``test`` and ``val`` pairs shuffled with
``shuffled(seed=repeat)``, for ``repeat`` in ``range(n_repeats)``. The masks stay the same
and its ``robustness_repeat`` is set.

``drevalpy experiment --robustness-repeats N`` runs, for each fold, the original and then the ``N``
variants. ``drevalpy robustness FOLD N -o DIR`` writes the copies of one fold file as ``fold_<i>_repeat_<r>.npz``.

Seeds of a run
~~~~~~~~~~~~~~

The root ``seed`` (``--seed``, default 42) is the same for every run of an experiment, and so
is the seed of the hyperparameter sampler unless ``tuning=Tuning(seed=...)``
(``--tuning-seed``) is given. The random number generators are seeded again before tuning
and before the final fit with a value derived from the root seed and the identity of the run.
That value is the first four bytes of the
SHA-256 of the JSON list ``[seed, model name, dataset name, split mode, fold index, fold id,
randomization, robustness repeat]``. It differs between robustness variants and between
randomization settings of the same fold.

How the runs appear in the results is described in :doc:`results`.
