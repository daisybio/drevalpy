Load a dataset and split it into folds
======================================

.. interface: both

This page shows how to load a built-in dataset or a dataset file, check what it holds, and split
it into cross-validation folds with a split mode. You do not need to split by hand to run an
experiment: ``experiment`` splits for you. Split yourself to inspect the folds, to reuse the same folds
across tools, or to train the folds in parallel; see :doc:`/how-to/run_folds_in_parallel`.

The examples use the simulated dataset, so they run offline. :doc:`/reference/datasets`
describes the file format and the curve-quality filter.

Load a built-in dataset
-----------------------

Built-in datasets are loaded by name. The first load downloads the file into the cache
directory; later loads read it from there. ``drevalpy list datasets`` shows the registered names;
see :doc:`/how-to/list_available`. ``TOYv1`` is a small dataset of 8 MB, well suited to try
this out. ``GDSC1``, ``CTRPv2`` and the other screens are much larger.

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      The command writes the loaded dataset to a file, which you can pass to any command
      that takes a dataset. You can also pass the name itself to ``experiment`` and the other commands that
      take one.

      .. snippet: network

      .. code-block:: bash

         drevalpy load TOYv1 --output toyv1.h5mu

      The command prints:

      .. code-block:: text

         Wrote TOYv1 to toyv1.h5mu

   .. tab-item:: Python
      :sync: python

      .. snippet: network

      .. code-block:: python

         import drevalpy

         toy = drevalpy.load("TOYv1")
         print(toy)

      The call prints:

      .. code-block:: text

         Dataset
             Name: TOYv1
             Samples: 32
             Drugs: 12
             Measure: pEC50
             Measured pairs: 384
             Randomization: None
             Modalities:
                 gene_expression: 32 × 11711
                 mutations: 32 × 2998
                 copy_number_variation_gistic: 32 × 2952
                 proteomics: 32 × 758

Where the downloads go, and how to move them, is in :doc:`/how-to/install` and
:doc:`/reference/environment`. To make your own datasets loadable by name, see
:doc:`/how-to/extend/add_dataset_source`.

Load a dataset from a file
--------------------------

``load`` also accepts the path to an existing ``.h5mu`` file. DrEvalPy has no loader for CSV or
other formats; to turn your own measurements into a dataset file, see
:doc:`/how-to/bring_your_own_data`. This example first writes the simulated dataset to a file
and then loads that file.

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      .. code-block:: bash

         drevalpy synthetic --output toy.h5mu

      Every command that takes a dataset accepts the path as its dataset argument, such as
      ``drevalpy split toy.h5mu LPO --output splits``.

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         import drevalpy

         drevalpy.synthetic().save("toy.h5mu")
         dataset = drevalpy.load("toy.h5mu")
         print(dataset)

      The ``print`` shows:

      .. code-block:: text

         Dataset
             Name: SYNTHETIC
             Samples: 60
             Drugs: 8
             Measure: LN_IC50
             Measured pairs: 456
             Randomization: None
             Modalities:
                 gene_expression: 60 × 16

A file you pass by path is used as it is; otherwise ``load`` looks up a registered dataset name
and downloads it into the cache directory if needed. The resolution order is in
:doc:`/reference/datasets`.

Look inside a dataset
---------------------

The command line has no command that prints a dataset; use Python. A ``Dataset`` gives the
identifiers of its samples and drugs, the tissue of each sample, and the response matrix with
the response measure of every pair, ``LN_IC50`` by default. Unmeasured pairs are ``NaN``.

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      ``drevalpy list datasets`` shows the registered datasets, not their content.

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         print(dataset.sample_ids[:3], dataset.drug_ids[:3])
         print(dataset.sample_meta.head(3))
         print(dataset.response_matrix.shape)

      The calls print:

      .. code-block:: text

         ['SYNTH-000' 'SYNTH-001' 'SYNTH-002'] ['100000' '100001' '100002']
                   tissue
         SYNTH-000   Lung
         SYNTH-001  Blood
         SYNTH-002   Skin
         (60, 8)

Split a dataset into folds
--------------------------

A split mode decides what is held out together. See :doc:`/reference/split_modes` for the
choices. This example holds out whole samples (``LSO``) in 5 folds. Use ``--n-splits`` and
``--validation-ratio`` to change the number of folds and the share of validation data.
``drevalpy experiment`` takes the same options (see :doc:`/how-to/run_experiment`).
The default ``seed`` (``--seed`` on the command line) is 42, so repeating a split gives the same folds.

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      The command takes the path of a ``.h5mu`` file or a registered dataset name, like
      ``run``.

      .. code-block:: bash

         drevalpy split toy.h5mu LSO --output splits

      It writes one file per fold to the ``splits`` directory and prints:

      .. code-block:: text

         Wrote 5 folds to splits

      The directory holds ``fold_0.npz`` to ``fold_4.npz``.

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         folds = drevalpy.split(dataset, "LSO")
         print(len(folds))
         print(folds[0])

      ``split`` returns a list of ``Fold`` objects, one per fold, each with a ``train``, a
      ``test`` and a ``val`` ``SelectionMask``:

      .. code-block:: text

         5
         Fold
             Shape: (60, 8)
             Train: 338 pairs
             Test: 89 pairs
             Val: 29 pairs
             split_mode: LSO
             fold_index: 0
             n_splits: 5
             validation_ratio: 0.1
             random_state: 42
             measure: LN_IC50
             quality: {'min_relevance_score': 1.3010299956639813, 'min_abs_fold_change': 0.45, 'max_ic50_range_factor': 10.0, 'max_ec50_range_factor': 1.0}

Each mask is a boolean matrix of the same shape as the response matrix: samples by drugs. The
three masks of a fold do not overlap. With the built-in split modes, only pairs that pass the curve-quality rule in
:doc:`/reference/datasets` are in any mask, so the three counts can add up to less than the
number of measured pairs. The rule is the default one unless you pass ``quality=`` to ``split``
(``CurveQuality.off()`` keeps every measured pair). On the command line, ``drevalpy split``
has ``--no-quality-filter``, ``--min-relevance-score`` and ``--min-abs-fold-change``.

Only pairs that have the response measure are split, so the folds depend on it. ``--measure``
on the command line and ``dataset.with_measure(...)`` in Python choose it, and the fold records it under
``measure``. ``drevalpy.run`` trains on the measure its fold records; see
:ref:`how-to/run_experiment:Choose the response measure`.

Check a fold
------------

The fold above holds out samples, so no test sample may occur in the training pairs. The check
uses the sample index of each pair in a mask:

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      The command line has no check command. Use the Python tab, which reads the ``.npz`` files
      written above with ``Fold.load("splits/fold_0.npz")``.

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         fold = folds[0]
         train_samples = set(dataset.sample_ids[fold.train.pairs[:, 0]])
         test_samples = set(dataset.sample_ids[fold.test.pairs[:, 0]])
         print(len(train_samples), len(test_samples), train_samples & test_samples)

      The ``&`` is the overlap, which is empty:

      .. code-block:: text

         44 12 set()

DrEvalPy also validates every fold when it creates it and raises ``SplitValidationError`` if a
fold leaks.

Under ``LPO``, the same source sample and drug cannot occur as a pair in two parts
of a fold. Either entity can still be absent from training. Use ``LPOSeen`` to
require both in training for every validation and test pair. The splitter warns
if some pairs can only be used for training (see :doc:`/reference/split_modes`).

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      .. code-block:: bash

         drevalpy split toy.h5mu LPOSeen --output seen

      Use Python to check existing folds.

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         from drevalpy.data.splitters import pairs_without_training_support

         for mode in ("LPO", "LPOSeen"):
             for lpo in drevalpy.split(dataset, mode):
                 held_out = lpo.val | lpo.test
                 samples, drugs = pairs_without_training_support(dataset, lpo.train, held_out)
                 print(mode, lpo.fold_index, len(samples | drugs), "of", len(held_out), "held-out pairs")
                 samples, drugs = pairs_without_training_support(dataset, lpo.train_val, lpo.test)
                 print(len(samples | drugs), "of", len(lpo.test), "test pairs after refitting")

      The union counts each measurement once even if both the sample and
      the drug are absent from training. On concatenated data, samples match
      by ``source_sample_id`` and each study's measurements count separately.
      The second check assumes the fit uses all training and validation pairs.
      For early stopping or model-specific filtering, pass the actual fitting mask.

Save and reload folds
---------------------

A saved fold indexes pairs by position. Reuse it only with the same sample and drug
IDs in the same order and the same ``source_sample_id`` grouping. Split again if
the set of usable pairs changes, for example when a response becomes missing or
fails the curve-quality rule. Before fitting, ``LPOSeen`` checks these IDs and usable
pairs against the saved fold. The diagnostic above checks only the masks you supply.

Each fold fits in a small ``.npz`` file.

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      ``drevalpy split`` already saved them. :doc:`/how-to/run_folds_in_parallel` passes
      them to ``drevalpy run``.

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         from drevalpy.types import Fold

         fold.save("fold_0.npz")
         print(Fold.load("fold_0.npz").digest)

      .. code-block:: text

         35d304f70093

The ``digest`` identifies the exact masks, and DrEvalPy stores it as the ``fold_id`` in the results of every
model that ran on the fold.
