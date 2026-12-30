Run a cross-study evaluation
============================

.. interface: both

A cross-study evaluation trains a model on the pairs of some studies and tests it on a study it has
never seen. DrEvalPy does this in two steps: ``concat`` joins the datasets of several studies into
one dataset, and the ``LStO`` split mode (leave one study out) holds out one study per fold. This
page shows both steps, how to score each study separately, and what to watch for when the studies
measured the response on different scales. For what ``LStO`` guarantees, see
:doc:`/reference/split_modes`; for why a cross-study score differs from a within-study one, see
:doc:`/explanation/evaluation_design`.

The runnable examples build two small studies with ``drevalpy.synthetic(name=...)``, so they work
offline. The registered datasets (GDSC1 and GDSC2) are marked as network snippets; they download
data and need several gigabytes of memory (see `Plan the memory`_).

Combine the datasets of several studies
---------------------------------------

``concat`` takes two or more datasets, one per study, and returns one dataset. Each input is a
study, named by its dataset name, so the names must be distinct and must not contain ``::``. Every
sample becomes one row per study with the ID ``<study>::<sample_id>``, so a sample measured in
both studies is kept twice, once under each prefix. ``obs`` gains the columns ``study`` and
``source_sample_id``. The drug columns are the union of the drug IDs, and a pair that a study did
not measure stays empty. The result is an ordinary dataset: every command and function that takes
a dataset takes it.

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      ``drevalpy concat`` takes the datasets (registered names or ``.h5mu`` paths) and the
      output path. The command prints the name of the result, which is the input names joined
      by ``+``; ``--name`` overrides it.

      The offline examples write two small synthetic studies first. Each needs its own
      ``--name``, because the name becomes the study:

      .. code-block:: bash

         drevalpy synthetic --name SCREEN_A --output screen_a.h5mu
         drevalpy synthetic --name SCREEN_B --seed 1 --output screen_b.h5mu
         drevalpy concat screen_a.h5mu screen_b.h5mu --output studies.h5mu

      The registered studies are given by name:

      .. snippet: network

      .. code-block:: bash

         drevalpy concat GDSC1 GDSC2 --output gdsc1_gdsc2.h5mu

   .. tab-item:: Python
      :sync: python

      ``drevalpy.data.concat`` takes a list of datasets. The second study here leaves 30% of its
      pairs unmeasured, so the two studies cover different pairs of the same underlying screen,
      the way two agreeing screens would.

      .. code-block:: python

         import drevalpy
         from drevalpy.data import concat

         screen_a = drevalpy.synthetic(name="SCREEN_A")
         screen_b = drevalpy.synthetic(name="SCREEN_B", missing_fraction=0.3)
         combined = concat([screen_a, screen_b])
         print(combined)
         print(combined.mdata.obs[["study", "source_sample_id"]].head(3))

      .. code-block:: text

         Dataset
             Name: SCREEN_A+SCREEN_B
             Samples: 120
             Drugs: 8
             Measure: LN_IC50
             Measured pairs: 792
             Randomization: None
             Modalities:
                 gene_expression: 120 × 16
                                 study source_sample_id
         SCREEN_A::SYNTH-000  SCREEN_A        SYNTH-000
         SCREEN_A::SYNTH-001  SCREEN_A        SYNTH-001
         SCREEN_A::SYNTH-002  SCREEN_A        SYNTH-002

      The inputs are not changed. ``combined`` is a dataset like any other, so it can be saved
      with ``combined.save("studies.h5mu")`` and loaded again.

      The registered studies are loaded by name first:

      .. snippet: network

      .. code-block:: python

         gdsc1_gdsc2 = concat([drevalpy.load("GDSC1"), drevalpy.load("GDSC2")])

``concat`` is strict about what the studies share, because a mismatch would silently mix columns
that mean different things. It raises ``ValueError`` if

- fewer than two datasets are given, or two have the same name;
- an input is a randomized dataset, or already has a ``study`` or ``source_sample_id`` column;
- one drug ID has two different SMILES strings in the inputs (the message says to use curated
  files that share the ID);
- a view has different feature names in two studies (the default ``join="exact"``), or the
  units of a view differ.

Not every pair of registered datasets shares its expression features. ``GDSC1`` and ``GDSC2`` hold the
Cell Model Passports RNA-seq, with RSEM expected counts, and the GDSC1000 microarray as a second view,
``gene_expression_microarray``. ``CTRPv1``, ``CTRPv2`` and ``CCLE`` hold the Broad's CCLE RNA-seq, with
RNA-SeQC read counts, under a different gene annotation, and ``BeatAML2`` and ``PDX_Bruna`` have units of
their own. ``concat`` therefore joins ``GDSC1`` with ``GDSC2``, and ``CTRPv1``, ``CTRPv2`` and ``CCLE``
with each other, but refuses ``GDSC2`` with ``CTRPv2``: the gene names differ, and with
``join="inner"`` the units of the counts layer.

The drug views and embeddings in ``response.obsm`` and ``response.varm``, precomputed drug views
included, are not carried over; ``concat`` warns and the featurizers compute them again from the
combined views.

A study-comparable AUC
----------------------

Studies test a drug over different concentration ranges, so the ``AUC`` layers of two studies do not
measure the same thing. When every input carries the curve layers ``pEC50`` (in ``X`` or as a layer),
``slope``, ``front``, ``back``, ``min_concentration`` and ``max_concentration`` (µM), ``concat`` adds the layer
``AUC_shared`` and the drug columns ``auc_shared_low`` and ``auc_shared_high`` (µM). For each drug, every
study that has it contributes the median of its curves' lowest and of their highest tested concentration;
the lower bound is the largest of the minima and the upper bound the smallest of the maxima. ``AUC_shared``
is the area under each fitted curve over that range, normalised by its width in log10 units, so it is
comparable across studies. It is NaN where the studies share no range (``auc_shared_low >= auc_shared_high``),
where the drug has no finite range, or where a curve parameter is NaN. If an input lacks one of the
layers, ``concat`` skips all three additions with one warning that names the missing layers.
``AUC_shared_error`` is its delta-method standard error from the parameter errors (``*_error``) and
covariances (``cov_*``), skipped with one warning if an input lacks them; it grows where a study's
curves are extended past the range they were tested at.

Each input's ``AUC_harmonized`` is the within-study counterpart: every curve of a drug over that study's
median range (see :doc:`/reference/datasets`). Those ranges differ between studies, so ``concat`` drops
the ``AUC_harmonized`` and ``AUC_harmonized_error`` layers, the ``auc_harmonized_low`` and
``auc_harmonized_high`` drug columns and the same columns of ``uns["replicate_fits"]``, and logs that it
did.

Keep only the shared features
-----------------------------

When the studies measured different feature sets, for example different gene panels, ask for the
shared features with ``join="inner"`` (``--join inner`` on the command line). A view that only
some of the studies have is dropped with a warning. A unit mismatch still raises.

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      .. snippet: network

      .. code-block:: bash

         drevalpy concat CTRPv2 CCLE --output ctrpv2_ccle_shared.h5mu --join inner

   .. tab-item:: Python
      :sync: python

      The third study here measured only the first 12 genes of the first study's view. The default ``join="exact"``
      refuses it, naming the view, the two studies and some of the missing features:

      .. code-block:: python

         from drevalpy.plugin import FeatureSource

         genes = FeatureSource(screen_a, "sample").feature_names("gene_expression")
         narrow = drevalpy.synthetic(name="SCREEN_C", feature_names=genes[:12])
         try:
             concat([screen_a, narrow])
         except ValueError as error:
             print(str(error).split(" (e.g.")[0])
         shared = concat([screen_a, narrow], join="inner")
         print(shared.name, shared.mdata["gene_expression"].shape)

      .. code-block:: text

         View 'gene_expression' has different feature names in SCREEN_A and SCREEN_C: 11640 features of SCREEN_A missing in SCREEN_C
         SCREEN_A+SCREEN_C (120, 12)

Leave one study out
-------------------

``LStO`` makes one fold per study. The fold tests on every pair of that study and trains on the
pairs of the other studies, so the number of folds is the number of studies. The validation set, used for tuning and
early stopping, is a random share of the training pairs. Pass the combined dataset to ``experiment``. In Python, you can
also pass several datasets and let ``experiment`` concatenate them:

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      The command takes one dataset, so write the combined dataset with ``concat`` first, as above,
      and give the file:

      .. code-block:: bash

         drevalpy experiment NaiveDrugMeanPredictor NaiveMeanEffectsPredictor studies.h5mu LStO \
             --output results_lsto --no-tuning

   .. tab-item:: Python
      :sync: python

      ``experiment`` takes the dataset, a registered name, or a list of them.

      .. code-block:: python

         from drevalpy import ModelSpec

         models = [ModelSpec.from_name(name) for name in ["NaiveDrugMeanPredictor", "NaiveMeanEffectsPredictor"]]
         results = drevalpy.experiment(models, combined, "LStO", tuning=None)
         print(results)

      .. code-block:: text

         ExperimentResult
             Dataset: SCREEN_A+SCREEN_B
             Split mode: LStO
             Normalized by: None
             Models: 2
                 NaiveDrugMeanPredictor (2 folds): MSE=4.1666, RMSE=2.0411, MAE=1.6538, R^2=0.7089, Pearson=0.8420, Spearman=0.8450, Kendall=0.6833
                 NaiveMeanEffectsPredictor (2 folds): MSE=3.6610, RMSE=1.9134, MAE=1.5379, R^2=0.7442, Pearson=0.8627, Spearman=0.8670, Kendall=0.6834

      ``drevalpy.experiment(models, [screen_a, screen_b], "LStO")`` gives the same result. A list of one
      dataset is used as it is, so a dataset that is already a concatenation can be passed in a list.

The folds are ordered by study name, so with GDSC1 and GDSC2 fold 0 tests on GDSC1. With three
studies, each fold trains on two and tests on one. ``LStO`` raises ``KeyError`` on a dataset
without a ``study`` column (the message points to ``concat``) and ``ValueError`` with fewer than
two studies. The built-in split modes apply the curve-quality rule; see
:doc:`/reference/datasets`.

Test only source samples and drugs seen in training
---------------------------------------------------

Use ``LStOSeen`` to ask how well a model transfers to another study when both the sample and
the drug have training measurements. It keeps the ``LStO`` training and validation sets for the
same seed. A test pair qualifies when its ``source_sample_id`` and its drug ID each occur in at
least one training pair after quality filtering and the validation draw. They can occur in
different studies. A validation measurement alone cannot provide support.

For example, training on A with drug X and B with drug Y allows both A with Y (a new pair)
and A with X (a repeat measurement) in the held-out study. The study stays separate in both
cases. Check that the input studies use the same identifiers for the same samples and drugs.
The model still receives study-prefixed sample IDs. Before prediction, the run checks
support again on the labelled pairs passed to the final predictor after feature filtering.
This includes validation pairs used for refitting and excludes early stopping. For a
single-drug model, the check pools all drugs. If any test pair loses support, that run
fails and reports how many test pairs lost support on each side. The test set stays
common to all models. A predictor can still discard data internally or return a
non-finite prediction. If feature coverage differs, define one common set of usable
measurements before splitting and report how many you excluded.

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      .. code-block:: bash

         drevalpy split studies.h5mu LStOSeen --output seen_folds

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         for fold in drevalpy.split(combined, "LStOSeen"):
             print(fold.test_study, len(fold.test), "of", fold.target_pairs)

The splitter warns when it removes pairs and raises an error if any study has no eligible
test pairs. Report the retained fraction for each study. A small subset can favor frequently
measured samples or drugs and can change with the validation draw. Compare models on the
same folds. See :doc:`/reference/results` for saved coverage counts. Use ``LStO`` to
score the full study. A final model holds out no study and independent predictions
still cover the requested grid.

Read the score of each study
----------------------------

Under ``LStO`` and ``LStOSeen`` every fold has exactly one test study. The name of the
test study is in the identity of the run, and the metrics of the fold are the scores on that
study:

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      The command line prints one row per model, averaged over the folds. To see each study,
      load the saved results in Python with ``drevalpy.types.results.ExperimentResult.load("results_lsto")`` and read
      the folds as in the Python tab.

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         for model in results.models:
             for run in model.runs:
                 print(model.model_name, run.identity.test_study, round(run.metrics["Pearson"], 3))

      .. code-block:: text

         NaiveDrugMeanPredictor SCREEN_A 0.845
         NaiveDrugMeanPredictor SCREEN_B 0.839
         NaiveMeanEffectsPredictor SCREEN_A 0.863
         NaiveMeanEffectsPredictor SCREEN_B 0.862

``--group-by study`` on the command line and ``summary_table(group_by="study")`` in Python compute
each metric within every study of a fold, then average. The study of a pair is the ``<study>::``
prefix of its sample ID. Under either study split mode a fold has one test study, so this equals the pooled
summary. The grouping pays off when a split mode mixes studies in the test set, such as ``LPO`` on
the concatenated dataset:

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      .. code-block:: bash

         drevalpy experiment NaiveDrugMeanPredictor NaiveMeanEffectsPredictor studies.h5mu LPO \
             --output results_lpo_studies --no-tuning \
             --group-by study

      The extra table has one row per model and, in brackets, the number of studies scored.

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         lpo = drevalpy.experiment(models, combined, "LPO", tuning=None)
         by_study = lpo.summary_table(group_by="study")
         print(by_study["Pearson"].round(4).to_dict())
         print(lpo.summary_group_counts("study").loc["NaiveDrugMeanPredictor", "Pearson"])

      .. code-block:: text

         {'NaiveDrugMeanPredictor': 0.8406, 'NaiveMeanEffectsPredictor': 0.8205}
         2.0

      ``summary_group_counts`` reports how many studies each score is based on. A dataset whose
      sample IDs have no ``<study>::`` prefix has no studies, and the score is ``NaN``.

The HTML report adds a per-study section to the comparison scatter plot for concatenated datasets;
see :doc:`/how-to/make_report`.

Plan the memory
---------------

Both steps hold every study in memory at once. For GDSC1 and GDSC2, ``concat`` peaks at about
2.3 GB and an ``experiment`` of ``NaiveMeanEffectsPredictor`` over the saved result at about 2.1 GB,
before any model-specific cost. Concatenate once, save the file, and give it to ``experiment`` as the dataset when you run several
experiments, rather than concatenating in every process.

Mind the response scale
-----------------------

Studies do not measure the response on the same scale. The registered GDSC1 ``LN_IC50`` values
average about 0.89 and the GDSC2 values about 0.97 (their pEC50 values about 6.14 and 6.31); between
labs the gap is larger, with CTRPv2 at about 1.98 (pEC50 about 5.55). A model trained on one study and
tested on the other predicts on the training scale, so its errors (MSE, RMSE, MAE) and R² contain that offset, and a
low value does not mean the model ranks pairs badly. Compare models on the correlations (Pearson,
Spearman, Kendall), which do not change when a constant is added to the predictions, and read
the error metrics only relative to a baseline run on the same folds, such as
``NaiveMeanEffectsPredictor``.

``--response-transformation`` (``response_transformation`` in Python) scales the response for
scale-sensitive models. It is fitted on the training pairs only, so it does not remove an offset
between the training study and the test study. It does not change what a cross-study score means.
See :doc:`/how-to/run_experiment`.
