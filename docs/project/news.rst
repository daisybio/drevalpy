News
====

.. role:: date
    :class: date

🍫 First model wins the chocolate challenge! :date:`2026-11-03`
-----------------------------------------------------------------
Congratulations to `@jfrog64 <https://github.com/jfrog64>`__, who contributed ``RandomForestAEMolGNet``. It
significantly outperforms the random forest under LCO and performs on par with our best model, EnsembleMF.
The chocolate challenge is therefore updated:

| 1. Add your model to DrEvalPy; see :doc:`/tutorials/own_predictor`.
| 2. Run it on the splits of the leaderboard, with the standalone package or the Nextflow pipeline.
| 3. Let us know your results!
|    3.1. 🎊 If you significantly outperform EnsembleMF under LCO, we will personally send you chocolate 🍫.
|    3.2. 🥺 If you perform significantly worse than the NaiveDrugMeanPredictor, you will have to send us chocolate.

🧬 DrEvalPy 2.0.0 :date:`2026-10-22`
--------------------------------------------------------------
v2 is a rewrite of the interface, not an upgrade in place. It is not released yet:
``pip install drevalpy`` still installs 1.7.0. :doc:`/how-to/migrate/index` maps every 1.x
option, function and model to its v2 counterpart. This entry lists what changed for users.

Breaking changes from 1.6.0
~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **Nothing that 1.x wrote loads in v2.** Re-run experiments and retrain models. Result files,
  splits and saved models are in new formats; a saved model is a ``.zip`` archive of format version 3.
  :ref:`how-to/migrate/index:Which 1.x files still load` lists what each loader says.
- **The command line is one script.** ``drevalpy`` has one subcommand for each task of the Python API, with
  the same name (``drevalpy split`` is ``drevalpy.split``), and the groups ``curation`` and ``list``. The
  17 ``drevalpy-*`` scripts are removed. Options are renamed; see :doc:`/how-to/migrate/cli`.
- **The report takes no dataset.** ``drevalpy report --dataset`` is removed, because the report never
  read the file. A pipeline that still passes it, such as nf-core/drugresponseeval, must drop the flag.
- **The Python API is new.** ``MODEL_FACTORY``, ``drug_response_experiment`` and
  ``DrugResponseDataset`` are replaced by ``ModelSpec``, ``drevalpy.experiment`` and ``Dataset``; see
  :doc:`/how-to/migrate/python`. A 1.x ``DRPModel`` subclass becomes a featurizer and a predictor;
  see :doc:`/how-to/migrate/models`.
- **Importing the package no longer configures logging.** Call ``drevalpy.log.setup_logging()`` to
  see progress and warnings from a script or notebook. The command line does it for you.
- **"Cell line" is "sample"** in every name, as described next.
- **Tuning is a serial Optuna search**, not a grid. Ray and the ``multiprocessing`` extra are
  gone; run folds in parallel with ``drevalpy run`` instead
  (:doc:`/how-to/run_folds_in_parallel`).

Breaking changes for code written against the 2.0 development branch
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

These affect only code, configurations and datasets written for an unreleased 2.0 build.

- **Two spellings for a component in YAML.** A featurizer is a recipe string (``name``,
  ``name[view]``, ``a+b``) or a mapping ``{name, view, featurizers, options, defaults,
  hyperparameter_space}``; a predictor is a name or ``{name, defaults, hyperparameter_space}``.
  The list form, the one-key mapping (``{"pca[methylation]": {n_components: 8}}``,
  ``{elasticNet: {alpha: 0.5}}``) and ``{concatFeaturizers: {featurizers: [...]}}`` raise a
  ``ValueError`` that shows the form to write instead. The new ``defaults`` field sets the default
  of a tunable hyperparameter; ``options`` holds fixed values and may no longer name a tunable one.
  See :ref:`reference/recipes:Featurizer forms in YAML`.
- ``ModelConfig.recipe`` is the full recipe with views and concatenation children, such as
  ``scaledGeneExpression+view[mutations]:fingerprints:neuralNetwork``, and ``drevalpy list
  zoo-presets`` shows it. Result directories are still named after the model.
- **Precomputed features are views.** ``precompute(dataset, featurizer_name, side)`` stores one
  view at the featurizer's default settings and records them under ``uns["precomputed_views"]``;
  ``precompute_all`` takes no ``n_variants``. The ``sample_featurizer_variants`` and
  ``drug_featurizer_variants`` keys are no longer read, and ``Featurizer.storage_key``,
  ``stored_params`` and ``from_stored`` are removed: a featurizer that can be precomputed subclasses
  ``PrecomputableFeaturizer`` (see :ref:`how-to/extend/write_featurizer:Reuse pre-computed features`).
- **Featurizers read data through** ``FeatureSource(dataset, side)``: ``view(name, ids)``,
  ``feature_names(name)``, ``name in source``, ``smiles``, ``graphs``, ``tissue``, ``uns`` and
  ``view_settings``. ``get_view_matrix``, ``get_feature_names``, ``get_metadata`` and
  ``get_entity_view`` are renamed or removed, and ``Dataset.get_sample_features``,
  ``get_drug_features``, ``get_sample_feature_names``, ``get_drug_feature_names``,
  ``get_drug_graphs``, ``get_uns``, ``subset_samples`` and ``subset_drugs`` are removed.
- ``drevalpy.testing.build_synthetic_dataset`` is removed; use ``drevalpy.synthetic``.
- **The curation steps take and return objects, like every other function.** ``drevalpy.curation.plan``,
  ``fit_chunk`` and ``collect`` took file paths and returned nothing; the commands of ``drevalpy curation``
  read and write the files now. ``plan(table, ...)`` takes the well table and the options of ``curate`` and returns
  a ``Plan``, ``fit_chunk(chunk)`` takes a ``Chunk`` and returns its fit as a DataFrame, and ``collect(plan,
  fitted)`` takes the plan and the fits by chunk name and returns the AnnData. ``Plan.save``, ``Plan.load``,
  ``Chunk.save`` and ``Chunk.load`` read and write the plan directory, whose format is unchanged. The ``df``
  parameter of ``curate`` is ``table``, and ``drevalpy curation curate`` and ``plan`` name their argument ``TABLE``
  (``fit-chunk`` ``CHUNK``, ``collect`` ``PLAN_DIR`` and ``FITTED_DIR``). A path to an unsupported table format
  is a usage error of the command, no longer an ``InvalidInputError`` of ``plan``.
- ``LiteratureReference`` requires an ``http(s)`` ``repo_url``, a citation (``citation_text`` or
  ``citation_doi``) and ``deviations``. Registered classes no longer carry ``description``,
  ``tags`` or ``registry_name`` attributes; read them with ``registry.metadata(name)``.
- **DrugGNN is not a literature model.** It is a simple GCN baseline inspired by GraphDRP, so its
  predictor moved out of the literature package to ``drevalpy.components.predictors.druggnn`` and has
  no ``reference``. The predictor ``drugGNN`` and the preset ``DrugGNN`` keep their names.
- Registries are imported from ``drevalpy.registry``: ``drevalpy.data.dataset_registry``,
  ``drevalpy.data.splitter_registry``, the registry names in ``drevalpy.data.datasets`` (only
  ``load`` stays) and in ``drevalpy.data.splitters`` (only ``observed_mask`` stays) are removed, as
  are ``DatasetRegistry.builtin_sources``, ``builtin_datasets``, ``custom_sources``,
  ``source_names``, ``unregister_dataset`` and ``unregister_source``. The built-in splitters
  live in ``drevalpy.data.splitters.builtins``, and the built-in split modes are listed as LDO, LSO,
  LPO, LStO, LTO. ``register_splitter(validation=...)`` takes the names of ``Validation``, not ``"LCO"``.
  ``curve_quality_mask`` is removed in favour of ``CurveQuality(...).mask(dataset)``.
- **Registration is spelled the same in every registry.** ``register_featurizer``,
  ``register_predictor``, ``register_splitter`` and ``register_visualization`` take ``description=``
  as a keyword and ``replace=``. Split modes have no aliases, so ``aliases=`` of ``register_splitter``
  and ``drevalpy.registry.splitter.canonical`` are removed. ``get_featurizer`` is
  ``drevalpy.registry.featurizer.get``, a zoo preset is ``drevalpy.models.zoo.get``
  (not ``get_zoo_config``), ``drevalpy.models.zoo.load_external_zoo_file`` raises for a name that is
  taken by a different preset unless it is called with ``replace=True``, and the dataset functions ``register_source`` and
  ``register_dataset`` of ``drevalpy.registry.dataset`` are the methods ``register_source`` and
  ``register`` of ``dataset_registry``. ``Validation`` is an enum, and ``drevalpy.cli`` no longer
  writes ``final-model/metadata.json``.
- ``ModelInputBatch`` is now ``PredictorInput``, ``ResponseBatch`` is ``ResponseTable``,
  ``FeaturizerResult`` is ``FeaturizerOutput``, and ``build_synthetic_batch`` in
  ``drevalpy.testing`` is ``build_synthetic_input``. The three data modules moved out of
  ``drevalpy.types.data.batch`` to ``drevalpy.types.data`` (``feature_block``,
  ``predictor_input``, ``response_table``), and ``BlockSpec`` moved next to
  ``FeatureFormat`` in ``drevalpy.types.data.feature_format`` with
  ``FeatureFormat.NUMERIC_MATRIX`` as its default format. ``FeaturizerOutput`` no longer takes a
  ``projection`` argument (``matrix`` concatenates entity-aligned numeric blocks in order),
  ``PredictorInput.early_stopping_response`` is ``stopping``, a ``PredictorInput`` of its own over the same entity tables, and ``graph_feature_block``,
  ``numeric_feature_block``, ``ragged_feature_block``, ``global_feature_block`` and
  ``merge_feature_blocks`` are removed in favour of ``FeatureBlock(values, ...)``.
  ``drevalpy.evaluation.GroupBy``, ``SelectionMask.__and__``, ``__invert__`` and ``sum()``, and
  ``ModelResult.n_runs`` are removed.
- **``SplitMasks`` is now ``Fold`` and ``SplitMask`` is ``SelectionMask``**, in
  ``drevalpy.types.data.fold`` and ``drevalpy.types.data.selection_mask``. Parameters that take a fold
  are called ``fold``: ``drevalpy.run(..., fold, ...)``, ``drevalpy.robustness(fold, n_repeats)``
  and the ``FOLD`` argument of ``drevalpy run``.
- **A fold, a run and a randomization are typed.** ``Fold.metadata`` is replaced by the fields
  ``split_mode``, ``fold_index``, ``fold_id``, ``n_splits``, ``validation_ratio``, ``random_state``,
  ``measure``, ``quality``, ``test_study`` and ``robustness_repeat``, which the fold file stores as
  before, without ``dataset``; the digest of the masks is ``Fold.digest``, and ``fold_id`` is the one
  ``split`` recorded. ``RunResult`` holds one ``identity`` (a ``RunIdentity``) instead of ``model_name``,
  ``dataset_name``, ``split_mode``, ``fold_index``, ``fold_id``, ``randomization`` and ``fold_metadata``,
  and an ``execution`` record; the identity is stored once in the run file and ``run_id``, ``run_key`` and
  ``RunIdentity.provenance`` are removed. ``ModelResult(runs)`` takes its model and dataset name from the
  runs. A randomization is a ``Randomization`` (mode, view, type, replaced views and seeds) set when
  ``Dataset.with_randomization`` makes the dataset, and ``Dataset.randomization_provenance`` is removed;
  ``select_runs(randomization=...)`` still takes ``(mode, view)``. Run files, fold files and
  ``failures.json`` written by an earlier 2.0 build do not load.
- **A run trains on the measure of its fold.** ``drevalpy run`` has no ``--measure`` option, since the
  fold records the measure it was split on.
- **Hyperparameter values are checked against the search space.** A ``default``, and every value
  given to ``with_hyperparameters`` or ``DRPModel``, must lie in the entry's range or choices;
  ``fixed`` entries take any value. Before, any value was accepted. Pass ``check_values=False`` to
  use a value outside the space on purpose. The EnsembleMF preset declares its own fingerprint
  space, with ``n_bits`` from 256 to 2048, so its 256-bit default lies inside it.
- ``evaluate`` returns ``{}`` when no pair can be scored, instead of a ``NaN`` per metric.
- ``HPOConfig`` is removed; the tuning settings are the ``tuning=Tuning(...)`` argument of ``experiment``,
  ``run`` and ``final_model``, and the ``--tuning``, ``--tuning-metric``, ``--tuning-trials`` and
  ``--tuning-seed`` options.
- The ``SRMF`` hyperparameter ``n_features`` and the ``Precily`` hyperparameter ``seed`` are
  removed; neither was used.
- **Curation reads the replicate hierarchy.** In ``curate``, the ``replicate`` column of the
  input labels one dose series of a pair within its experiment, such as a plate, instead of
  numbering extra measurements of one curve; the pooled fit still uses every series. The new
  optional columns ``experiment`` (one independently seeded culture) and ``position`` (the well
  order, which splits a series whose every dose repeats k times into k series) complete it. Any
  other column raises ``InvalidInputError`` unless it is listed in ``metadata=``. See
  :ref:`how-to/bring_your_own_data:Prepare the dose-response table`.
- **Curation skips short series.** A series with fewer than ``min_doses`` distinct doses
  (default 4) is fitted neither in the pooled curve nor on its own.
- **Curation runs in local processes.** ``curate(executor=...)`` is removed: the chunks are
  fitted in ``max_workers`` local processes. Large screens run on a cluster through the
  Nextflow pipeline ``drevalpy/curate``; see :doc:`/how-to/curate_at_scale`.
- **Curation is a command group.** ``drevalpy curate INPUT OUTPUT`` is now
  ``drevalpy curation curate INPUT --output OUTPUT``.
- **A saved model records its response measure.** The model archive is format version 3, so
  models saved by an earlier 2.0 build must be retrained. The fold key of a run's identity includes the
  measure.
- **Splits of concatenated datasets group by source sample.** Under LSO a fold keeps all rows
  with one ``source_sample_id`` together, and under LPO all pairs of one (source sample, drug), so
  a sample measured in two studies is never in both training and test. The split validators check
  the same groups. Folds of a dataset that is not concatenated do not change.
- **The early-stopping set is cut along the split mode.** A model that stops early watches a
  seeded 25 % of the validation groups of the split mode (samples under LSO, drugs under LDO,
  tissues under LTO, (sample, drug) pairs under LPO and LStO) instead of the first 25 % of the
  validation pairs. These groups are left out of the rest of the validation set and of the final
  training set, and the split validators check all four parts. A validation set with fewer than
  two groups raises ``InvalidInputError`` when a model stops early, since it needs at least two
  validation groups; ``run(validation_ratio=...)`` and ``drevalpy experiment --validation-ratio`` (0.1 by
  default) raise their number. Scores of
  the models that stop early can change, and ``Fold.early_stopping_mask`` is removed. See
  :doc:`/explanation/training_lifecycle`.
- **Single-drug models are rejected under LDO.** They fit one model per drug and cannot predict
  a held-out drug, so ``experiment`` and ``run`` raise ``InvalidInputError`` before any fit.
- **Importing drevalpy leaves the thread settings alone outside macOS.** ``OMP_NUM_THREADS``,
  ``OPENBLAS_NUM_THREADS``, ``MKL_NUM_THREADS`` and ``VECLIB_MAXIMUM_THREADS`` default to 1 only on
  macOS, where XGBoost can crash without them. Elsewhere torch and the other native libraries are
  no longer made single-threaded.
- **NaN test predictions are reported.** A run that predicts NaN for some test pairs logs a
  warning with their number, and a run with NaN for more than 20 % of the test pairs with a finite
  response raises ``NaNPredictionError`` from ``drevalpy.errors`` instead of being scored on the
  rest; ``experiment`` records it as a failure. ``RunResult.n_scored`` is the number of pairs the scores
  use. See :ref:`reference/metrics:Missing and degenerate input`.
- **Stress tests reuse the tuned hyperparameters.** Randomization and robustness runs no longer
  tune: each is fitted with the best hyperparameters of the original run on the same fold, so the
  search runs once per fold and the stress-test runs have no trials. When the original run fails,
  its stress-test runs are recorded as failures. See :doc:`/how-to/run_stress_tests`.
- **The normalization reference is never transformed.** ``NaiveMeanEffectsPredictor`` trains on
  the untransformed response in ``drevalpy.run`` and ``drevalpy run`` too, as it already did
  in ``experiment``, so split + ``run`` + ``aggregate`` gives the same normalized metrics as ``experiment``.
- **A run saves each result as it finishes and resumes from its output directory.** With
  ``output_dir`` (``--output``), ``experiment`` writes each run as soon as it is fitted, and a later
  ``experiment`` with the same settings loads the runs on disk instead of fitting them again; failed runs
  are retried. The dataset is identified by its name and measure, so pass ``--overwrite`` after
  changing its content under the same name. A directory holding runs of other settings raises
  ``OutputDirectoryConflictError`` unless ``overwrite=True`` (``--overwrite``) deletes them first;
  ``overwrite`` deletes only the files drevalpy wrote, and a directory of other files is refused.
  Run files are named after their fold and stress test instead of ``fold_<i>.npz``. See
  :ref:`how-to/run_experiment:Resume a killed run`.
- **A function takes loaded objects; its command reads the files.** Every command is its function with the
  files read for you, and a function writes nothing but the one directory of ``experiment``.
  ``drevalpy.report(experiment, *, title, reference_model)`` returns a ``Report`` and takes no
  ``output_dir`` or path: write it with ``report.save(directory)``, and load a saved experiment with
  ``ExperimentResult.load`` first. ``drevalpy.visualization.report.create_report`` is gone; ``drevalpy.report``
  leaves MultiQC's global state alone until ``Report.save``. ``drevalpy.aggregate(runs, *, failures)`` takes ``RunResult``
  objects, not paths; read the files with ``RunResult.load``. ``drevalpy.concat`` takes datasets, names or
  ``.h5mu`` paths.
- **``drevalpy.split`` takes keywords and no ``measure``.** ``split(dataset, mode, *, n_splits, validation_ratio,
  seed, quality)``: ``n_splits``, ``validation_ratio`` and ``seed`` are no longer positional, and the
  ``measure`` parameter is removed. Write ``split(dataset.with_measure("AUC"), mode)``; the command keeps
  ``--measure``.
- **``drevalpy experiment`` takes the models as arguments.** ``drevalpy experiment MODEL... DATASET SPLIT_MODE``
  replaces the repeatable ``--model`` (``-m``) option, and the ``-S/-D/-P`` grid needs no model. The new
  ``--on-error record|raise`` is ``experiment(on_error=...)``.
- **``drevalpy describe`` prints either the table or the TSV.** With ``--output FILE`` it writes only the
  TSV, and ``--output -`` puts only the TSV on stdout; it no longer prints the table to stderr or a
  ``Wrote`` line.

Samples instead of cell lines
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Datasets can hold organoids, patient-derived xenografts and primary patient cells, so every name
that said "cell line" now says "sample".

- ``cell_line_ids`` is ``sample_ids``, the ``cell_line_featurizer`` key of a model configuration
  and of zoo files is ``sample_featurizer``, ``cell_line_views`` is ``sample_views``,
  ``drevalpy list cell-line-featurizers`` is ``drevalpy list sample-featurizers``, and
  ``n_cell_lines=`` of the synthetic dataset builder is ``n_samples=``.
  ``NaiveCellLineMeanPredictor`` is ``NaiveSampleMeanPredictor``.
- The split mode leave-cell-line-out (LCO) is renamed leave-sample-out (LSO). ``LCO`` is not
  accepted any more; write ``LSO``, for example in ``drevalpy experiment DATASET LSO``.
- A dataset needs a unique observation index and a ``tissue`` column. The columns
  ``cellosaurus_id`` and ``cell_line_name`` are optional and only make sense for datasets whose
  samples are cell lines. See :doc:`/reference/datasets`.

Defaults and results that changed
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **The response measure is a choice again, with LN_IC50 as the default, as in 1.x**
  (``LN_IC50_curvecurator`` there). A dataset without an ``LN_IC50`` layer trains on the pEC50
  in ``X``. ``--measure`` on ``drevalpy experiment``, ``final-model``
  and ``split``
  pick ``pEC50``, ``AUC`` or any other response layer. Call ``Dataset.with_measure(name)`` and
  pass the result to ``drevalpy.experiment``, ``train`` or ``run``. ``Dataset.measure`` and
  ``Dataset.measures()`` read it. The curve-quality
  rule does not change with the measure. Folds, results (``RunIdentity.measure``,
  ``ExperimentResult.measure``) and fitted models (``DRPModel.measure``) record it, and the
  leaderboard subtitle shows it. ``drevalpy predict`` scores against the model's measure. See
  :ref:`how-to/run_experiment:Choose the response measure`.
- **The torch models use any accelerator.** The built-in torch components train on a CUDA GPU,
  Apple MPS or another torch backend when torch finds one, not only on CUDA. ``neuralNetwork``
  is no longer pinned to the CPU. The built-in single-drug models, ``molir`` and ``superfeltr``
  among them, stay on the CPU, as in 1.x: they fit many drugs in parallel, each fit is short, and
  ``drevalpy describe`` reports ``none`` for them. Results on an accelerator are not
  bit-identical to results on the CPU. Set ``DREVALPY_FORCE_CPU=1`` to keep everything on the
  CPU; see :ref:`how-to/install:Use a GPU or another accelerator`.
- PyTorch 2.6 or newer is required.
- ``--response-transformation`` defaults to ``none`` in ``drevalpy experiment`` and ``drevalpy run``,
  so the response is not standardized unless you ask for it. The values are ``none``, ``standard``,
  ``minmax`` and ``robust``, plus the 1.x group means ``drug_mean`` and ``drug_tissue_mean``.
- ``ExperimentResult.summary_table`` is a method, not a property. Call ``summary_table()`` for
  the pooled metrics, or ``summary_table(group_by="drug")``, ``"sample"`` or ``"study"``
  to compute each metric within every drug, sample or study and average over the groups.
  ``group_by`` also accepts a sample or drug annotation column of the dataset, such as
  ``group_by="tissue"`` or ``"ncit_class"`` with ``dataset=`` the dataset of the run. A group
  where the data cannot support the metric (too few pairs, or a constant response for a correlation
  or ``R^2``) is skipped for every model alike. A correlation of a constant prediction within a
  group is 0, not undefined, and counts in the mean, so ``NaiveDrugMeanPredictor`` scores 0 per
  drug. ``summary_group_counts`` returns how many groups each value is based
  on. Both return a ``pandas.DataFrame`` with one row per model and one column per metric.
- ``drevalpy experiment`` and ``drevalpy aggregate`` take ``--group-by drug|sample|study`` or the name of a
  sample or drug annotation column such as ``tissue`` and print that table. ``experiment`` reads the annotation
  from its dataset; ``aggregate`` needs ``--dataset``. The report has a second summary table, "Model Summary Table per Drug".
- One ``--seed`` (``seed=`` in Python, default 42) drives the splits, the hyperparameter search,
  the randomization tests and the seeding of every model fit. ``drevalpy split`` and
  ``drevalpy randomization`` take ``--seed`` as well.
- Leaderboard titles state the real number of folds, for example "5-Fold Leave-Sample-Out".
- The standard deviation of a metric across folds is the sample standard deviation (``ddof=1``), and
  ``0`` for a single fold.
- **Saved results store each value once.** The ``metadata.json`` of an experiment directory holds only
  ``normalized_by``, ``models`` and, when ``experiment`` wrote it, the ``settings`` of the run, a model directory has no ``metadata.json``,
  and the dataset name, the split mode and the model name are read from the run files, which load in fold
  order. The
  split mode is always stored under ``split_mode``. :doc:`/reference/results` has the layout.
- **Models use the 1.6.x gene lists.** The sklearn models, ``SimpleNeuralNetwork``, ``DrugGNN``,
  ``PharmaFormer``, ``DIPK``, ``EnsembleMF`` and ``SingleDrugKNN`` read the 867 landmark genes, ``PaccMann``
  its network-propagation list, ``RandomForestAEMolGNet`` the TCGA autoencoder list, and the ``MultiView*``
  models, ``MOLIR`` and ``SuperFELTR`` the lists of their views, instead of every gene of the view. Scores
  differ from a model that reads the whole view. The lists ship inside the package as Parquet files and
  :ref:`reference/datasets:Gene lists` describes them.
- **A missing gene is an error.** If a dataset lacks genes of a list, the featurizer raises an
  ``InvalidInputError`` that names the list, the view and the number of missing genes, instead of silently
  keeping a smaller selection. ``gene_list=None`` (``gene_list_stem`` for ``landmarkGenes``) keeps the whole
  view. ``PDX_Bruna`` and ``BeatAML2`` lack genes of several lists; see :doc:`/how-to/bring_your_own_data`.
- **Default hyperparameters follow 1.6.1** for the sklearn, boosted-tree, neural-network, ``PharmaFormer`` and
  ``SparseGO`` presets, and ``GradientBoosting`` is seeded with ``random_state=42``. The values are in
  :doc:`/reference/hyperparameters`.
- **The DIPK autoencoder and the PharmaFormer scalers are fitted on each training sample once**, not once per
  sample-drug pair, as in 1.6.1. The DIPK autoencoder z-scores every sample on its own, trains for 1000 epochs
  by default, and takes ``lr_autoencoder``, ``patience_autoencoder`` and ``batch_size_autoencoder``.
- **One rule for constant values.** The pooled and the per-group scores treat a vector as constant when
  ``max`` and ``min`` are within ``numpy.isclose`` of each other (``atol=1e-6``), whatever the order of the
  values, and apply one rule:

  - an error metric is ``NaN`` with no pair;
  - ``R^2`` and the correlations are ``NaN`` with fewer than two pairs or a constant response;
  - a correlation of a constant prediction with a varying response is ``0.0``;
  - ``R^2`` of a constant prediction is the usual ``1 - SSE/SST``.

  Two pooled results differ from 1.x: ``R^2`` on a constant response is ``NaN`` (scikit-learn gave
  ``0.0`` or ``1.0``), and a correlation with both sides constant is ``NaN`` (1.x gave ``0.0``).
- **One list of metrics.** ``drevalpy.evaluation.Metric`` lists the metrics; each member is its name
  (``Metric.PEARSON == "Pearson"``) and has a ``.direction`` (``"min"`` or ``"max"``) and a ``.kind``. Each
  metric still calls its scipy or scikit-learn function, now for pooled and per-group scores alike.
  ``evaluate(predictions, response, metrics)`` returns pooled scores and
  ``evaluate_per_group(predictions, response, metrics, labels=...)`` per-group scores. ``AVAILABLE_METRICS``,
  ``MINIMIZATION_METRICS``, ``MAXIMIZATION_METRICS``, ``get_mode``, ``pearson``, ``spearman``, ``kendall``,
  ``is_constant``, ``ranges_are_constant`` and ``CONSTANT_ATOL`` are removed, and ``evaluate`` no longer takes a
  dataset. ``--tuning-metric`` lists the metric names and rejects an unknown one before any data is loaded, and
  the tuning derives the Optuna direction from the metric instead of storing a ``mode``;
  ``drevalpy.models.tuning.validate_hpo_metric`` is removed.
- **The mean-effects baseline works without tissue labels.** ``NaiveMeanEffectsPredictor`` on a dataset with no
  tissue information predicts the dataset mean plus the sample and drug effects.
- **The leaderboard has four panels:** the Pearson correlation (normalized when the report is), the RMSE, the raw
  Pearson correlation and the Pearson correlation within each drug. The normalization reference stays in the
  leaderboard and the critical difference diagram as a baseline row.

New models
~~~~~~~~~~

Five models from the 1.6.x line are zoo presets: ``SingleDrugKNN`` (a nearest-neighbour model per drug with
mRMR feature selection), ``RandomForestAEMolGNet`` (a random forest on DIPK's autoencoder and MolGNet
features), ``EnsembleMF``, ``PaccMann`` and ``SingleDrugMorgoth`` (a MORGOTH multivariate random forest per
drug, which needs the ``morgoth`` extra; see :ref:`how-to/install:Install the MORGOTH extra`). Every 1.6.1
model has a preset of the same name, except ``NaiveCellLineMeanPredictor``, which is
``NaiveSampleMeanPredictor``. The table is at :ref:`how-to/migrate/index:Map 1.x model names to v2`, and
:doc:`/explanation/literature_models` describes ``EnsembleMF``, ``PaccMann`` and ``SingleDrugMorgoth``.

New commands and functions
~~~~~~~~~~~~~~~~~~~~~~~~~~

- ``drevalpy final-model MODEL DATASET --output MODEL_DIR`` trains a final model on all pairs of a
  dataset, and ``drevalpy predict MODEL_DIR DATASET --output FILE`` applies it. In Python they are
  ``drevalpy.final_model`` and the saved ``DRPModel``. See :doc:`/how-to/train_save_load`.
- ``drevalpy --version`` prints the installed version.
- Every task is a Python function and a command of the same name: ``split``, ``robustness``,
  ``randomization``, ``run``, ``aggregate``, ``report``, ``experiment``, ``final-model``, ``predict``,
  ``describe``, ``load``, ``synthetic`` and ``concat``. The command reads its file arguments, calls the function
  with the same parameters and writes what it returns to ``--output`` (``-o``). ``drevalpy robustness FOLD
  N_REPEATS`` writes the shuffled copies of a fold, and ``drevalpy run --original RUN`` makes a run a stress test
  of an original run, which reuses its best hyperparameters and is not tuned, as in ``experiment``.
- ``drevalpy describe MODEL...`` prints the components of each model, whether it uses an
  accelerator, whether it uses early stopping and the licenses of its code and downloaded files.
  ``--output FILE`` writes the same rows as TSV, so a workflow can send the models that use a GPU to
  GPU nodes; see :ref:`how-to/run_folds_in_parallel:Route models to GPU nodes`.
- ``curate(..., replicate_fits=True)`` and ``drevalpy curation curate --replicate-fits`` also fit every
  dose series on its own, into ``uns["replicate_fits"]``, to measure how well replicates agree
  and to compare biological with technical variability. ``metadata=`` (``--metadata COL``,
  repeatable) keeps further columns per series, and ``min_doses=`` (``--min-doses``) sets the
  shortest series that is fitted. See :ref:`how-to/bring_your_own_data:Fit each replicate on its
  own`.
- ``drevalpy curation plan``, ``fit-chunk`` and ``collect`` run a curation as separate steps, and
  ``drevalpy.curation.plan``, ``fit_chunk`` and ``collect`` are the same steps in Python:
  ``plan`` returns a ``Plan`` of ``Chunk`` objects, whose ``save`` writes one self-contained file per chunk,
  ``fit-chunk`` fits one chunk on one core, and ``collect`` assembles the same ``.h5ad`` as ``curate``. Equal chunks are equal files,
  so a workflow manager that caches by content refits only the chunks that changed. The Nextflow
  pipeline `drevalpy/curate <https://github.com/drevalpy/curate>`__ runs these steps on SLURM,
  AWS Batch and other schedulers. ``--max-chunk-size`` sets the number of curves per chunk. See
  :doc:`/how-to/curate_at_scale`.
- A curve that CurveCurator drops no longer stops ``curate``: the pair is missing from the
  result and its series is ``fit_failed`` in the replicate-fits table.
- The response transformations ``drug_mean`` and ``drug_tissue_mean`` subtract the mean of each drug, or of
  each drug and tissue, from the response. ``NaiveMeanEffectsPredictor`` is always fitted on the
  untransformed response.
- ``drevalpy.synthetic()`` and ``drevalpy synthetic --output toy.h5mu`` build a small
  simulated dataset, by default 60 samples, 8 drugs and 6 tissues with a gene expression view.
  It needs no download, and its drugs differ so much in average potency that pooled scores
  look good for models that rank samples poorly.
- Every command that takes a dataset accepts a registered dataset name as well as a file.
- ``drevalpy experiment --n-splits`` (``-n``) and ``drevalpy.experiment(..., n_splits=)`` set the number of
  folds, 5 by default; before, ``experiment`` always made 5. ``drevalpy experiment --validation-ratio`` and
  ``drevalpy.experiment(..., validation_ratio=)`` set the share of validation data, 0.1 by default as
  before.
- ``drevalpy list zoo-presets`` and ``drevalpy list datasets`` show the model presets you can
  pass to ``experiment`` and the datasets you can load by name.
- ``DREVALPY_EXTENSIONS_DIR`` is read by ``load_extensions()`` in Python, not only by the
  command line. It can name several directories, separated by ``:`` on Linux and macOS.
- ``register_source`` and ``register`` of the dataset registry raise ``ValueError`` when the name is already
  registered with a different entry, including a built-in one. Pass ``replace=True`` to
  replace it. Registering an identical entry again does nothing.

Errors and logging
~~~~~~~~~~~~~~~~~~

- A mistake in a command, such as an unknown model name or a missing file, prints
  ``Error: <message>`` and exits with status 1, without a traceback. An unexpected failure still
  shows its traceback.
- The new module ``drevalpy.errors`` holds the library's errors. ``DrEvalError`` is the base class;
  ``UnknownNameError`` (also a ``ValueError`` and a ``KeyError``), ``InputNotFoundError`` (also a
  ``FileNotFoundError``) and ``InvalidInputError`` (also a ``ValueError``) cover the common cases, so
  existing ``except`` clauses keep working.
- ``drevalpy`` takes the global options ``--verbose`` / ``-v`` (debug logging) and ``--quiet`` /
  ``-q`` (warnings only). By default the report logs one line per plot instead of one per model of
  every per-model plot; ``-v`` brings the per-model timings back.
- An unknown featurizer, predictor or split mode name is answered with the closest registered names
  ("Did you mean ...?") before the list of all of them. In a model configuration, a ``view`` written under
  ``options`` raises with the mapping to write instead, and an unknown key of a featurizer or predictor
  mapping lists the keys it accepts and says that featurizer arguments go under ``options`` and predictor
  hyperparameters under ``defaults`` or ``hyperparameter_space``. See :doc:`/reference/recipes`.
- The randomization tests write their datasets to files named ``<mode>__<view>.h5mu``.
- ``drevalpy experiment`` has no short flag for ``--randomization-modes``; repeat the long flag. A
  mode, ``--fit-speed`` or ``--join`` value that does not exist is rejected with the list of valid
  choices (``drevalpy curation curate`` no longer takes ``--fit-type``, since OLS was its only value).
  ``drevalpy synthetic`` prints an error when ``--n-drugs`` is over the number of drugs it
  can simulate.

Cross-study evaluation, component grids and recorded failures
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **Cross-study evaluation.** ``drevalpy.concat`` and ``drevalpy concat`` join the
  datasets of several studies into one dataset. Sample IDs become ``<study>::<sample_id>``,
  ``obs`` gains ``study`` and ``source_sample_id``, and ``join="inner"`` (``--join inner``) keeps
  only the features that all studies share. The new split mode ``LStO`` (leave-study-out) holds
  out one study per fold. ``drevalpy.experiment`` takes a list of datasets and concatenates them, and ``drevalpy experiment``
  takes the file ``drevalpy concat`` writes. ``--group-by study`` and
  ``summary_table(group_by="study")`` score each study separately, and the report adds a per-study
  section to the comparison scatter plot. See :doc:`/how-to/run_cross_study`.
- **Component grids and recipe names.** ``drevalpy experiment -S/-D/-P`` and
  ``drevalpy.models.combinations`` evaluate every valid combination of sample featurizers, drug
  featurizers and predictors, and report the skipped ones with the reason. ``ModelSpec.from_name``,
  ``drevalpy experiment`` and ``drevalpy run`` accept a recipe such as
  ``pca[gene_expression]:fingerprints:ridge`` wherever they accepted a zoo name, and the model is
  named by the recipe. See :doc:`/how-to/evaluate_component_grids`.
- **Recorded failures.** A run that raises no longer aborts the experiment. ``drevalpy.experiment``
  logs a warning, keeps the failure in ``ExperimentResult.failures`` and writes ``failures.json``;
  ``on_error="raise"`` restores the old behavior. ``drevalpy experiment`` prints the failures and exits
  with status 1, and the report has a "Failed runs" table. If every run fails, ``experiment`` raises
  ``ExperimentFailedError``. Each record in ``failures.json`` holds the ``oneHot`` of the failed run
  (model, dataset, split mode, fold, randomization and robustness repeat), the exception type and its message.
- **Stress tests.** A randomization test or a robustness test is a stress test. The number of
  robustness repeats is ``--robustness-repeats`` (``robustness_repeats=``), saved as ``robustness_repeat``;
  1.x called it ``--n_trials_robustness``. Randomizing a graph view keeps the degree of every node.
  See :doc:`/how-to/run_stress_tests`.
- **Curve-quality rule.** ``drevalpy.data.CurveQuality`` describes the rule that ``split`` hands
  to the splitter, with the default unchanged. ``drevalpy experiment`` and ``drevalpy split`` take
  ``--no-quality-filter``, ``--min-relevance-score`` and ``--min-abs-fold-change``, and
  ``CurveQuality.off()`` splits a dataset that has only a pEC50 matrix. Each fold records the rule
  under ``quality``. A splitter takes a required ``quality`` keyword and calls
  ``observed_mask(dataset, quality)``; a splitter without it fails at registration. See
  :doc:`/reference/datasets` and :doc:`/how-to/extend/write_splitter`.
- **Weights & Biases.** ``--wandb-project`` on ``drevalpy experiment`` and ``drevalpy run``, and
  ``wandb_project=`` in Python, log one W&B run per tuning trial and a final run per fold with the
  test metrics.
- **Parallel single-drug models.** ``--n-jobs`` on ``drevalpy experiment``, ``run`` and ``train``, and
  ``n_jobs=`` in Python, fit the per-drug models of ``SingleDrugElasticNet``,
  ``SingleDrugRandomForest``, ``SingleDrugKNN``, ``MOLIR`` and ``SuperFELTR`` in parallel
  worker processes. The results are identical for every value. ``MOLIR`` and ``SuperFELTR`` write
  no default Lightning logs.

Components and imports
~~~~~~~~~~~~~~~~~~~~~~

- ``register_predictor`` and ``register_featurizer`` take ``accelerator``, an
  ``Accelerator`` from ``drevalpy.plugin``: ``NONE`` (the default), ``OPTIONAL`` or ``REQUIRED``.
  A model takes the strongest level of its components, as ``ModelSpec.accelerator``. A model that
  requires an accelerator raises ``DrEvalError`` in ``DRPModel.train`` and ``predict`` when none
  is available. See :ref:`how-to/extend/write_predictor:Declare accelerator use and licenses`.
- ``register_predictor`` and ``register_featurizer`` take ``license``, the SPDX license of the
  code a component was ported from, and ``artifact_license``, that of the files it downloads.
  ``license`` is required with ``reference=``; without it, a component has the license of the
  package that ships it. ``ModelSpec.licenses`` lists the licenses of a model, and
  ``drevalpy list predictors NAME`` and the component tables show them.
- A featurizer subclasses ``Featurizer``, declares the blocks it emits with ``output_blocks``, and is
  registered on one side with ``@register_featurizer(name, side=Side.SAMPLE)`` or ``side=Side.DRUG``.
  Each side has its own featurizer registry; ``oneHot``, ``constant``, ``concatFeaturizers`` and ``view``
  exist on both. A predictor declares what it
  reads on each side as ``sample_inputs`` and ``drug_inputs``: ``Inputs.none()``, ``Inputs.matrix()`` or
  ``Inputs.blocks(...)``. A model whose parts disagree is rejected before training. Fitted components are
  saved by pickling them, so they need no state methods.
- ``SingleDrugPredictor`` in ``drevalpy.plugin`` is the base of a predictor that fits one model per drug:
  a subclass implements ``_fit_drug`` and ``_predict_drug`` on the pairs of one drug, and the base routes
  the pairs, gives each drug its own checkpoint directory, fits the drugs in ``n_jobs`` worker processes
  and predicts NaN for a drug without a model. The built-in single-drug predictors use it, and
  ``drevalpy.components.predictors.single_drug_routing`` is removed. See
  :ref:`how-to/extend/write_predictor:Fit one model per drug`.
- A predictor names the response layers its fit reads, such as ``regulation``, in the class attribute
  ``response_layers``. The fit finds them in ``data.response_layers``, one value per pair and untransformed;
  a layer the dataset lacks is left out, and the mapping is empty at prediction. ``ResponseTable.layers``,
  ``ResponseTable.from_dataset(..., layers=)`` and ``build_synthetic_input(..., response_layers=)`` carry
  them, and the conformance checks pass the predictor's layers. See
  :ref:`how-to/extend/write_predictor:Read response layers`.
- ``PREDICTOR_CHECKS`` in ``drevalpy.testing`` holds a fourth check,
  ``check_predictor_single_drug_routing``: a single-drug predictor must predict NaN for a drug it was
  not trained on. The default input of a predictor check has no drug features when the predictor
  reads none. See :doc:`/how-to/extend/test_components`.
- A global feature block is made with ``FeatureBlock(values, entity_aligned=False)``, and its side
  information is ``annotations``.
- ``precompute(dataset, featurizer_name, side)`` and ``precompute_all(dataset)`` in
  ``drevalpy.data.precompute`` store the output of a featurizer that needs no fitting as a view, at its
  default settings; a featurizer reads that view only when its own settings match. See
  :ref:`reference/components:Precomputable featurizers`.
- A file may store a sample view under its public name or under the stored name (``copy_number_variation``
  for ``copy_number_variation_gistic``); the public name wins when both exist.
- ``drevalpy.types`` exports only ``Dataset``, ``SelectionMask`` and ``Fold``, and
  ``drevalpy.types.results`` only ``ExperimentResult``, ``ModelResult``, ``RunResult`` and
  ``ExperimentFailedError``. Import every other type from the module that defines it. A ``SelectionMask`` is
  read-only and has a public ``pair_seed``.
- A plot declares its ``PlotRequirement`` values, and
  ``drevalpy.visualization.requirements.requirements_met(experiment, requirements)`` checks them against an
  experiment.

Other changes since 1.6.0
~~~~~~~~~~~~~~~~~~~~~~~~~

- A dataset is one ``.h5mu`` file. A model is a featurizer and a predictor, chosen by a zoo
  preset or a recipe such as ``pca[gene_expression]:elasticNet``.
- MultiQC is a regular dependency, so ``drevalpy report`` works without an extra. PyTorch
  comes with the ``cpu``, ``cu126`` or ``cu130`` extra.
- Datasets that you download by name are checked against a pinned ``sha256``. ``TOYv1`` is republished and
  holds every gene of the shipped gene lists, so every preset runs on it.
- Precily downloads the MSigDB C2 CP v6.1 gene sets on first use when a dataset has no
  ``uns["pathways_gmt"]``, and keeps them in the cache directory.
- Datasets that you download by name are cached in the system cache directory, which
  ``DREVALPY_CACHE_DIR`` overrides, instead of a ``--path_data`` directory.
- Curated datasets keep the curve fitted to each replicate dose series in
  ``response.uns["replicate_fits"]``, one row per series, instead of the ``response_rr1`` and
  ``response_rr2`` modalities. ``concat`` carries the table along; see
  :ref:`reference/datasets:File layout`.
- The built-in datasets are the gen6 files, each pinned by its sha256, and ``CCLE``,
  ``PRISM_19Q4`` and ``PRISM_20Q2`` are registered. A replicate is one dose series on one plate,
  and series with fewer than 4 doses are not fitted.
- Extension files, zoo files and plugins add components, split modes, datasets and
  visualizations without editing DrEvalPy. See :doc:`/how-to/extend/index`.

The documentation
~~~~~~~~~~~~~~~~~

The documentation has moved from the CLI and Python guides to four sections: tutorials,
how-to guides, reference and explanation. The tutorials run offline on a synthetic dataset, and
every code block in the tutorials and how-to guides is run by the test suite. The pages use the
pydata-sphinx-theme and have synced command-line and Python tabs. Old page addresses are not
redirected.

📄 Our paper is finally published! :date:`2026-05-12`
--------------------------------------------------------------
Our paper is published in `Nature Communications <https://doi.org/10.1038/s41467-026-72903-w>`__; see :doc:`citing` to cite it.

📄 Our preprint is out! :date:`2025-05-29`
--------------------------------------------------------------
The preprint is on `bioRxiv <https://www.biorxiv.org/content/10.1101/2025.05.26.655288v1>`__.

🚀 We have launched the DrEval Challenge 🚀 :date:`2024-11-26`
--------------------------------------------------------------
Beat the baseline models in DrEval and tell us the result; the best get chocolate.

📜 Origin Story 💊 :date:`2023-11-20`
--------------------------------------------------------------
DrEvalPy was born to test drug response prediction models with fairness and transparency.
