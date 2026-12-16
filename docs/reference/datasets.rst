Datasets and file format
========================

A dataset is one ``.h5mu`` (MuData) file holding the drug response and the features of the
samples and drugs. ``drevalpy.load`` returns it as a ``Dataset``.

Built-in datasets
-----------------

``drevalpy list datasets`` prints the registered datasets with the columns Name, Source, File
and Origin. These rows are built in. They come from the source ``orakl``, the base URL
``s3://orakl-open-source-data/drevalpy_h5mu/gen9``, and their file is ``<Name>.h5mu``. Arrays are internally gzip-compressed (level 4).

.. list-table::
   :header-rows: 1
   :widths: 16 30 14 14 26

   * - Name
     - Screen
     - Pairs
     - Drugs
     - Samples
   * - ``GDSC1``
     - Genomics of Drug Sensitivity in Cancer v1
     - 316129
     - 378
     - 969 cell lines
   * - ``GDSC2``
     - Genomics of Drug Sensitivity in Cancer v2
     - 232292
     - 284
     - 969 cell lines
   * - ``CTRPv1``
     - Cancer Therapeutics Response Portal v1
     - 60757
     - 354
     - 242 cell lines
   * - ``CTRPv2``
     - Cancer Therapeutics Response Portal v2
     - 386372
     - 545
     - 885 cell lines
   * - ``CCLE``
     - Cancer Cell Line Encyclopedia (Barretina et al. 2012)
     - 11640
     - 24
     - 503 cell lines
   * - ``PRISM_19Q4``
     - PRISM Repurposing secondary screen, 19Q4
     - 650863
     - 1447
     - 479 cell lines
   * - ``PRISM_20Q2``
     - PRISM Repurposing secondary screen, 20Q2
     - 718683
     - 1489
     - 726 cell lines
   * - ``BeatAML2``
     - Ex vivo AML patient screens
     - 57319
     - 166
     - 569 patients
   * - ``PDX_Bruna``
     - Breast cancer PDTX-derived cultures
     - 2549
     - 104
     - 37 mouse passages

``TOYv1`` is also registered: a subsample of 32 cell lines and 12 drugs (384 pairs) for quick
checks.

Pairs counts the sample-drug pairs with a pEC50 value.

A dataset registered with ``dataset_registry.register`` or a declaration file has the origin
``custom``; see :doc:`extension_files`.

Loading
-------

``drevalpy.load(name)`` tries these in order and raises ``FileNotFoundError`` if neither works:

#. A path to an existing ``.h5mu`` file.
#. A registered name: its cached file, else a download into the cache directory.

A registry entry may carry a ``sha256``, as every built-in one does. A download that does not match it
raises an error and is deleted, and a cached file for a registered dataset that does not match it is
deleted and downloaded again; a cached file that matches is used without network access.

The cache directory is set by ``DREVALPY_CACHE_DIR``; see :doc:`environment`. A cached file for a
registered dataset is deleted and downloaded again if it cannot be parsed or fails its SHA-256
check. Direct paths are always taken at face value and never deleted. DrEvalPy has no loader for CSV
or other formats; ``drevalpy curation curate`` fits concentration-response curves and writes an
``.h5ad`` file instead.

``drevalpy load NAME -o FILE`` writes a loaded dataset to an ``.h5mu`` file.
``drevalpy.synthetic`` and ``drevalpy synthetic`` build a small simulated dataset that
needs no download.

File layout
-----------

``response`` modality
~~~~~~~~~~~~~~~~~~~~~

The file must have a modality named ``response``; without it loading raises ``KeyError``.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Part
     - Content
   * - ``obs``
     - The samples
   * - ``var``
     - The drugs, indexed by PubChem ID, with the columns ``drug_name`` and ``canonical_smiles``.
       The curated datasets give each drug ID one canonical SMILES string and each InChIKey one
       drug ID (the lowest PubChem ID), so datasets of different studies agree on a drug. A salt,
       or a record the screens name like another one but draw without its stereo, takes the drug
       ID of that record. ``annotation_status`` says how much is known about a drug: ``annotated``,
       ``dataset_text_only``, ``undisclosed`` (known only by a screening code), ``unannotated`` or
       ``combination``.
       Further annotation columns, such as ``ncit_class`` or ``target_moa``, can be used as
       a grouping for per-group scores; see :doc:`/reference/metrics`
   * - ``X``
     - The measure ``uns["x_column"]`` names: ``pEC50`` in the output of ``drevalpy curation curate``,
       ``LN_IC50`` in the built-in datasets, which keep ``pEC50`` as a layer. Models train on ``LN_IC50``
       by default, from its layer or from ``X``, and on the measure of ``X`` when a dataset has no ``LN_IC50``
   * - ``uns["x_column"]``
     - Required. The measure ``X`` holds, such as ``pEC50``; without it loading raises
       ``InvalidInputError``
   * - ``layers``
     - The other concentration-response summaries and quality metrics, listed below
   * - ``varm``
     - Drug features, such as precomputed drug views
   * - ``obsm["pathway_features"]``
     - Pathway features of the samples
   * - ``uns["replicate_fits"]``
     - Optional. The curve fitted to each concentration series on its own, one row per series; see
       `Replicate-fits table`_

Layers written by ``drevalpy curation curate``:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Group
     - Layers
   * - Response summaries
     - ``EC50``, ``IC50``, ``LN_IC50``, ``AUC``
   * - Curve quality
     - ``relevance_score``, ``fold_change``, ``p_value``, ``log_p_value``, ``f_value``,
       ``f_value_sam``, ``R2``, ``RMSE``, ``signal_quality``, ``slope``, ``front``, ``back``,
       ``regulation``
   * - Parameter errors
     - ``pec50_error``, ``slope_error``, ``front_error``, ``back_error``, and the covariances
       ``cov_pec50_slope``, ``cov_pec50_front``, ``cov_pec50_back``, ``cov_slope_front``,
       ``cov_slope_back``, ``cov_front_back``
   * - Tested range
     - ``min_concentration`` and ``max_concentration`` (µM, over the eligible series of the pair),
       ``ic50_range`` (code -1, 0, 1: the IC50 lies below, within or above the range),
       ``ln_ic50_error`` and ``auc_error`` (delta-method standard errors)
   * - Composition
     - ``n_series``, ``n_cultures``, ``n_plates``, ``n_screens``: how many eligible series, and distinct
       cultures, plates and screens among them, the pooled curve was fitted from; ``NaN`` where the input
       records no such level
   * - Harmonized AUC
     - ``AUC_harmonized`` and its delta-method standard error ``AUC_harmonized_error``; see
       `Harmonized AUC`_

``regulation`` holds the verdict of CurveCurator on each curve, coded -1 (down), 0 (not) and 1
(up), and ``NaN`` where there is none. Besides the quality rule, ``SingleDrugMorgoth`` reads it
while training: a pair whose curve goes down is in its sensitive class.

Harmonized AUC
~~~~~~~~~~~~~~

``AUC`` integrates each curve over its own tested range, and the screens of one study often test a drug
over different ranges, so two ``AUC`` values of one drug can differ only because their ranges do.
``AUC_harmonized`` integrates every curve of a drug over the same range: from the median of the drug's
``min_concentration`` to the median of its ``max_concentration``, over the drug's curves. The bounds are the
drug columns ``auc_harmonized_low`` and ``auc_harmonized_high`` (µM). The area is that of the fitted
four-parameter logistic, divided by the width of the range in log10 units, as for ``AUC``; for a drug tested
over one range, ``AUC_harmonized`` equals ``AUC``. A curve tested over a narrower range than its drug's is
extended along its fit, and ``AUC_harmonized_error``, the delta-method standard error from the parameter
errors and covariances, grows with that extension. Values are ``NaN`` where a drug has no finite range or a
curve parameter is ``NaN``.

``drevalpy curation curate`` adds these fields, and so does ``drevalpy.data.add_harmonized_auc(response)``
for a response that has the parameter and range layers but not the fields, or whose drug axis changed. The
built-in datasets compute them after merging drug IDs, so the range is per PubChem drug. The range is a
study's own: ``concat`` drops these fields and adds ``AUC_shared`` over a range every study tested instead
(:doc:`/how-to/run_cross_study`).

Replicate-fits table
~~~~~~~~~~~~~~~~~~~~

``drevalpy curation curate --replicate-fits`` and ``curate(..., replicate_fits=True)`` write
``uns["replicate_fits"]``: a table with one row per concentration series of a pair, a series being the
wells of one ``replicate`` label within one ``culture`` of the input. ``drevalpy curation collect``
writes the same table for a plan made with ``--replicate-fits``. Text columns are categoricals and the metrics are
``float32``. The columns, in order:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Column
     - Content
   * - ``sample_id``, ``pubchem_id``
     - The pair, as entries of ``obs_names`` and ``var_names``. In the built-in datasets these
       are the canonical IDs; in a dataset you curate, the ``sample`` and ``drug`` labels of
       your table
   * - ``native_sample``, ``native_drug``
     - The ``sample`` and ``drug`` labels of the input table, kept when a pipeline later
       renames the IDs
   * - ``replicate``
     - ``0..n-1`` per pair: first the series with at least ``min_concentrations``
       concentrations, then the shorter ones, each group in the order of
       ``biological_replicate`` and then ``technical_replicate``
   * - ``series_key``
     - The input's ``replicate`` label. A series split into repeat blocks by ``position`` gets
       the suffix ``#k``, ``k`` being the block
   * - ``screen``, ``culture``, ``plate``, ``date``
     - The input's labels of the same names (``date`` as an ISO day); empty where the input had no such
       column or no value for the series
   * - ``biological_replicate``
     - ``0..m-1`` per pair, one per culture, in sorted order of ``culture``
   * - ``technical_replicate``
     - ``0..k-1`` per culture, one per series, in sorted order of ``series_key``
   * - ``assay``, ``duration_h``, ``seeding_density``
     - The assay conditions of the series; empty where not recorded
   * - ``n_doses``
     - The number of distinct concentrations of the series
   * - ``in_pooled_fit``
     - Whether the series entered the pooled fit of its pair, that is, has at least
       ``min_concentrations`` distinct concentrations
   * - ``source``
     - ``replicate``: the series' own fit. ``pooled``: the pair has a single series that could
       be fitted, and the row carries the pooled fit of the pair, which is fitted to that series
   * - ``status``
     - ``fitted``; ``fit_failed``, when CurveCurator could not fit the curve; or
       ``too_few_doses``, when the series has fewer than ``min_concentrations`` distinct
       concentrations and was fitted neither alone nor in the pooled curve. The metrics are
       ``NaN`` unless ``fitted``
   * - ``pEC50`` and the layer names
     - The metrics of the fit: ``pEC50``, then the layers in the order ``EC50``, ``IC50``,
       ``LN_IC50``, ``AUC``, ``fold_change``, ``slope``, ``front``, ``back``, ``R2``,
       ``RMSE``, ``p_value``, ``log_p_value``, ``f_value``, ``f_value_sam``,
       ``relevance_score``, ``signal_quality``, ``regulation``, ``pec50_error``,
       ``slope_error``, ``front_error``, ``back_error``, the covariances ``cov_pec50_slope``,
       ``cov_pec50_front``, ``cov_pec50_back``, ``cov_slope_front``, ``cov_slope_back``,
       ``cov_front_back``, then ``min_concentration``, ``max_concentration`` (µM, of the series),
       ``ic50_range``, ``ln_ic50_error``, ``auc_error``, ``AUC_harmonized``, ``AUC_harmonized_error``.
       ``ic50_range`` is the text ``below``, ``within`` or ``above`` (the IC50 relative to the tested
       range), missing where the series was not fitted; the range columns are set for every series, the
       other range metrics only for fitted ones. ``AUC_harmonized`` is the series' curve over its drug's
       range in ``auc_harmonized_low`` and ``auc_harmonized_high``, so a series and its pooled curve share
       one range
   * - Further columns
     - The ``metadata`` columns of the input, lowercased, with the values of a series joined by
       ``;`` when they differ. The built-in datasets carry columns that differ by study

Sample feature modalities
~~~~~~~~~~~~~~~~~~~~~~~~~

Each further modality holds one kind of sample features, with its ``obs`` aligned to the
samples. The public names are:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Public name
     - Modality key in the file
   * - ``gene_expression``
     - ``gene_expression``
   * - ``methylation``
     - ``methylation``
   * - ``mutations``
     - ``mutations``
   * - ``proteomics``
     - ``proteomics``
   * - ``copy_number_variation_gistic``
     - ``copy_number_variation``

``GDSC1`` and ``GDSC2`` also hold ``gene_expression_microarray``, the GDSC1000 RMA microarray
(``log2_rma``); their ``gene_expression`` is the Cell Model Passports RNA-seq.

A file may store the modality under the public name or under the key in the second column;
DrEvalPy uses whichever the file has, and the public name wins if it has both. Recipes and configs use the public names; see
:doc:`recipes`.

Gene lists
~~~~~~~~~~

A gene list is a Parquet file of gene symbols that ships inside DrEvalPy, in
``drevalpy/components/featurizers/sample/gene_lists/``. It is the only source: a dataset never
carries gene lists, so a list name selects the same genes on every dataset. A featurizer that
takes a ``gene_list`` keeps the genes of that list that the view has, in the order of the list, so
two datasets with different gene columns give the same feature order.

The featurizers ``scaledGeneExpression``, ``pharmaFormerGeneExpression`` and ``dipkGeneExpression``
take ``gene_list: <name>``; ``None``, the default, keeps the whole view. ``molirOmics`` and
``superfeltrOmics`` take ``gene_lists`` mapping a view name to a list name.

Each list of the ``gene_expression`` view has a featurizer of its own that keeps exactly that list and takes no
``gene_list`` option: ``landmarkGenes`` (``landmark_genes``), ``landmarkGenesReduced``,
``geneExpressionIntersection``, ``paccmannNetworkPropGenes``, ``paccmannNetworkPropGenesReduced``,
``drugTargetGenes``, ``drugTargetGenesReduced`` and ``tcgaAutoencoderGenes``. They arcsinh-transform and scale the
genes like ``scaledGeneExpression``, with the options ``standardize``, ``minmax_scale``, ``arcsinh`` and
``fit_on_pairs``. The list is part of the featurizer's name, so a recipe such as
``landmarkGenes:fingerprints:randomForest`` and the hyperparameter keys ``sample_featurizer.landmarkGenes.*`` say
which genes a model reads.

A list is kept as its source publishes it, so a view may lack some of its genes. The featurizer
then keeps the genes the view has and logs a warning that names the others::

   view 'gene_expression' lacks 812 of 978 genes in 'landmark_genes' (missing: ...); using the 166 it has.

A view that has none of the list's genes is an ``InvalidInputError``; pass ``gene_list=None`` to
use every gene of the view.

The shipped lists, by the view they apply to:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - List
     - Genes and purpose
   * - ``landmark_genes``
     - The 978 landmark genes of the L1000 assay (Subramanian et al., Cell 2017), as listed in the
       gene table of GEO series GSE92742; the expression input of the sklearn models, SimpleNN,
       DrugGNN, PharmaFormer, DIPK, EnsembleMF, SingleDrugKNN and SingleDrugMorgoth
   * - ``landmark_genes_reduced``
     - The landmark genes also measured in the copy-number, mutation and proteomics
       intersections
   * - ``gene_expression_intersection``
     - Genes in the expression view of every cell-line screen (CTRPv1, CTRPv2, GDSC1, GDSC2); the
       expression input of MOLIR
   * - ``gene_list_paccmann_network_prop``
     - 1,955 genes of the PaccMann network-propagation selection that the cell-line screens measure
   * - ``gene_list_paccmann_network_prop_reduced``
     - The PaccMann list restricted to the reduced gene universe
   * - ``tcga_autoencoder_genes_available``
     - 10,946 genes measured in CTRPv2, GDSC1, PDX_Bruna and BeatAML2, covered by the Ion AmpliSeq
       panel, expressed above noise level and present in the TCGA gene annotation; the input of
       the TCGA-pretrained autoencoder
   * - ``drug_target_genes_all_drugs``, ``drug_target_genes_reduced``
     - The genes named in the ``TARGET`` annotation of every compound in the GDSC screened-compounds
       table, release 8.5; the mutation and copy-number input of the multi-view models
   * - ``mutations_intersection``, ``copy_number_variation_gistic_intersection``,
       ``methylation_intersection``, ``proteomics_intersection``
     - Features shared by every dataset that has the view; the MOLIR inputs
   * - ``landmark_genes_proteomics``, ``drug_target_genes_all_drugs_proteomics``,
       ``gene_list_paccmann_network_prop_proteomics``
     - The curated lists restricted to the proteomics intersection

``drevalpy.components.featurizers.sample.gene_lists.resolve_gene_list(name)`` returns the symbols
of a list and raises ``UnknownNameError`` for a name that is not shipped, listing those that are.
``select_genes(source, view, name)`` applies a list to a feature source, keeping the genes the
source has and warning about the others. ``GENE_LISTS_BY_VIEW`` assigns each list to its view. The
maintenance scripts in the same directory record how each list was made.
``_make_source_gene_lists.py`` builds ``landmark_genes`` and ``drug_target_genes_all_drugs`` from
their published sources, each pinned by its SHA-256, and documents every choice it makes; the
GDSC annotations that are not gene symbols, such as ``BCL-XL`` or ``PI3K``, are mapped to genes in
the reviewed table ``_gdsc_target_map.tsv`` beside it. ``_make_gene_lists.py`` and
``_make_autoencoder_gene_list.py`` regenerate the other lists; the second needs the network and the
dataset files.

``landmark_genes`` and ``drug_target_genes_all_drugs`` differ from drevalpy 1.6, which shipped 867 of
the 978 landmark genes and a drug-target list of 242 genes built from GDSC release 8.2 with
additions of unrecorded origin. The other lists are those of drevalpy 1.6, minus the genes the
re-curated cell-line screens no longer measure: ``PRRC2B`` from ``gene_expression_intersection``, ``PRRC2B`` and ``S100A7L2`` from
``gene_list_paccmann_network_prop`` and 40 genes from
``copy_number_variation_gistic_intersection``. PDX_Bruna and BeatAML2 lack further genes of
several lists, including ``landmark_genes``, so presets that use those lists warn on them and
read the genes they have; pass ``gene_list=None`` to use their whole expression view.

Global annotations
~~~~~~~~~~~~~~~~~~

``mdata.obs`` has a unique sample-ID index. The name of the index is not read. Its
columns can be used as a grouping for per-group scores, for example ``group_by="tissue"``; see
:doc:`/reference/metrics`.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Column
     - Meaning
   * - ``tissue``
     - Required. The tissue of each sample; the ``LTO`` split mode and the tissue-based
       predictors read it
   * - ``cellosaurus_id``, ``cell_line_name``
     - Optional. Present only in datasets whose samples are cell lines
   * - ``study``, ``source_sample_id``
     - Written by ``concat``; see `Concatenated datasets`_

``mdata.uns`` keys DrEvalPy reads or writes:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Key
     - Content
   * - ``dataset_name``
     - The dataset name
   * - ``precomputed_views``
     - The settings each precomputed view was computed with, as JSON ``{side: {view: settings}}``;
       a view without an entry counts as computed at its featurizer's default settings. See
       :doc:`components`
   * - ``drug_graphs``
     - Molecular graphs of the drugs
   * - ``pathways_gmt``
     - Pathway definitions
   * - ``randomization``
     - Written on randomized copies, as JSON: the test, with the views, type and seed a model
       randomizes; see :doc:`split_modes`

Concatenated datasets
---------------------

``drevalpy.concat(datasets, *, join="exact", name=None)`` (each of the datasets may be a name or ``.h5mu`` path) and
``drevalpy concat DATASETS... -o FILE [--join exact|inner] [--name NAME]`` join the
datasets of several studies into one ordinary dataset; ``drevalpy.experiment`` does the same when it is
given several datasets. How to use it is in :doc:`/how-to/run_cross_study`.

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Part
     - Result
   * - Study
     - The name of each input dataset. The names must be distinct, non-empty and free of ``::``
   * - Sample IDs
     - ``<study>::<sample_id>``. A sample measured in two studies is two rows, one per study
   * - ``obs``
     - The inputs' columns, plus ``study`` (categorical) and ``source_sample_id``, the ID in the
       input. An input that already has either column is rejected
   * - Sample views
     - Stacked by rows, view by view
   * - Drugs
     - The union of the drug IDs. A drug ID with different ``canonical_smiles`` in two inputs
       raises ``ValueError``
   * - Response and layers
     - The union of the layers, with ``NaN`` for a pair the study did not measure, without the
       within-study ``AUC_harmonized`` fields, plus ``AUC_shared`` and ``AUC_shared_error``
       (:doc:`/how-to/run_cross_study`)
   * - ``response.uns["replicate_fits"]``
     - The rows of every input (see `Replicate-fits table`_), with ``<study>::`` before each
       ``sample_id``. A column that only some inputs have is ``NaN`` in the rows of the others.
       Dropped with a warning unless every input has it
   * - ``uns["dataset_name"]``
     - ``name``, or the input names joined by ``+``, such as ``GDSC2+CTRPv2``
   * - Not carried over
     - The ``obsm`` and ``varm`` views and embeddings, precomputed drug views included; ``concat`` warns

``join="exact"`` requires every view that the inputs share to have identical feature names, in
the same order; ``join="inner"`` keeps the features common to all inputs. With ``"exact"`` a view
that only some inputs have raises; with ``"inner"`` it is dropped with a warning. Different units
of a view always raise. Randomized datasets cannot be concatenated, and the inputs are not
changed.

Curve-quality filter
--------------------

``split`` and ``experiment`` pass a curve-quality rule to the splitter, and the built-in split modes
use only the pairs that pass it. The rule is a ``drevalpy.data.CurveQuality``. The default is the CurveCurator rule
plus the range checks of the DrEval publication:

.. code-block:: text

   relevance_score >= -log10(0.05)   (1.3010299956639813)
   abs(fold_change) >= 0.45
   min_concentration / 10 <= IC50 <= max_concentration * 10   (measure IC50 or LN_IC50)
   min_concentration <= EC50 <= max_concentration             (measure EC50 or pEC50)

A pair whose ``relevance_score`` or ``fold_change`` is NaN fails, and so does a pair without a tested
range when a range check applies. Pass the rule as the
``quality`` argument of ``drevalpy.split`` and ``drevalpy.experiment``; it defaults to
``CurveQuality()``. The rule is recorded in the metadata of each fold under ``quality``.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Rule
     - How to get it
   * - Default
     - ``CurveQuality()``; on the command line, no option
   * - Other thresholds
     - ``CurveQuality(min_relevance_score=2.0, min_r2=0.8)`` or
       ``dataclasses.replace(CurveQuality(), ...)``; on the command line,
       ``--min-relevance-score`` and ``--min-abs-fold-change``
   * - No rule
     - ``CurveQuality.off()``; on the command line, ``--no-quality-filter``. Every pair with a
       value of the response measure is kept and no quality layer is read

``CurveQuality`` is a frozen dataclass with 17 numeric thresholds, each ``None`` when it is not
checked, and ``regulation``, the labels (``"up"``, ``"down"``, ``"not"``) to keep. The range checks are
``max_ic50_range_factor`` (default 10) and ``max_ec50_range_factor`` (default 1): how many times below
``min_concentration`` or above ``max_concentration`` the value may lie. The thresholds
beyond the default four are ``max_p_value``, ``min_log_p_value``, ``min_f_value``,
``min_f_value_sam``, ``min_r2``, ``max_rmse``, ``min_signal_quality``, ``min_abs_slope``,
``max_abs_slope``, ``min_front``, ``max_back``, ``min_pec50`` and ``max_pec50``. ``mask(dataset)``
returns the boolean pair mask.

Only the range checks follow the response measure (see
:ref:`how-to/run_experiment:Choose the response measure`): they judge the value the models train on, so
``max_ic50_range_factor`` applies while the measure is ``IC50`` or ``LN_IC50``, ``max_ec50_range_factor``
while it is ``EC50`` or ``pEC50``, and neither to ``AUC`` or another layer. Every other threshold reads its
own layer, and ``min_pec50`` and ``max_pec50`` read pEC50 whatever the measure is.

A rule that needs a response layer the dataset lacks raises ``UnknownNameError`` (a ``KeyError``). A dataset without the
quality layers, such as one with only a pEC50 matrix, therefore needs ``CurveQuality.off()``
(``--no-quality-filter``). ``experiment`` and ``split`` accept the three options above; ``run``
reads the folds it is given and has none. ``--no-quality-filter`` cannot be combined with
``--min-relevance-score`` or ``--min-abs-fold-change``.

``drevalpy.plugin.observed_mask(dataset, quality)`` is the mask a splitter reads: the pairs with
a finite response that also pass ``quality`` (computed via ``CurveQuality.mask``).

Synthetic dataset
-----------------

``drevalpy.synthetic(*, name="SYNTHETIC", n_samples=60, n_drugs=8, n_tissues=6,
omics=("gene_expression",), sample_views=(), drug_views=(), uns_payloads=(), extra_layers=(),
feature_names=None, n_features=16, missing_fraction=0.05, low_quality_fraction=0.0, seed=3)``
returns an in-memory ``Dataset``. It has at most 31 drugs and six tissues. Its responses
make drugs differ strongly in mean potency, so a pooled score is high even for a model that
ranks samples poorly within a drug. It carries the curve-quality layers, and
``low_quality_fraction`` makes that share of the pairs fail the default rule. Give each dataset a
different ``name`` to concatenate several of them; datasets with the same ``seed`` describe the
same underlying screen, and different seeds permute the drug effects.

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Argument
     - Meaning
   * - ``omics``
     - The sample modalities to add, from ``gene_expression``, ``proteomics``, ``mutations``,
       ``methylation`` and ``copy_number_variation_gistic``. A list, or a mapping from name to the
       number of covered samples. ``None`` or an empty sequence adds none, leaving the response
       only
   * - ``feature_names``, ``n_features``
     - Column names. By default each view holds every gene of the gene lists shipped for it, so any
       ``gene_list`` finds its genes: about 11,600 for ``gene_expression``. ``n_features`` is a
       minimum and only adds placeholder names beyond that; it also sets how many genes the
       ``pathways_gmt`` and ``sparsego`` payloads cover
   * - ``sample_views``
     - Views in ``response.obsm``: ``pathway_features``
   * - ``drug_views``
     - Views in ``response.varm``: ``morgan_fingerprint`` (needs ``rdkit``; 128 bits, recorded in
       ``precomputed_views``, so ``fingerprints`` at another ``n_bits`` computes its own),
       ``chemberta``, ``bpe_smiles``, ``smilesvec``
   * - ``uns_payloads``
     - Entries of ``mdata.uns``: ``drug_graphs`` (needs ``rdkit``), ``pathways_gmt``,
       ``sparsego``, ``bpe_codes`` (needs ``subword-nmt``)
   * - ``extra_layers``
     - Response layers derived from the pEC50 matrix, from ``AUC`` and ``IC50``

``drevalpy synthetic --output FILE`` writes the default dataset: 60 samples named
``SYNTH-000`` onward, 8 drugs with IDs from ``100000``, 456 measured pairs and only a
``gene_expression`` modality with every gene of the shipped expression gene lists. Its ``obs`` has only the ``tissue`` column. The command
has the options ``--seed``, ``--n-samples``, ``--n-drugs``, ``--n-tissues`` and ``--name``
(default ``SYNTHETIC``); give two files different names to concatenate them.
