Where the datasets come from
============================

A drug response model is only as comparable as its data. This page explains what
the built-in datasets are, how their responses are defined, and why DrEvalPy
refits concentration-response curves instead of using each study's published numbers. The
lists of datasets with their sizes and file names are in :doc:`/reference/datasets`,
the full lifecycle from raw wells to a loaded dataset is in :doc:`dataset_lifecycle`,
and loading your own data is covered in :doc:`/how-to/bring_your_own_data`.

The built-in datasets
---------------------

Ten names are registered under the built-in source:

- **GDSC1** and **GDSC2**: the Genomics of Drug Sensitivity in Cancer screens,
  two successive versions of the screen. They are in-vitro screens of established
  cancer samples.
- **CTRPv1** and **CTRPv2**: two versions of the Cancer Therapeutics Response
  Portal, also in-vitro screens of established cancer samples.
- **CCLE**: the drug screen of the Cancer Cell Line Encyclopedia, an in-vitro
  screen of established cancer samples.
- **PRISM_19Q4** and **PRISM_20Q2**: two releases of the PRISM Repurposing
  secondary screen, in-vitro screens of established cancer samples.
- **BeatAML2**: ex vivo screens of primary patient samples from acute myeloid
  leukaemia. The samples are patient material, not established lines.
- **PDX_Bruna**: a screen of patient-derived xenograft models of breast cancer.
  The samples are patient-derived xenografts, not established lines.
- **TOYv1**: a toy dataset for trying out the tools.

"Sample" is the general word throughout DrEvalPy because the biological source
differs between these datasets. A sample is an established line in GDSC, CTRP, CCLE and PRISM, a
patient's cells in BeatAML2 and a xenograft in PDX_Bruna. Models trained on one kind
of sample cannot be assumed to transfer to another, which is a reason to look at
the leave-sample-out and leave-tissue-out split modes (see
:doc:`evaluation_design`).

The datasets are not bundled with the package. They are downloaded on first use
from the built-in source and cached locally; see :doc:`registries_and_plugins`
for how sources work and what access they need.

Datasets are MuData files
-------------------------

Each dataset is a single MuData file (``.h5mu``) holding the response matrix, sample and drug
features, and auxiliary metadata in one archive. Because the views live in one file, featurizers
can ask for a view by name, and a split mode can find the tissue labels it needs in the same
place. The views a dataset provides are not the same for every dataset: methylation and mutations,
for example, are in the CTRP and GDSC screens but not in BeatAML2 or PDX_Bruna. A model whose
featurizer needs a missing view cannot be run on that dataset. See :doc:`data_flow` for the
layout of the file and how data flows from it to a predictor.

How a response is defined
-------------------------

A drug screen measures cell viability at several concentrations of a drug. A
*response* is a summary of the resulting concentration-response curve, and different
summaries disagree. Published values are also computed with different curve
fitting procedures in different studies, so two screens can disagree on the same
drug and sample for reasons that have nothing to do with biology.

DrEvalPy therefore refits the raw curves of every built-in screen with one shared
procedure, CurveCurator, so the response definition is the same in all of them.
The response table holds the pEC50, the negative logarithm of the concentration at
half-maximal effect, in ``X``. The other summaries from the same fit, such as the
LN_IC50, the EC50, the IC50 and the area under the curve, are kept as named layers
next to it, and models train on the LN_IC50 by default, as in 1.x. Where a study
published its own values, they are carried along in layers with a ``_published``
suffix, so you can compare, but models do not train on them by default.

Fitting a curve always produces a number, including when the curve is flat or the
fit is meaningless. A pEC50 that is not missing is therefore not the same as a
pEC50 that can be trusted. Each fitted curve carries quality metrics that measure
the significance of the fit, the effect size, the goodness of fit and the
uncertainty of the fitted parameters.

Why pairs are filtered on curve quality
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

By default, the built-in split modes drop pairs whose curve fails two tests: the
multiple-testing corrected relevance score must be at least ``-log10(0.05)``, and the absolute fold change must be at least 0.45. These are the thresholds that
DrEvalPy passes to CurveCurator, so the rule agrees with CurveCurator's own
verdict that a curve is regulated. Drugs that do nothing to a sample leave noise
behind, and models are scored only where the curve shows an effect, whichever
response measure they train on.

The default rule also drops values a fit extrapolated far beyond the data. An IC50 more than ten
times below the lowest or above the highest tested concentration, and an EC50 outside the tested
range, are the exclusion criteria of the DrEval publication (Bernett et al., *Nature
Communications*, 2026). Unlike the two tests above, these judge the value of the measure, so each
applies only while the models train on that measure: the IC50 check to ``LN_IC50`` and ``IC50``, the
EC50 check to ``pEC50`` and ``EC50``. The publication itself applied no significance filter in its
benchmarks; ``CurveQuality(min_relevance_score=None, min_abs_fold_change=None)`` reproduces its pairs.

The rule is one setting of an experiment, not of a model or a splitter. A comparison
between models is only meaningful over the same pairs, so every model of a run is
trained and scored on the pairs that pass the same rule, and the rule is recorded in
the metadata of each fold. You can change it for the whole run: other thresholds, any
of the further quality metrics, or no rule at all for a dataset that carries only a
pEC50 matrix. See :doc:`/reference/datasets`.

Bringing your own responses
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Your own screen can enter in two ways. If you have raw viability measurements, a
curation step fits curves with the same CurveCurator procedure and produces the
same response measures and quality metrics. The input is one row per well: the
drug, the sample, the concentration and the measured intensity. Optional columns
place each well in the replicate hierarchy of its pair. A culture is one
independently seeded culture, so different cultures are biological replicates;
a replicate is one concentration series within a culture, such as a plate, so the
series of one culture are technical replicates. Screen, plate, date and the assay
conditions can be recorded as well. The response of a pair is one
curve fitted to all of its series together. Fitting every series on its own as
well shows how far the replicates agree, and whether cultures differ more than
plates do. A series with too few concentrations is fitted neither way, since a curve
through it would rest on too little data. If you
already have fitted responses, you provide a table of sample, drug and the measure
directly. Leave-tissue-out splits also need a tissue for each sample. A dataset
name that is not in the built-in list is treated as a custom load path. The
step-by-step instructions are in :doc:`/how-to/bring_your_own_data`.

Features and their origin
-------------------------

The sample and drug features shipped with the built-in datasets come from public
sources: omics data for the samples and chemical descriptors for the drugs. Their
preprocessing and the inventory of features are maintained in a separate
repository, `preprocess_drp_data <https://github.com/daisybio/preprocess_drp_data>`_.
A few featurizers use additional external artifacts, such as protein-interaction
tables or pretrained molecular embeddings. These are downloaded on first use into
the local cache and are located through ``DREVALPY_ARTIFACTS_URI`` (see
:doc:`/reference/environment`).
