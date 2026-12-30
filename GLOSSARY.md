# DrEvalPy

DrEvalPy evaluates drug response prediction models: it trains models on sample
and drug data, scores them on held-out pairs, and compares them against
baselines under fixed split modes.

## Data

**Sample**:
One biological source of drug response measurements: a cell line, an organoid,
a patient-derived xenograft or primary patient cells.
_Avoid_: cell line (except for data that really are cell lines), biosample,
model system, cancer model

**Sample type**:
What kind of biological source a sample is: cell line, organoid, PDX or primary.

**Pair**:
One sample–drug combination with a measured response; the unit models train on
and are scored on.
_Avoid_: sample, observation, data point, instance

**Concentration-response curve**:
The curve fitted to the response of one pair over the drug concentrations it was
measured at, whose summaries (`pEC50`, `LN_IC50`, `AUC`, ...) are the responses models
predict. The measurements are drug concentrations in vitro, not doses given to a
patient.
_Avoid_: dose-response curve, dose (except in names CurveCurator or a published
file owns)

**Concentration series**:
The wells of one pair measured over a range of concentrations in one go, such as on one
plate; the input's `replicate` column labels it within its experiment. One curve is fitted to all series
of a pair together, and with replicate fits to each series alone.
_Avoid_: dose series

**Biological replicate**:
A concentration series from another independently seeded culture of the sample, given by
the `experiment` column of the curation input (not an experiment in the
evaluation sense).

**Technical replicate**:
A further concentration series from the same culture, such as a second plate.

**Entity**:
A sample or a drug: what one row of a view describes.

**Side**:
Which kind of entity a view, a featurizer or a feature block is about: the
sample side or the drug side (`Side.SAMPLE`, `Side.DRUG`). A featurizer is
registered on exactly one side, and each side has its own featurizer registry;
one offered on both sides is registered twice under the same name.

**Dataset**:
A drug response screen together with the sample and drug features that belong
to it, stored as one file.

**Response measure**:
The response a model trains on and is scored on: the measure that `X` of the response holds
(`pEC50`, named by `uns["x_column"]`) or any response layer of the dataset, `LN_IC50` by
default. A run records it, and `--measure` and `Dataset.with_measure` choose it.
_Avoid_: measure (alone), which reads as a metric

**Study**:
One screen's dataset, such as GDSC2. In a dataset built with `concat`, the `study`
column of `obs` names the study each sample row came from.
_Avoid_: cohort, source

**View**:
One named feature table on one side, such as the sample view
`gene_expression` or the drug view `fingerprints`.
_Avoid_: omics view, feature view, omics layer, modality (except when describing
the stored file)

**Target genes**:
The genes a drug acts on, from the `target_gene_all` drug annotation of the
curated datasets (Probes & Drugs); `FeatureSource.target_genes` reads them as one
gene set per drug.
_Avoid_: targets (alone), which reads as the response a model predicts

**Precomputed view**:
A view that `precompute` wrote from the output of a featurizer that needs no
fitting, at the featurizer's default settings, which it records with the view.
A featurizer reads it only when its own settings match, or when the view has no
recorded settings.
_Avoid_: stored variant, stored output, cached features

**Split mode**:
The rule that decides which pairs are held out for testing. Leave-pair-out
(LPO) holds out random pairs. LPOSeen requires both the sample and the drug of
each held-out pair to occur in training. The other built-in split modes are
leave-sample-out (LSO), leave-tissue-out (LTO), leave-drug-out (LDO) and leave-study-out (LStO).
_Avoid_: setting, test mode, leave-out mode, mode (alone), LCO, leave-cell-line-out

**Fold**:
One of the partitions a split mode produces: the pairs to train on, the pairs to
validate on (used for tuning, with a part held out for early stopping), and the
pairs to test on.
_Avoid_: split (as a noun), split masks, fold masks

**Fold label**:
A name and a scalar value a splitter records on a fold beyond the fields drevalpy
defines, such as the fold's position in a grid; drevalpy keeps it and reads none.
_Avoid_: fold metadata, extra, tag

## Models

**Component**:
A featurizer or a predictor; the parts a model is assembled from.
_Avoid_: atom, building block, slot

**Featurizer**:
A component that turns one or more views of one side, sample or drug, into
feature blocks.

**Predictor**:
A component that turns feature blocks into drug response predictions.

**Feature block**:
The named output of a featurizer, handed to a predictor. Its rows are aligned
with the entities of its side. Its annotations are free-form side information about the
block, such as an ontology.

**Feature format**:
The shape of a feature block: a numeric matrix, a graph or a ragged sequence. A
featurizer declares the format of each block it emits (`output_blocks`), and a
predictor's inputs name the format of each block they read.
_Avoid_: contract, feature contract

**Inputs**:
What a predictor reads from one side's featurizer (`sample_inputs`,
`drug_inputs`): nothing, one numeric matrix, or named feature blocks. A model
whose featurizers do not provide the inputs is rejected before training.
_Avoid_: input interface, input format

**Transductive**:
Said of a component that sees the features of the entities it will predict when
it is fitted, or whose output for one entity depends on the other entities it is
given with; declared with `register(..., transductive=True)`. A model is
transductive when one of its components is. The opposite is inductive.
_Avoid_: semi-supervised, set-dependent (for the declaration)

**Unlabelled entity**:
A sample or drug of the scope a model will predict that is in no training or
early-stopping pair; only a transductive component sees it when fitted
(`FitEntities.unlabelled`, `PredictorInput.unlabelled`).
_Avoid_: test entity, unseen entity, unlabeled

**Prediction mode**:
Whether a model predicts a continuous response (regression) or a class
(classification).
_Avoid_: mode (alone), task

**Recipe**:
The short text form of a model configuration, naming its featurizers and its
predictor, such as `pca[gene_expression]:elasticNet`.
_Avoid_: recipe string, component stack, stack

**Model configuration**:
The full, unnamed description of which components a model uses and how they
are configured.
_Avoid_: architecture

**Model spec**:
A model configuration together with the name it is reported under. It holds no
trained state.
_Avoid_: model specification, model recipe

**Model**:
A model spec that can be trained, used for prediction, saved and loaded.

**Multi-drug model**:
A model whose predictor fits one model on the pairs of all drugs
(`ModelScope.MULTI_DRUG`); the default scope.
_Avoid_: global model

**Single-drug model**:
A model whose predictor fits one model per drug, on that drug's pairs only
(`ModelScope.SINGLE_DRUG`). It has no prediction for a drug it was not trained
on, so a leave-drug-out split mode cannot score it.

**Saved model**:
The `.zip` archive `DRPModel.save` writes: the model spec and the pickled fitted
components, under a format version.
_Avoid_: checkpoint (except for the files a component writes while training)

**Qualified key**:
The name of one hyperparameter of one component of a model,
`<slot>.<selector>.<param>` such as `predictor.elasticNet.alpha` or
`sample_featurizer.pca[methylation].n_components`. Results record
hyperparameters under these keys; a short `<param>` is accepted as input when
one component owns it.

**Fixed hyperparameter**:
A search-space entry of type `fixed`: a setting with a key and a default that
tuning never draws, such as a solver's `random_state`.
_Avoid_: non-tunable hyperparameter

**Per-drug tuning**:
How a single-drug model is tuned: one search per drug, scored on the drug's
validation pairs alone. Each trial fits its featurizers on the whole training
scope and its predictor on the drug's training pairs.
_Avoid_: drug-wise tuning, per-drug HPO

**Grid**:
The values of a numeric search-space entry that per-drug tuning draws a
featurizer value from, together with the entry's default.

**Drug hyperparameters**:
The values per-drug tuning chose for one drug of a single-drug model, which
that drug is fitted with instead of the model's hyperparameters
(`drug_hyperparameters`).
_Avoid_: per-drug hyperparameters, drug-specific hyperparameters

**Zoo preset**:
A model spec shipped with DrEvalPy or loaded from a zoo file, selected by its
zoo name.
_Avoid_: preset, zoo model, zoo entry, alias

**Zoo name**:
The name a zoo preset is selected and reported by.

**Naive baseline**:
A predictor that uses no features beyond the identities of samples and drugs,
used as the reference that other models must beat.
_Avoid_: baseline (alone), naive predictor, primary model

**Literature model**:
A model reimplemented from a published drug response method.
_Avoid_: published model, upstream model

**Response transformation**:
A reversible change to the drug response values a model trains on, undone on its
predictions, such as standard scaling or subtracting each drug's mean response.
_Avoid_: target transform, response transform

**Response layer**:
One named value per pair stored beside the response, such as `LN_IC50`, `AUC` or
the CurveCurator verdict `regulation`. A predictor names the layers its fit reads
in `response_layers`; they are never transformed and never read at prediction.
_Avoid_: label column, side target

## Evaluation

**Experiment**:
One evaluation of several models over all folds of a split mode, optionally
with stress tests.
_Avoid_: benchmark (for this meaning)

**Run**:
One model trained and evaluated on one fold.
_Avoid_: fold run, execution

**Ground truth**:
The observed value of the response measure for each pair of a run, which its predictions are
scored against (`RunResult.ground_truth`); `NaN` for a pair without one.

**Reference model**:
The model a normalized experiment subtracts from every other model's predictions, fold by
fold: `NaiveMeanEffectsPredictor`, a naive baseline, by default. Its run of a fold is the
reference run, and a normalized experiment records the model as `normalized_by`.
_Avoid_: baseline (alone)

**Final model**:
A model trained on every usable pair of a dataset, with no test set, for use on
new data; what `drevalpy.final_model` and `drevalpy final-model` return.
_Avoid_: trained model, deployment model

**Metric**:
A score of predictions against observed responses, such as RMSE or the Pearson
correlation; one of a fixed list, each computed by a scipy or scikit-learn
function. Its **kind** (error, fit or correlation) decides when the score is
undefined and its **direction** whether lower or higher is better.
_Avoid_: mode (for the direction), measure (alone), score function

**Grouping**:
How a run's pairs are split for scoring: by drug, by sample, by study, or by a
sample or drug annotation of the dataset such as tissue or drug class.

**Pooled score**:
A metric computed once over all pairs of a run.

**Per-group score**:
A metric computed separately over the pairs of each group of a grouping, then
averaged over the groups where it is defined. A group is undefined when its data
cannot support the metric (too few pairs, or a constant response); a constant
prediction scores 0 for a correlation.
_Avoid_: grouped metric, group score, stratified metric

**Trial**:
One hyperparameter configuration tried during tuning.
_Avoid_: sample, draw

**Tuning**:
The hyperparameter search of a run, set by a `Tuning` value: the metric to
optimize, the number of trials and the sampler seed. `tuning=None` fits each
model with its recipe's own values instead.
_Avoid_: HPO settings

**Stress test**:
An extra evaluation that perturbs the data to see how a model's score depends
on it: a randomization test or a robustness test.
_Avoid_: diagnostic

**Randomization test**:
A stress test that permutes or replaces what the featurizers of one view output,
in training and prediction, to measure how much the model relies on that view.

**Randomization mode**:
Which views a randomization test ranges over (`RandomizationMode`): `SVRC` and `SVCC` for
sample views, `SVRD` and `SVCD` for drug views. `R` randomizes only the view of the test,
`C` all the other views of that side.
_Avoid_: mode (alone)

**Donor**:
In a permutation randomization test, the entity whose featurizer output another
entity gets.

**Robustness test**:
A stress test that repeats training on the same split, each repeat with its own
derived seed (so pair order, the model's own randomness and the early-stopping holdout
change), to measure how much the score varies between repeats.
_Avoid_: reseeding (the experiment's root seed does not change)

**Robustness repeat**:
One of the runs of a robustness test, numbered from 0.
_Avoid_: robustness trial, trial (a trial is one hyperparameter configuration)
