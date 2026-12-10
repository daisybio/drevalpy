Transductive models
===================

Most models in DrEvalPy are *inductive*: everything they learn comes from the training
pairs, and a fitted model predicts a new sample or drug from its features alone. Some
published methods are *transductive* instead: they build a graph, a similarity matrix or
a set-dependent score over every sample, including the ones they will be asked to
predict, and so see the features of those samples when they are fitted. DrEvalPy runs
both kinds, and marks which is which wherever results are shown.

Declaring a component transductive
----------------------------------

A predictor or featurizer declares that it is transductive when it is registered, with
``register_predictor(..., transductive=True)`` or ``register_featurizer(..., transductive=True)``
(see :doc:`/how-to/extend/write_predictor`).

A component is transductive if

- its ``fit`` reads the features of the entities it will predict, or
- its output for one sample or drug depends on which other samples or drugs are
  transformed or predicted with it.

A model is transductive when its predictor or any featurizer is
(:attr:`ModelSpec.transductive <drevalpy.models.ModelSpec.transductive>`). The
declaration is listed by ``drevalpy list predictors``, ``drevalpy list sample-featurizers``
and ``drevalpy describe``, recorded in the ``execution`` record of every run
(``transductive`` and ``transductive_components``), and read back as
:attr:`RunResult.transductive <drevalpy.types.results.RunResult.transductive>` and
:attr:`ModelResult.transductive <drevalpy.types.results.ModelResult.transductive>`.

The built-in transductive components are the ``srmf`` predictor, which factorizes the
responses together with the similarities of every sample and drug it has seen, the ``molir``
predictor, which normalizes the encodings over the batch it predicts, and Precily's
``pathways`` featurizer, whose GSVA scores of a new sample depend on the other new samples
scored with it.

What a transductive fit sees
----------------------------

The *unlabelled entities* of a fit are the samples and drugs of the scope the model will
be asked to predict that are in no training or early-stopping pair: in each tuning trial
those of the validation scope, in the final fit those of the test scope (see
:doc:`training_lifecycle` for the scopes). Under leave-sample-out they are the held-out
samples, under leave-drug-out the held-out drugs, and under leave-pair-out there are
hardly any, since almost every sample and drug of a test pair also has a training pair.

- A transductive featurizer gets them, usable ones only, in
  ``FitEntities.unlabelled``.
- A transductive predictor gets them in ``data.unlabelled``, an
  ``UnlabelledEntities`` of sample and drug IDs, and the entity tables ``data.sample``
  and ``data.drug`` hold their rows. In a model of one drug, every sample without a pair
  of that drug counts as unlabelled.

A component that is not declared transductive never gets them: ``FitEntities.unlabelled``
and ``data.unlabelled`` are ``None``.

What no model sees
------------------

Transductive or not, no component sees the responses of the pairs it will predict,
their response layers, or which of those pairs exist. The last one is easy to miss: the
test scope holds the pairs that passed the curve-quality filters, so which pairs exist
carries information about their responses. This is why a transductive component gets
entities, never pairs.

What a transductive model can predict
-------------------------------------

A fitted transductive model predicts only the samples and drugs its fit saw: those of its
training and early-stopping scopes and the unlabelled ones. Asked for any other, it raises
:class:`~drevalpy.errors.TransductiveScopeError` rather than returning NaN, which the
NaN-prediction limit of a run could hide. So a transductive model cannot be made with
:func:`drevalpy.final_model`, which is fitted before the data it will predict is known;
fit a :class:`~drevalpy.models.DRPModel` with the ``unlabelled_scope`` it will predict
instead.

Comparing transductive and inductive models
-------------------------------------------

A transductive model has an easier task: it sees the features of every held-out sample at
once. Its scores are not comparable one to one with those of an inductive model, so
reports never rank the two silently together. The leaderboard hatches the bars of
transductive models and gives medals to inductive models only, and the other plots mark
transductive models with a "†".

Checking the declaration
------------------------

Nothing stops a component from reading any entity through its ``FeatureSource``, so the
declaration alone cannot guarantee that a component is inductive. The conformance checks
in :mod:`drevalpy.testing` test it: a component not declared transductive must give each
sample or drug the same output whichever others it is given with, and its fit must read
only the entities it is fitted on.
