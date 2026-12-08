Write a featurizer
==================

.. interface: python

A featurizer turns the views of one side of a dataset (or just the identifiers) into the
numeric, graph or ragged blocks a predictor consumes. This page shows how to write one and
register it. The components in ``docs/examples/`` are imported and checked on every docs
build, so the code shown here keeps working. The toy names they register are listed in
:doc:`/reference/examples`.

Import from ``drevalpy.plugin``
-------------------------------

``drevalpy.plugin`` is the supported import surface for components. It re-exports every
base class, value type and registration decorator you need. Only these names are a
compatibility promise: deeper module paths still import, but a refactor may move them
without a deprecation cycle.

.. code-block:: python

   from drevalpy.plugin import (
       FeatureSource,
       Featurizer,
       FeaturizerOutput,
       register_featurizer,
   )

Implement ``fit`` and ``transform``
-----------------------------------

Subclass ``Featurizer`` and register the class with ``register_featurizer(name, *, side,
description, tags=None, reference=None, accelerator=Accelerator.NONE, license=None,
artifact_license=None, transductive=False, replace=False)``. ``reference``, ``accelerator``, ``license`` and
``artifact_license`` work as for a predictor; see
:ref:`how-to/extend/write_predictor:Declare accelerator use and licenses`. ``transductive=True``
declares a featurizer that fits on the samples or drugs it will transform for prediction, or whose
output for one entity depends on the others transformed with it; see :doc:`/explanation/transductive`. Declare
``artifact_license`` when the featurizer downloads files such as pretrained embeddings. ``side`` is ``Side.SAMPLE`` or ``Side.DRUG``: a
featurizer works on exactly one side, and each side has a registry of its own, so the name
only has to be unique within that side. The decorator sets ``name`` and ``side`` on the class.
A model that uses the featurizer on the other side is rejected, because that side's registry
does not know the name. The featurizer implements ``transform`` and, when it learns from the
training entities, ``fit``:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Method
     - Responsibility
   * - ``fit(source, entities)``
     - Learn whatever ``transform`` needs from the training entities, and return ``self``.
       The default learns nothing. ``entities`` is a ``FitEntities``: ``entities.train`` holds
       the unique training entity IDs; ``entities.train_pairs`` and ``entities.es_pairs`` repeat
       an entity once per training or early-stopping pair, for a featurizer that weights entities
       by their pairs, and are ``None`` when there are none. ``entities.unlabelled`` holds the
       entities the model will predict that have no training pair, for a featurizer registered with
       ``transductive=True``, and is ``None`` for every other one.
   * - ``transform(source, ids)``
     - Return a ``FeaturizerOutput(ids, blocks)``: the entity IDs and a mapping of block name to
       ``FeatureBlock``. Keep the order of ``ids``, which may be empty. A matrix predictor reads
       ``result.concatenated``, all numeric blocks side by side in insertion order.
       A featurizer that learns in ``fit`` raises ``NotFittedError`` (from ``drevalpy.plugin``)
       when ``transform`` runs before it.

``source`` is a ``FeatureSource`` for the featurizer's side. ``source.view(view, ids)`` reads rows of a view, ``source.feature_names(view)`` its
column names, and ``view in source`` tells whether the dataset holds it. ``smiles(ids)``,
``target_genes(ids)``, ``native_ids(ids)``, ``graphs(ids)``, ``tissue(ids)`` and ``uns(key)`` read the SMILES
strings, the target genes of each drug, the IDs of each drug in its source dataset (the GDSC ``DRUG_ID``, as a
tuple per drug), drug graphs, tissue labels and dataset-level payloads.
``target_genes`` returns one ``frozenset`` of gene symbols per drug, parsed from the curated
``target_gene_all`` annotation (Probes & Drugs), with a complex such as ``MAP2K1,MAP2K2`` split
into its genes and an empty set for a drug without an annotation.
A sample view stored as a modality can carry layers, such as the raw ``counts`` behind
``gene_expression``: ``source.layers(view)`` lists them, ``source.view(view, ids, layer="counts")``
reads one with the view's column names (as does ``view_matrix(..., layer="counts")``), and
``source.expression_unit(view, layer="counts")`` gives its unit.

Model training calls both methods only with usable entity IDs: it drops the entities whose
input row is entirely NaN (``valid_mask``) beforehand and pads NaN rows back in afterwards. The
featurizer itself never sees them. A fitted featurizer is saved with the model by pickling
it, so keep its fitted state in ordinary attributes.

Declare what it reads and emits
-------------------------------

These class attributes and class methods are read without fitting anything, so a model that
cannot work is rejected when its configuration is built:

``input_views``
   The views the featurizer reads, such as ``("gene_expression",)``. Leave it empty for a
   featurizer that needs only entity IDs. ``valid_mask`` checks the first of them for all-NaN
   rows.
``output_blocks(config)``
   The blocks the featurizer emits, as a mapping from block name to ``FeatureFormat``, such as
   ``{"ones": FeatureFormat.NUMERIC_MATRIX}``. The default is one
   ``numeric_matrix`` block named after the configured ``view``, else after the first input
   view. Override it when your blocks are named otherwise or are not numeric. Config validation
   compares these blocks with what the predictor reads.

A featurizer whose ``view`` parameter has a named default, such as ``view: str = "gene_expression"``,
reads one of its ``input_views``: a config naming another view is rejected with the valid ones. A
config may name a view only when ``__init__`` has a ``view`` parameter, and set only options and
search-space keys that are parameters of ``__init__``; a constructor with ``**kwargs`` takes any key.

A featurizer that takes the view from the config declares no ``input_views`` and gives
``__init__`` a ``view`` parameter without a default; the config must then name the view, as in
``myFeaturizer[methylation]``. Such a featurizer overrides ``valid_mask`` to return
``all_nan_rows_mask(source, self._view, ids)``, so the configured view is the one checked for
NaN rows. Its hyperparameters are declared like a predictor's, with
``get_hyperparameter_space`` (see :doc:`write_predictor`), and are passed to ``__init__`` as
keyword arguments.

Give each ``int``, ``float`` or ``pow2`` entry a ``grid``, such as
``"grid": [64, 128, 256]`` next to ``"default": 128``: a short list of values that
per-drug tuning draws the featurizer value from, together with the default. Without a grid the entry stays at
its default in per-drug tuning. Multi-drug tuning ignores the grid.

Registration rejects a class that is not a ``Featurizer``, still has unimplemented abstract
methods, declares malformed views, or has a hyperparameter entry without a
``default`` or with an invalid ``grid``.

A featurizer that reads a view
------------------------------

This sample featurizer standardizes the ``gene_expression`` view with statistics learned on
the training samples. ``view_matrix`` reads the view with its columns in the order recorded
at fit, and raises ``FeatureMismatchError`` when a fitted feature is missing. ``dense_result``
wraps a matrix as a result with one numeric block.

.. literalinclude:: /examples/toy_sample_featurizer.py
   :language: python
   :caption: docs/examples/toy_sample_featurizer.py

A featurizer that reads only identifiers
----------------------------------------

This drug featurizer reads no view and overrides ``output_blocks``, because its block is not
named after a view. It works against any dataset, including a response-only one.

.. literalinclude:: /examples/toy_drug_featurizer.py
   :language: python
   :caption: docs/examples/toy_drug_featurizer.py

Use one featurizer on both sides
--------------------------------

A featurizer whose logic does not depend on the side is written once and registered once per
side, as a subclass each. The two registrations may share the name. The built-in ``oneHot``,
``constant``, ``concatFeaturizers`` and ``view`` featurizers work this way.

.. code-block:: python

   from collections.abc import Mapping
   from typing import Any

   import numpy as np

   from drevalpy.plugin import (
       FeatureFormat,
       Featurizer,
       dense_result,
       Side,
       register_featurizer,
   )


   class OnesFeaturizer(Featurizer):
       """Emit one column of ones per entity."""

       @classmethod
       def output_blocks(cls, config: Mapping[str, Any]) -> dict[str, FeatureFormat]:
           return {"ones": FeatureFormat.NUMERIC_MATRIX}

       def transform(self, source, ids):
           return dense_result(ids, "ones", np.ones((len(ids), 1)), None)


   @register_featurizer("myOnes", side=Side.SAMPLE, description="A constant column per sample.")
   class SampleOnesFeaturizer(OnesFeaturizer):
       """Ones per sample."""


   @register_featurizer("myOnes", side=Side.DRUG, description="A constant column per drug.")
   class DrugOnesFeaturizer(OnesFeaturizer):
       """Ones per drug."""

.. code-block:: python

   from drevalpy.registry.featurizer import featurizer_registries

   assert "myOnes" in featurizer_registries["sample"]
   assert "myOnes" in featurizer_registries["drug"]

.. _write-featurizer-stored:

Reuse pre-computed features
---------------------------

A featurizer that needs no fitting, whose output for an entity depends only on that entity's
own data and on its settings, can have its output stored in the dataset as a view by
``drevalpy.data.precompute`` (see :doc:`/reference/components`). To take part, subclass
``drevalpy.plugin.PrecomputableFeaturizer``:

- call ``super().__init__(view, settings)`` with the view that holds the output and the
  hyperparameter values that decide it, such as ``{"radius": 2, "n_bits": 2048}``;
- implement ``compute(source, ids)``, which returns one dense row per entity;
- list the views ``compute`` reads in ``source_views``, so ``precompute_all`` skips a dataset
  that lacks them.

The base class implements ``fit``, ``transform`` and ``valid_mask``. It reads the view when the
dataset holds it and the settings recorded for it equal its own, or, for a view without a record
(a view the dataset ships), when its own settings are the defaults of
``get_hyperparameter_space``; otherwise it calls ``compute``. A model with tuned settings
therefore never reads a view that was computed with other ones. The built-in ``fingerprints``,
``chemberta``, ``smilesvec`` and ``bionic`` featurizers work this way.

Next steps
----------

- Check that your featurizers pass the shipped checks: :doc:`test_components`.
- Make them available to the CLI and to other processes: :doc:`load_extensions`.
- Ship them as an installable package: :doc:`publish_plugin`.
- Use them in a recipe: :doc:`/reference/recipes`.
