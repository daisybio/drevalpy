Write a predictor
=================

.. interface: python

A predictor is the model proper: it learns from a :class:`~drevalpy.plugin.PredictorInput` of
sample-drug pairs and scores new pairs. This page shows how to write one for each kind of input
and how to declare its hyperparameters and provenance. For the featurizers that feed it, see
:doc:`write_featurizer`.

Declare what the predictor reads
--------------------------------

A predictor subclasses one of four bases from ``drevalpy.plugin`` and registers with
``register_predictor(name, *, description, tags=None, reference=None, accelerator=Accelerator.NONE,
license=None, artifact_license=None, transductive=False, replace=False)``. What it reads from each
side is its ``sample_inputs`` and ``drug_inputs`` declaration, an ``Inputs``:

``Inputs.none()``
   No features on that side; config validation rejects a featurizer there.
``Inputs.matrix()``
   The side's numeric output, flattened into one design matrix.
``Inputs.blocks(*specs)``
   Named blocks, each given by its name, such as ``Inputs.blocks("gene_expression")``. A tuple
   of names means that one of them must be emitted, and ``Inputs.blocks()`` without names takes
   the featurizer's blocks as they are. The format of a block is declared by the featurizer that
   emits it, so the predictor does not repeat it.

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - Base
     - Declares
     - You implement
   * - ``FeatureFreePredictor``
     - ``Inputs.none()`` on both sides
     - ``_fit(data)``, ``_predict(data)``
   * - ``MatrixPredictor``
     - ``Inputs.matrix()`` on both sides
     - ``_fit_matrix(x, y)``, ``_predict_matrix(x)``
   * - ``SingleDrugPredictor``
     - ``Inputs.none()`` on the drug side: set ``sample_inputs`` yourself
     - ``_fit_drug(drug_id, data)``, ``_predict_drug(drug_id, model, data)``
   * - ``Predictor``
     - Nothing: set ``sample_inputs`` and ``drug_inputs`` yourself
     - ``_fit(data)``, ``_predict(data)``

Set or override a declaration on a subclass, for example ``sample_inputs = Inputs.matrix()`` on
a ``SingleDrugPredictor`` (see :ref:`how-to/extend/write_predictor:Fit one model per drug`).
Registration rejects a predictor that declares neither. When a configuration is built, each side's declaration is checked against what its
featurizer emits, so a recipe that cannot work fails before training. A grid skips such a
combination and reports the reason; see :doc:`/how-to/evaluate_component_grids`.

The public ``fit`` and ``predict`` are implemented on the base class. ``fit`` raises
``ValueError`` for an input without responses and drops pairs whose features are NaN;
``predict`` returns NaN for those pairs. Your methods never see them.

.. tab-set::

   .. tab-item:: Feature-free

      The simplest case: predict the training mean for every pair.

      .. literalinclude:: /examples/toy_mean_predictor.py
         :language: python
         :caption: docs/examples/toy_mean_predictor.py

   .. tab-item:: Matrix

      ``MatrixPredictor`` calls ``data.to_feature_matrix()`` for you, so you work on a plain
      array. This example wraps scikit-learn's ridge regression and also declares a
      hyperparameter space and a literature reference.

      .. literalinclude:: /examples/toy_ridge_predictor.py
         :language: python
         :caption: docs/examples/toy_ridge_predictor.py

   .. tab-item:: Blocks

      A block predictor reads named blocks from ``data.sample`` and ``data.drug`` (each a
      ``FeaturizerOutput``) instead of one flattened matrix. Blocks are indexed by entity, so
      expand them to one row per pair with ``data.pair_matrix(side, block)``, as the example does.

      .. literalinclude:: /examples/toy_block_predictor.py
         :language: python
         :caption: docs/examples/toy_block_predictor.py

Write a matrix predictor in a few lines
---------------------------------------

This predictor needs no scikit-learn. It solves a penalised least-squares problem on the design
matrix and declares one tunable hyperparameter.

.. code-block:: python

   import numpy as np

   from drevalpy.plugin import MatrixPredictor, register_predictor


   @register_predictor("leastSquares", description="Penalised least squares on the design matrix.")
   class LeastSquaresPredictor(MatrixPredictor):
       """Fit weights with the normal equations."""

       @classmethod
       def get_hyperparameter_space(cls):
           return {"penalty": {"type": "float", "low": 1e-6, "high": 10.0, "log": True, "default": 1e-3}}

       def _fit_matrix(self, x, y):
           penalty = self._hyperparameters["penalty"]
           design = np.hstack([x, np.ones((len(x), 1))])
           gram = design.T @ design + penalty * np.eye(design.shape[1])
           self._weights = np.linalg.solve(gram, design.T @ y)

       def _predict_matrix(self, x):
           return np.hstack([x, np.ones((len(x), 1))]) @ self._weights

Declare hyperparameters
-----------------------

Override the class method ``get_hyperparameter_space`` to declare the hyperparameters. Every
entry needs a ``default``: that value is used when nothing is tuned, and registration rejects a
space without one. A float entry also takes ``low``, ``high`` and ``log``, as in both examples
above. A setting that tuning must not draw is a ``{"type": "fixed", "default": value}`` entry, like
``fit_intercept`` of ``toyRidge``. A predictor that tunes nothing sets the class attribute
``fixed_hyperparameters = {"epochs": 10, "dropout": 0.1}`` instead of overriding the method: the
default ``get_hyperparameter_space`` turns each item into a fixed entry. The space is the only
place defaults are declared: ``default_hyperparameters()`` reads them from it. The values in
effect are available as ``self._hyperparameters``, an ``int`` or ``float`` entry as an ``int`` or
``float`` even when it came from a config file as a string, so no cast is needed. The entry types are listed in
:doc:`/reference/hyperparameters`.

Keep the fitted state in attributes
-----------------------------------

A saved model pickles the fitted predictor, so whatever ``_fit`` stores on ``self`` is saved and
restored with it; there is nothing to implement. ``is_fitted()`` is true once ``fit`` has
completed, and ``predict`` raises ``NotFittedError`` before that, so ``_predict`` need not check. An attribute that cannot be pickled, such as an open file or a training loop
object, has to be dropped in ``__getstate__``. :doc:`test_components` shows the check that a
predictor predicts the same after a pickle round trip.

.. warning::

   Saved models are serialized with joblib and pickle. Load only files you trust.

Credit the source of a ported model
-----------------------------------

``LiteratureReference`` is optional provenance metadata for components ported from a paper or
repository. Pass it as ``reference=`` to the register decorator, as ``toyRidge`` does above. It
does not change training, composition or saved models. Give it the ``repo_url`` of the original
code, a citation (``citation_text``, ``citation_doi`` or both) and ``deviations``, which says how
the port differs from the original. A component with a reference should also pass ``license=``,
the license of the code it was ported from; see the next section.

.. code-block:: python

   from drevalpy.plugin import LiteratureReference

   reference = LiteratureReference(
       repo_url="https://github.com/example/original-model",
       citation_text="Example et al., 2024.",
       deviations="Uses ridge regression instead of the original network.",
   )

Declare accelerator use and licenses
------------------------------------

Three more decorator arguments describe a component. ``drevalpy list predictors NAME`` and
``drevalpy describe MODEL`` show them, and none of them changes what the component computes.

``accelerator``
   An ``Accelerator`` from ``drevalpy.plugin``. ``Accelerator.NONE`` (the default) means the
   component runs on the CPU only. ``Accelerator.OPTIONAL`` means it uses a torch accelerator,
   such as a CUDA GPU or Apple MPS, when torch finds one, and the CPU otherwise.
   ``Accelerator.REQUIRED`` means it cannot run without one: ``DRPModel.train`` and ``predict``
   then raise ``DrEvalError`` on a machine without an accelerator. A model takes the strongest
   level of its predictor and featurizers. The level is only a declaration: pick the device
   with ``select_device(level)`` from ``drevalpy.plugin``, which returns the torch device the
   built-in components would use and honours ``DREVALPY_FORCE_CPU``
   (:doc:`/reference/environment`), or ``lightning_accelerator(level)`` for the
   ``accelerator`` argument of a Lightning ``Trainer``. A predictor can subclass
   ``DevicePicklingMixin`` instead, which calls ``select_device`` for it; see
   :ref:`how-to/extend/write_predictor:Train a torch network`.
``license``
   The SPDX license of the code the component was ported from, such as ``"MIT"`` or
   ``"GPL-3.0-only"``; use ``"NOASSERTION"`` when that code has no license. Without it, the
   component has the license of the installed package that ships it, read from the package's
   ``License-Expression`` metadata (the ``license`` field of its ``pyproject.toml``). A component
   from a loose extension file, or from a package without that field, has ``NOASSERTION``.
``artifact_license``
   The SPDX license of the third-party files the component downloads, such as pretrained
   weights, embeddings or gene sets. Leave it out when the component downloads none.

.. code-block:: python

   import numpy as np

   from drevalpy.plugin import Accelerator, FeatureFreePredictor, register_predictor


   @register_predictor(
       "portedMean",
       description="Predict the mean training response.",
       reference=reference,
       accelerator=Accelerator.OPTIONAL,
       license="Apache-2.0",
       artifact_license="CC-BY-4.0",
   )
   class PortedMean(FeatureFreePredictor):
       def _fit(self, data):
           self._mean = float(np.mean(data.response))

       def _predict(self, data):
           return np.full(len(data), self._mean)

Declare a transductive predictor
--------------------------------

A predictor that needs the features of the samples or drugs it will predict while it is
fitted, such as one that builds a similarity graph over all of them, registers with
``transductive=True``. Only then does ``fit`` get them: ``data.unlabelled`` is an
``UnlabelledEntities`` whose ``sample_ids`` and ``drug_ids`` have rows in ``data.sample`` and
``data.drug``, read through ``rows_for``. For every other predictor ``data.unlabelled`` is
``None``. The fitted model then predicts only the samples and drugs its fit saw, and results
mark it as transductive; :doc:`/explanation/transductive` says what it may and may not see.

.. code-block:: python

   import numpy as np

   from drevalpy.plugin import Inputs, Predictor, Side, register_predictor


   @register_predictor("nearestLabelled", description="The mean response of the nearest sample.", transductive=True)
   class NearestLabelled(Predictor):
       sample_inputs = Inputs.matrix()
       drug_inputs = Inputs.none()

       def _fit(self, data):
           features, rows = data.entity_matrix(Side.SAMPLE)
           labelled = np.unique(rows)
           means = np.bincount(rows, weights=data.response, minlength=len(features)) / np.maximum(
               np.bincount(rows, minlength=len(features)), 1
           )
           self._mean = dict(zip(data.sample.entity_ids[labelled].tolist(), means[labelled]))
           if data.unlabelled is not None:
               for sample, row in zip(data.unlabelled.sample_ids, data.sample.rows_for(data.unlabelled.sample_ids)):
                   nearest = labelled[np.argmin(np.linalg.norm(features[labelled] - features[row], axis=1))]
                   self._mean[sample] = self._mean[data.sample.entity_ids[nearest]]

       def _predict(self, data):
           return np.array([self._mean[sample] for sample in data.sample_ids])

Train a torch network
---------------------

A predictor that trains a torch network of its own can use the training loops the built-in
literature models share. All of them are on ``drevalpy.plugin``, and none imports torch before
it is called, so a predictor module that imports them still loads without torch:

``run_epoch(model, loader, batch_loss, optimizer, *, max_grad_norm=None) -> float``
   One epoch over ``loader``. ``batch_loss(batch)`` returns the loss tensor of one batch and
   moves the batch to the device itself. With an optimizer the model trains, each batch is
   back-propagated, optionally clipped to ``max_grad_norm`` and stepped; with ``None`` the model
   is evaluated without gradients. Returns the mean batch loss.
``train_for_epochs(model, run, train, optimizer, scheduler=None)``
   Runs ``FixedEpochRun(epochs)`` training epochs of ``train``, an ``Epoch(loader, batch_loss)``,
   steps ``scheduler`` after each one and keeps the last weights.
``train_with_early_stopping(model, run, train, validation, optimizer, device, *, max_grad_norm=None)``
   Runs a training and a validation ``Epoch`` per epoch for at most ``run.epochs`` epochs,
   clipping the training gradients to ``max_grad_norm`` when given.
   ``run`` is an ``EarlyStoppingRun(epochs=..., model_name=..., patience=..., checkpoint_dir=...)``:
   the best weights go to a fresh file below ``checkpoint_dir``, training stops after ``patience``
   epochs without a validation loss lower by more than ``min_improvement`` (default ``0.0``), and
   the best weights are loaded onto ``device`` at the end; when no epoch improves, the last
   weights stay.
``DevicePicklingMixin``
   Put first among the bases. It selects the device into ``self._device`` on construction and
   leaves it out of the pickle; after loading, it selects a device again and moves the modules
   named in the class attribute ``device_modules`` (default ``("_model",)``) there, so a model
   fitted on a GPU loads on a machine without one.

The loops report every epoch through ``log_epoch`` (see the next section). This predictor fits
a linear layer on the gene expression of each pair, with early stopping:

.. code-block:: python

   from dataclasses import replace

   import numpy as np

   from drevalpy import synthetic
   from drevalpy.plugin import (
       DevicePicklingMixin,
       EarlyStoppingRun,
       Epoch,
       Inputs,
       Predictor,
       Side,
       register_predictor,
       train_with_early_stopping,
   )
   from drevalpy.testing import PREDICTOR_CHECKS, build_synthetic_input


   def pair_loader(data, *, shuffle):
       import torch

       features = torch.as_tensor(data.pair_matrix(Side.SAMPLE, "gene_expression"))
       response = torch.as_tensor(data.response, dtype=torch.float32)
       pairs = torch.utils.data.TensorDataset(features, response)
       return torch.utils.data.DataLoader(pairs, batch_size=64, shuffle=shuffle)


   @register_predictor("torchLinear", description="A linear layer on gene expression, early-stopped.")
   class TorchLinear(DevicePicklingMixin, Predictor):
       sample_inputs = Inputs.blocks("gene_expression")
       drug_inputs = Inputs.none()
       requires_early_stopping = True
       fixed_hyperparameters = {"epochs": 5, "patience": 2}

       def _fit(self, data):
           import torch

           width = data.sample.blocks["gene_expression"].values.shape[1]
           self._model = torch.nn.Linear(width, 1).to(self._device)

           def batch_loss(batch):
               features, response = (tensor.to(self._device) for tensor in batch)
               return torch.nn.functional.mse_loss(self._model(features).squeeze(-1), response)

           train_with_early_stopping(
               self._model,
               EarlyStoppingRun(
                   epochs=self._hyperparameters["epochs"],
                   patience=self._hyperparameters["patience"],
                   model_name="torchLinear",
                   checkpoint_dir=data.training_context.checkpoint_dir,
               ),
               Epoch(pair_loader(data, shuffle=True), batch_loss),
               Epoch(pair_loader(data.stopping, shuffle=False), batch_loss),
               torch.optim.Adam(self._model.parameters(), lr=1e-2),
               self._device,
           )

       def _predict(self, data):
           import torch

           features = torch.as_tensor(data.pair_matrix(Side.SAMPLE, "gene_expression")).to(self._device)
           self._model.eval()
           with torch.no_grad():
               return self._model(features).squeeze(-1).cpu().numpy()


   data = build_synthetic_input(synthetic(), sample_block_names=("gene_expression",))
   held_out = np.random.default_rng(0).random(len(data)) < 0.2
   for check in PREDICTOR_CHECKS:
       check(TorchLinear, replace(data[~held_out], stopping=data[held_out]))

Fit one model per drug
----------------------

A single-drug predictor fits one model per drug and reads no drug features. Subclass
``SingleDrugPredictor``, declare ``sample_inputs`` and implement two hooks, each of which sees a
``PredictorInput`` with the pairs of one drug:

``_fit_drug(drug_id, data)``
   Returns the fitted model of the drug, or ``None`` to leave the drug without one.
``_predict_drug(drug_id, model, data)``
   Scores the drug's pairs with what ``_fit_drug`` returned.

The base class routes the pairs by ``data.drug_ids`` and predicts NaN for the pairs of a drug
it has no model for, such as a drug that was not in the training data. With ``--n-jobs``
(``n_jobs`` in Python) above 1 it fits the drugs in parallel worker processes, and it seeds
each drug from the run seed and the drug ID, so the fitted models do not depend on ``n_jobs``.
The built-in single-drug models, ``MOLIR`` and ``SuperFELTR`` among them, run on the CPU: many
drugs are fitted in parallel and each of their fits is short, so moving every small fit to a GPU
costs more than it saves. Declare ``accelerator=`` only when a per-drug fit gains from one, as a
tabular foundation model does. This example fits one ridge regression per drug:

.. literalinclude:: /examples/toy_single_drug_predictor.py
   :language: python
   :caption: docs/examples/toy_single_drug_predictor.py

``_fit_drug`` may run in a worker process, so make sure that it works there:

- **Do not start processes yourself.** Nested workers multiply the number of processes beyond
  ``n_jobs``. Use ``num_workers=0`` for a PyTorch ``DataLoader``, and leave the thread count of
  scikit-learn and PyTorch alone: the worker already limits it to one.
- **Do not write to a fixed path that the drugs share.** Write checkpoints below
  ``data.training_context.checkpoint_dir``: in the input of ``_fit_drug`` it is already a
  directory of the drug's own. Turn off the default logger of PyTorch Lightning, which
  writes to ``lightning_logs/`` in the working directory and makes concurrent fits race for the
  same version directory. ``run_lightning_fit`` never uses it: it reports every epoch through
  ``log_epoch`` (next bullet).
- **Report epochs with ``log_epoch``.** A training loop of your own calls
  ``log_epoch(epoch, max_epochs, {"train_loss": ...})`` from ``drevalpy.plugin`` once per epoch,
  as the built-in models and the loops above do. It writes the debug log line and the W&B row,
  under the drug's name, and what it logs in a worker reaches the parent's log and W&B run. A
  predictor that trains several networks one after the other, such as an autoencoder and then a
  regressor, wraps each in ``with fit_scope("autoencoder"):`` so its curves get keys of their
  own. Do not call ``print``, ``wandb.log`` or a progress bar: a worker's output would be lost or
  interleaved.
- **Return the fitted model instead of storing it on ``self``.** A worker fits a copy of the
  predictor, so an attribute that ``_fit_drug`` sets is lost. The base class collects the
  returned models in the parent predictor and saves them with it.

Read response layers
--------------------

A predictor can train on more of a pair than its response, such as the CurveCurator verdict
``regulation`` that ``SingleDrugMorgoth`` turns into classes. Name the response layers the fit
reads in the class attribute ``response_layers``. The fit then finds them in
``data.response_layers``, a mapping from each name to one value per pair:

- **Training only.** The mapping is empty at prediction, so ``_predict`` must not read it.
- **Not transformed.** The response transformation changes ``data.response`` but leaves the
  layers as the dataset stores them.
- **Possibly missing.** A layer the dataset lacks is left out of the mapping, so the fit must
  cope without it, for example with ``data.response_layers.get(name)``.

This baseline predicts the mean response of the training pairs whose curve goes down, and the
mean of all pairs when the dataset has no ``regulation`` layer:

.. code-block:: python

   import numpy as np

   from drevalpy.plugin import FeatureFreePredictor, register_predictor


   @register_predictor("downMean", description="Predict the mean response of the down-regulated pairs.")
   class DownMean(FeatureFreePredictor):
       response_layers = ("regulation",)

       def _fit(self, data):
           regulation = data.response_layers.get("regulation")
           down = np.ones(len(data), dtype=bool) if regulation is None else regulation == -1
           self._mean = float(np.mean(data.response[down if down.any() else slice(None)]))

       def _predict(self, data):
           return np.full(len(data), self._mean)

``build_synthetic_input(..., response_layers=)`` from ``drevalpy.testing`` builds an input that
carries the layers, and the conformance checks below pass the predictor's ``response_layers``
for you.

Check that it works
-------------------

Run the shipped conformance checks on your predictor with a synthetic input from ``drevalpy.testing``,
then use it in a model. The first block needs no dataset files; the second trains the
feature-free baseline defined below through the Python API.

.. code-block:: python

   from drevalpy import synthetic
   from drevalpy.testing import PREDICTOR_CHECKS, build_synthetic_input

   dataset = synthetic(omics=["gene_expression"])
   data = build_synthetic_input(dataset, sample_block_names=("gene_expression",))
   for check in PREDICTOR_CHECKS:
       check(LeastSquaresPredictor, data)

.. code-block:: python

   import numpy as np

   import drevalpy
   from drevalpy import ModelSpec
   from drevalpy.plugin import FeatureFreePredictor, register_predictor


   @register_predictor("meanBaseline", description="Predict the mean training response.")
   class MeanBaseline(FeatureFreePredictor):
       def _fit(self, data):
           self._mean = float(np.mean(data.response))

       def _predict(self, data):
           return np.full(len(data), self._mean)


   spec = ModelSpec.from_name("meanBaseline")
   results = drevalpy.experiment([spec], dataset, "LSO", tuning=None)

``ModelSpec.from_name`` reads a name that is not a zoo preset as a recipe; a feature-free
predictor is a recipe of its own name. To report the model under another name, build the spec
as ``ModelSpec("MeanBaseline", from_recipe("meanBaseline"))`` with ``from_recipe`` from
``drevalpy.models.config``.

Next steps
----------

- Test and package your component: :doc:`test_components`, :doc:`publish_plugin`.
- Make it visible to ``drevalpy`` commands: :doc:`load_extensions`.
- Recipe grammar and the hyperparameter key format: :doc:`/reference/recipes`,
  :doc:`/reference/hyperparameters`.
