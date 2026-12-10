Choose models for an experiment
===============================

.. interface: both

This page shows how to pick the models for an experiment: which baselines to include, how to
find a model that fits your data, how to select it by name, and how to compose a model that is
not in the zoo.

The examples use the simulated dataset, so they run offline. :doc:`/how-to/list_available`
shows how to print every name used here.

Start with baselines
--------------------

A score means little without a reference. Include at least one **naive baseline**: a predictor
that uses no features beyond the identities of the sample, the drug or the tissue. A model has
to beat the baseline that knows the same entity it is evaluated on.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Zoo name
     - Prediction
   * - ``NaivePredictor``
     - The mean response of the training pairs
   * - ``NaiveDrugMeanPredictor``
     - The mean response of the pair's drug
   * - ``NaiveSampleMeanPredictor``
     - The mean response of the pair's sample
   * - ``NaiveTissueMeanPredictor``
     - The mean response of the pair's tissue
   * - ``NaiveTissueDrugMeanPredictor``
     - The mean response of the pair's tissue-drug combination
   * - ``NaiveMeanEffectsPredictor``
     - The training mean plus effects for the pair's sample and drug
   * - ``NaiveTissueDrugEffectsPredictor``
     - ``NaiveMeanEffectsPredictor`` plus the offset of the pair's tissue-drug combination, shrunk by
       how few training pairs it rests on

A baseline that looks up an entity falls back to the global mean when the entity is not in the
training set. The split mode decides when that happens: in leave-drug-out (``LDO``), no test
drug has been seen, so ``NaiveDrugMeanPredictor`` predicts the same as ``NaivePredictor``. The
same holds for ``NaiveSampleMeanPredictor`` in ``LSO`` and ``NaiveTissueMeanPredictor`` in
``LTO``. ``NaiveTissueDrugEffectsPredictor`` falls back to the mean effects instead, and is the
baseline to beat for a model that should predict more than how a drug's response differs between
tissues. Run the baselines that suit your split mode, as in this example:

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      The command line selects models by zoo name, or by recipe (see below).

      .. code-block:: bash

         drevalpy synthetic --output toy.h5mu
         drevalpy experiment NaivePredictor NaiveDrugMeanPredictor toy.h5mu LDO \
             --output results_baselines --no-tuning

      The summary at the end shows identical scores:

      .. code-block:: text

         ExperimentResult
             Dataset: SYNTHETIC
             Split mode: LDO
             Normalized by: None
             Models: 2
                 NaivePredictor (5 folds): MSE=15.9782, RMSE=3.8959, MAE=3.3018, R^2=-1.0724, Pearson=0.0000, Spearman=0.0000, Kendall=0.0000
                 NaiveDrugMeanPredictor (5 folds): MSE=15.9782, RMSE=3.8959, MAE=3.3018, R^2=-1.0724, Pearson=0.0000, Spearman=0.0000, Kendall=0.0000

   .. tab-item:: Python
      :sync: python

      ``ModelSpec.from_name`` turns a zoo name, or a recipe (see below), into a model.

      .. code-block:: python

         import drevalpy
         from drevalpy import ModelSpec

         dataset = drevalpy.synthetic()
         baselines = [ModelSpec.from_name(name) for name in ["NaivePredictor", "NaiveDrugMeanPredictor"]]
         results = drevalpy.experiment(baselines, dataset, "LDO", tuning=None)
         print(results)

      The ``print`` shows the same scores for both models:

      .. code-block:: text

         ExperimentResult
             Dataset: SYNTHETIC
             Split mode: LDO
             Normalized by: None
             Models: 2
                 NaivePredictor (5 folds): MSE=15.9782, RMSE=3.8959, MAE=3.3018, R^2=-1.0724, Pearson=0.0000, Spearman=0.0000, Kendall=0.0000
                 NaiveDrugMeanPredictor (5 folds): MSE=15.9782, RMSE=3.8959, MAE=3.3018, R^2=-1.0724, Pearson=0.0000, Spearman=0.0000, Kendall=0.0000

Find a model that fits your data
--------------------------------

Every model other than a baseline is a **zoo preset**: a recipe of a sample featurizer, a drug
featurizer and a predictor. Ask three questions of a preset.

**Does the dataset hold the features it reads?**
   The sample featurizer reads one or more views of the dataset, such as ``gene_expression`` or
   ``methylation``. ``scaledGeneExpression``, for example, reads ``gene_expression``. A preset
   whose view the dataset lacks fails when it trains, with an error that lists the views the
   dataset has. Check the dataset before you start: the ``Modalities`` lines of a printed
   dataset show its views, as in :doc:`/how-to/load_and_split`. The drug featurizer
   ``fingerprints`` needs the SMILES of the drugs, which datasets carry. Most presets also
   keep a shipped gene list, such as ``landmark_genes``, and stop with an error that names
   the list if the view lacks genes of it; see :doc:`/how-to/bring_your_own_data`.

**Is it a single-drug or a multi-drug model?**
   A multi-drug model trains once on all drugs. A single-drug model, such as
   ``SingleDrugElasticNet``, fits one estimator per drug and uses only the features of the
   samples. ``Scope`` in ``drevalpy list zoo-presets`` shows which a preset is.

**Is it a literature model or an ablation?**
   ``Precily``, ``SRMF``, ``MOLIR``, ``SuperFELTR``, ``PharmaFormer``, ``DIPK``, ``SparseGO``,
   ``EnsembleMF``, ``PaccMann`` and ``SingleDrugMorgoth`` reimplement published methods, and
   :doc:`/explanation/literature_models` lists how each differs from its paper.
   ``DrugGNN`` is a native model rather than a literature model: a simple graph convolution
   network on the molecular graph of the drug and the landmark genes, inspired by GraphDRP.
   ``RandomForestAEMolGNet`` gives a random forest the autoencoder and MolGNet features of
   ``DIPK``, which separates the effect of the features from that of the network.
   ``SingleDrugKNN`` is a k-nearest-neighbours model that fits one estimator per drug, with
   mRMR feature selection.

**What does it need installed or downloaded?**
   Predictors built on PyTorch, such as the neural networks, need one of the PyTorch extras
   from :doc:`/how-to/install`, and ``SingleDrugMorgoth`` needs the ``morgoth`` extra. Some
   featurizers, such as ``chemberta`` and ``molgnet``, fetch pre-trained artifacts on first use;
   see :doc:`/reference/environment`.

:doc:`/reference/model_zoo` describes every preset, and :doc:`/reference/components` the
featurizers and predictors behind them. Look up one preset to see its parts:

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      .. code-block:: bash

         drevalpy list zoo-presets RandomForest

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         from drevalpy.models import zoo

         config = zoo.get("RandomForest")
         print(config.scope.value, config.sample_featurizer.name, config.predictor.name)

      .. code-block:: text

         multi_drug scaledGeneExpression randomForest

Models with hyperparameters are tuned unless you turn tuning off, which adds one fit per trial. :doc:`/how-to/tune_hyperparameters` shows how to keep that cheap.

Compose a model that is not in the zoo
--------------------------------------

Combine the parts yourself when no preset fits, for example a different featurizer on a
different view. A recipe names the parts: ``pca[gene_expression]:fingerprints:ridge`` reads as a
PCA of the ``gene_expression`` view, Morgan fingerprints of the drugs, and a ridge regression.
:doc:`/reference/recipes` has the full syntax.

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      The command line accepts a recipe wherever it accepts a zoo name. Quote it, because the
      brackets mean something to a shell. The model is reported under the recipe:

      .. code-block:: bash

         drevalpy experiment NaivePredictor "pca[gene_expression]:fingerprints:ridge" toy.h5mu LDO \
             --output results_recipe --no-tuning

      .. code-block:: text

         ExperimentResult
             Dataset: SYNTHETIC
             Split mode: LDO
             Normalized by: None
             Models: 2
                 NaivePredictor (5 folds): MSE=15.9782, RMSE=3.8959, MAE=3.3018, R^2=-1.0724, Pearson=0.0000, Spearman=0.0000, Kendall=0.0000
                 pca[gene_expression]:fingerprints:ridge (5 folds): MSE=14.0144, RMSE=3.6012, MAE=3.0674, R^2=-0.7883, Pearson=0.4149, Spearman=0.3998, Kendall=0.3003

      To give your combination a short name, put a YAML file in an extension directory, here
      ``my_models/PcaRidge.yaml``:

      .. code-block:: yaml

         sample_featurizer: pca[gene_expression]
         drug_featurizer: fingerprints
         predictor: ridge

      The file name is the zoo name. Load the directory with the global ``-e`` option, then use
      the name like any other:

      .. snippet: skip

      .. code-block:: bash

         drevalpy -e my_models experiment NaivePredictor PcaRidge toy.h5mu LDO --no-tuning

      See :doc:`/how-to/extend/load_extensions` for extension directories and
      :doc:`/reference/extension_files` for the file format. A zoo name may not reuse a built-in
      zoo name.

   .. tab-item:: Python
      :sync: python

      ``ModelSpec.from_name("pca[gene_expression]:fingerprints:ridge")`` accepts the recipe and
      reports the model under the recipe. To choose the name yourself, wrap the recipe in a
      ``ModelSpec``:

      .. code-block:: python

         from drevalpy.models.config import from_recipe

         ridge = ModelSpec("PcaRidge", from_recipe("pca[gene_expression]:fingerprints:ridge"))
         results = drevalpy.experiment([baselines[0], ridge], dataset, "LDO", tuning=None)
         print(results)

      The ``print`` shows that the model beats the baseline, which is the point of including
      the baseline:

      .. code-block:: text

         ExperimentResult
             Dataset: SYNTHETIC
             Split mode: LDO
             Normalized by: None
             Models: 2
                 NaivePredictor (5 folds): MSE=15.9782, RMSE=3.8959, MAE=3.3018, R^2=-1.0724, Pearson=0.0000, Spearman=0.0000, Kendall=0.0000
                 PcaRidge (5 folds): MSE=14.0144, RMSE=3.6012, MAE=3.0674, R^2=-0.7883, Pearson=0.4149, Spearman=0.3998, Kendall=0.3003

To compare many combinations at once instead of writing each recipe, use a grid; see
:doc:`/how-to/evaluate_component_grids`. To write a featurizer or a predictor of your own, see :doc:`/how-to/extend/write_predictor` and
:doc:`/tutorials/own_predictor`.
