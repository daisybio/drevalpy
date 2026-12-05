Run folds in parallel and combine them
======================================

.. interface: both

``experiment`` trains every model on every fold in one process. To spread the work over several
processes, machines or cluster jobs, run its steps as separate jobs: split the dataset once, train
each model on each fold as its own job, train the stress tests of each fold after its original run,
and combine the finished runs into one experiment. The combined experiment gives the same runs as
``experiment`` with the same settings, tuned stress tests included, and every later step (reports,
loading, metrics) works on it as on any other. This page shows the steps.
:doc:`/explanation/experiment_pipeline` explains why they come in this order, and what
``experiment`` adds when it runs them in one process. :doc:`/how-to/run_experiment` covers the
single-process route and :doc:`/reference/results` the files the steps write.

The examples use the simulated dataset and ``ElasticNet``, which runs offline in seconds, with two
folds and two tuning trials. For more models, repeat the training steps once per model and fold.

Split the dataset into folds
----------------------------

Write the folds to disk once, before any job starts, so that every job reads the same split.
The fold files are small and hold only masks over the pairs of the dataset; see
:doc:`/how-to/load_and_split`.

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      .. code-block:: bash

         drevalpy synthetic --output toy.h5mu
         drevalpy split toy.h5mu LSO --output splits --n-splits 2

      The command writes ``splits/fold_0.npz`` and ``splits/fold_1.npz``. Instead of the file it
      accepts a registered dataset name, as ``run`` does.

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         import drevalpy
         from drevalpy import ModelSpec, Tuning

         dataset = drevalpy.synthetic()
         folds = drevalpy.split(dataset, "LSO", n_splits=2)
         print(len(folds))

      .. code-block:: text

         2

Train the original runs
-----------------------

One ``run`` call trains one model on one fold and returns one run. The run on the original data
and the original fold is the **original run** of that fold, and the only one that is tuned. Its
options match the ones of ``experiment`` that apply to a single fit: ``--tuning-trials``,
``--tuning-metric``, ``--response-transformation`` and ``--seed``; see
:doc:`/how-to/tune_hyperparameters`. Keep the default seed unless you also change it in the
comparison runs, because the seed and the fold decide the result. The normalization reference
``NaiveMeanEffectsPredictor`` always trains on the untransformed response, in ``run`` as in
``experiment``, so pass every job the same ``--response-transformation`` as you would pass
``experiment``: the normalized metrics match.

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      The command takes the model, the dataset file and a fold file, and writes the run to ``--output``.
      Each call is independent and can run on its own machine:

      .. code-block:: bash

         drevalpy run ElasticNet toy.h5mu splits/fold_0.npz --tuning-trials 2 --output runs/ElasticNet_0.npz
         drevalpy run ElasticNet toy.h5mu splits/fold_1.npz --tuning-trials 2 --output runs/ElasticNet_1.npz

      Each call ends with the path of the run it wrote:

      .. code-block:: text

         Result: ElasticNet on SYNTHETIC (fold 0) -> runs/ElasticNet_0.npz

      On a machine with a shell, a loop does the same. A job scheduler runs the body of the loop
      once per task instead:

      .. snippet: skip
      .. code-block:: bash

         for i in 0 1; do
             drevalpy run ElasticNet toy.h5mu splits/fold_$i.npz --tuning-trials 2 \
                 --output runs/ElasticNet_$i.npz &
         done
         wait

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         spec = ModelSpec.from_name("ElasticNet")
         tuning = Tuning(n_trials=2)
         originals = [drevalpy.run(spec, dataset, fold, tuning=tuning) for fold in folds]
         print(len(originals))

      .. code-block:: text

         2

      ``run`` returns a ``RunResult``. To train in several processes, make each worker load
      the dataset and the fold itself, as in this script. The ``if __name__ == "__main__"`` guard
      is required:

      .. snippet: skip
      .. code-block:: python

         from concurrent.futures import ProcessPoolExecutor

         import drevalpy
         from drevalpy import ModelSpec, Tuning
         from drevalpy.types import Fold


         def train(fold_path):
             dataset = drevalpy.load("toy.h5mu")
             fold = Fold.load(fold_path)
             spec = ModelSpec.from_name("ElasticNet")
             return drevalpy.run(spec, dataset, fold, tuning=Tuning(n_trials=2))


         if __name__ == "__main__":
             paths = [f"splits/fold_{i}.npz" for i in range(2)]
             with ProcessPoolExecutor(max_workers=2) as pool:
                 runs = list(pool.map(train, paths))

Train the stress tests
----------------------

A stress test repeats a run on changed data; see :doc:`/how-to/run_stress_tests`. Each stress-test
run reuses the best hyperparameters of the original run of the same model and fold, and is not
tuned, so that it differs from the original run only in the data. Pass the original run as
``--original`` (``original=`` in Python). That is the one ordering rule of the steps: **the job of
a stress-test run starts after the job of its original run has finished**, and a workflow manager
gets it by making the file of the original run an input of the stress-test job. ``run`` takes no
tuning option with ``--original``, and refuses an original run of another model or fold.

A **robustness test** repeats the fold with the order of the pairs shuffled.
``drevalpy robustness`` writes the shuffled copies of one fold file as fold files named
``fold_<i>_repeat_<j>.npz``. A **randomization test** trains the model with some of its views shuffled.
``drevalpy randomization`` and ``drevalpy.randomization`` build the randomized datasets for a model
and a mode: each holds the original data and the views to shuffle, and ``run`` trains on each,
shuffling what the featurizers of those views output. The run records the randomization and the robustness
repeat it belongs to, and the record survives ``save`` and ``load``. ``aggregate`` keeps these
runs apart from the ordinary ones, so the summary still averages only the ordinary runs.

A model without views, such as ``NaiveMeanEffectsPredictor``, has nothing to shuffle, so the
examples use ``ElasticNet``, which reads ``gene_expression``. A test that would change nothing is
skipped with a warning and gives no dataset; see :doc:`/how-to/run_stress_tests`.

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      ``robustness`` takes one fold file and the number of copies. ``randomization`` takes the
      model, the dataset (a registered name or a file) and one or more modes, and writes one file
      per randomized dataset, named ``<MODE>__<view>.h5mu``:

      .. code-block:: bash

         drevalpy robustness splits/fold_0.npz 1 --output rob
         drevalpy randomization ElasticNet toy.h5mu SVRC --output rand

      The commands write ``rob/fold_0_repeat_0.npz`` and ``rand/SVRC__gene_expression.h5mu``, and print:

      .. code-block:: text

         Wrote 1 robustness folds to rob
         Wrote 1 randomized datasets to rand

      Every other pair of fold and dataset is a stress test of the original run of fold 0. To keep
      the example short, this page runs them for fold 0 only; run them for each fold the same way:

      .. code-block:: bash

         drevalpy run ElasticNet toy.h5mu rob/fold_0_repeat_0.npz --original runs/ElasticNet_0.npz \
             --output runs/ElasticNet_0_repeat_0.npz
         drevalpy run ElasticNet rand/SVRC__gene_expression.h5mu splits/fold_0.npz \
             --original runs/ElasticNet_0.npz --output runs/ElasticNet_0_SVRC.npz
         drevalpy run ElasticNet rand/SVRC__gene_expression.h5mu rob/fold_0_repeat_0.npz \
             --original runs/ElasticNet_0.npz --output runs/ElasticNet_0_repeat_0_SVRC.npz

      The runs print the same ``Result:`` line as the original runs.

   .. tab-item:: Python
      :sync: python

      ``NaiveMeanEffectsPredictor`` reads no views, so its list is empty. ``ElasticNet`` reads
      ``gene_expression``, so ``SVRC`` gives one randomized dataset:

      .. code-block:: python

         baseline = ModelSpec.from_name("NaiveMeanEffectsPredictor")
         print(len(drevalpy.randomization(baseline, dataset, ["SVRC"])))
         randomized = drevalpy.randomization(spec, dataset, ["SVRC"])
         print(len(randomized))

      .. code-block:: text

         0
         1

      Train every fold, with its robustness copies, on the original and the randomized datasets,
      except for the original run itself:

      .. code-block:: python

         stress_runs = []
         for fold, original in zip(folds, originals):
             for copy in [fold, *drevalpy.robustness(fold, 1)]:
                 for variant in [dataset, *randomized]:
                     if copy is fold and variant is dataset:
                         continue
                     stress_runs.append(drevalpy.run(spec, variant, copy, tuning=None, original=original))
         print(len(stress_runs))
         print(stress_runs[0].identity.randomization_key)

      .. code-block:: text

         6
         ('SVRC', 'gene_expression')

Route models to GPU nodes
-------------------------

Some models use a GPU or another accelerator when one is available, and a few need one. On a
cluster, send only those jobs to GPU nodes. ``describe`` prints, for each model, whether it uses
an accelerator (``none``, ``optional`` or ``required``), and ``--output`` writes the same rows as a
tab-separated file for a workflow manager.

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      .. code-block:: bash

         drevalpy describe NaiveMeanEffectsPredictor SimpleNeuralNetwork --output models.tsv

      In this Nextflow workflow, the models that use an accelerator go to a process with the
      label ``gpu`` and the others to one with the label ``cpu``. Your ``nextflow.config`` sets
      the queue and resources of each label, for example ``withLabel: gpu { accelerator = 1 }``:

      .. code-block:: groovy

         process TRAIN_GPU {
             label 'gpu'
             input:
             tuple val(model), path(fold)
             path dataset
             output:
             path "${model}_${fold.baseName}.npz"
             script:
             "drevalpy run ${model} ${dataset} ${fold} --output ${model}_${fold.baseName}.npz"
         }

         // TRAIN_CPU is the same process with label 'cpu'.

         workflow {
             folds = Channel.fromPath('splits/fold_*.npz')
             models = Channel.fromPath('models.tsv')
                 .splitCsv(header: true, sep: '\t')
                 .branch { gpu: it.accelerator != 'none'; cpu: true }
             TRAIN_GPU(models.gpu.map { it.model }.combine(folds), file('toy.h5mu'))
             TRAIN_CPU(models.cpu.map { it.model }.combine(folds), file('toy.h5mu'))
         }

   .. tab-item:: Python
      :sync: python

      ``ModelSpec.accelerator`` holds the same value:

      .. code-block:: python

         print(ModelSpec.from_name("SimpleNeuralNetwork").accelerator.value)

      .. code-block:: text

         optional

Combine the runs
----------------

Combine the runs of all models and folds, stress tests included, into one experiment. ``aggregate``
takes every run file explicitly, because a shell glob is not expanded in every context where you run
commands. It groups the runs by model and sorts the folds, so the order of the files does not matter.
The summary averages only the ordinary runs; the stress-test runs are saved with the experiment.
``--group-by`` also prints the metrics computed within each drug (``drug``), sample (``sample``)
or study (``study``) instead of pooled over all pairs. To group by an annotation of the dataset,
such as ``tissue`` or ``ncit_class``, also pass ``--dataset`` (``-d``) with the name or ``.h5mu``
path of the dataset the runs were made on; repeat it for runs on several studies. Without
an annotation grouping, ``--dataset`` is not read.

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      .. code-block:: bash

         drevalpy aggregate runs/ElasticNet_0.npz runs/ElasticNet_1.npz \
             runs/ElasticNet_0_repeat_0.npz runs/ElasticNet_0_SVRC.npz runs/ElasticNet_0_repeat_0_SVRC.npz \
             --output agg --group-by drug

      The command writes the experiment to ``agg`` and prints its summary:

      .. code-block:: text

         Aggregated 5 runs into ExperimentResult at agg
         ExperimentResult
             Dataset: SYNTHETIC
             Split mode: LSO
             Normalized by: None
             Models: 1
                 ElasticNet (2 folds): MSE=3.0334, RMSE=1.7408, MAE=1.3638, R^2=0.7878, Pearson=0.8897, Spearman=0.8996, Kendall=0.7195
         Metrics computed within each drug, averaged over drugs and folds (number of drugs scored in brackets):
         Model       MSE        RMSE       MAE        R^2        Pearson    Spearman   Kendall
         ElasticNet  3.028 (8)  1.697 (8)  1.362 (8)  0.073 (8)  0.487 (8)  0.464 (8)  0.338 (8)

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         experiment = drevalpy.aggregate([*originals, *stress_runs])
         experiment.save("agg")
         print(experiment)

      .. code-block:: text

         ExperimentResult
             Dataset: SYNTHETIC
             Split mode: LSO
             Normalized by: None
             Models: 1
                 ElasticNet (2 folds): MSE=3.0334, RMSE=1.7408, MAE=1.3638, R^2=0.7878, Pearson=0.8897, Spearman=0.8996, Kendall=0.7195

These are the numbers that ``drevalpy experiment ElasticNet toy.h5mu LSO --n-splits 2 --tuning-trials 2
--randomization-modes SVRC --robustness-repeats 1`` prints for the same dataset and seed. Its experiment holds
the stress-test runs of every fold; here, only those of fold 0 were run. The experiment directory loads with
``ExperimentResult.load`` and feeds ``drevalpy report`` as any other; see :doc:`/how-to/make_report`.
Compare several models by passing the runs of all of them to one ``aggregate`` call.
