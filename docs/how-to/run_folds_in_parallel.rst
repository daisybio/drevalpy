Run folds in parallel and combine them
======================================

.. interface: both

``experiment`` trains every model on every fold in one process. To spread the work over several
processes, machines or cluster jobs, split the dataset once, train each model on each fold as a
separate job, and combine the finished runs into one experiment. The combined experiment gives the
same numbers as ``experiment`` with the same seed, and every later step (reports, loading, metrics)
works on it as on any other. This page shows the steps. :doc:`/how-to/run_experiment` covers the
single-process route and :doc:`/reference/results` the files the steps write.

The examples use the simulated dataset and ``NaiveMeanEffectsPredictor``, which runs offline in
seconds. For a real model, repeat the training step once per model and fold.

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
         drevalpy split toy.h5mu LPO --output splits

      The command writes ``splits/fold_0.npz`` to ``splits/fold_4.npz``. Instead of the file it
      accepts a registered dataset name, as ``run`` does.

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         import drevalpy
         from drevalpy import ModelSpec

         dataset = drevalpy.synthetic()
         folds = drevalpy.split(dataset, "LPO")
         print(len(folds))

      .. code-block:: text

         5

Train one model on one fold
---------------------------

One ``run`` call trains one model on one fold and returns one run. ``--original RUN`` makes a run a stress
test of the original run in the file ``RUN``: it reuses that run's best hyperparameters and is not tuned,
so it takes no ``--tuning`` option. Its options match the
ones of ``experiment`` that apply to a single fit: ``--tuning-trials``, ``--tuning-metric``,
``--response-transformation`` and ``--seed``; see :doc:`/how-to/tune_hyperparameters`. Keep the
default seed unless you also change it in the comparison runs, because the seed and the fold
decide the result. The normalization reference ``NaiveMeanEffectsPredictor`` always trains on
the untransformed response, in ``run`` as in ``experiment``, so pass every job the same
``--response-transformation`` as you would pass ``experiment``: the normalized metrics match.

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      The command takes the model, the dataset file and a fold file, and writes the run to ``--output``. Each of
      the five calls is independent and can run on its own machine:

      .. code-block:: bash

         drevalpy run NaiveMeanEffectsPredictor toy.h5mu splits/fold_0.npz \
             --output runs/NaiveMeanEffectsPredictor_0.npz --no-tuning
         drevalpy run NaiveMeanEffectsPredictor toy.h5mu splits/fold_1.npz \
             --output runs/NaiveMeanEffectsPredictor_1.npz --no-tuning
         drevalpy run NaiveMeanEffectsPredictor toy.h5mu splits/fold_2.npz \
             --output runs/NaiveMeanEffectsPredictor_2.npz --no-tuning
         drevalpy run NaiveMeanEffectsPredictor toy.h5mu splits/fold_3.npz \
             --output runs/NaiveMeanEffectsPredictor_3.npz --no-tuning
         drevalpy run NaiveMeanEffectsPredictor toy.h5mu splits/fold_4.npz \
             --output runs/NaiveMeanEffectsPredictor_4.npz --no-tuning

      Each call ends with the path of the run it wrote:

      .. code-block:: text

         Result: NaiveMeanEffectsPredictor on SYNTHETIC (fold 0) -> runs/NaiveMeanEffectsPredictor_0.npz

      On a machine with a shell, a loop does the same. A job scheduler runs the body of the loop
      once per task instead:

      .. snippet: skip
      .. code-block:: bash

         for i in 0 1 2 3 4; do
             drevalpy run NaiveMeanEffectsPredictor toy.h5mu splits/fold_$i.npz \
                 --output runs/NaiveMeanEffectsPredictor_$i.npz --no-tuning &
         done
         wait

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         spec = ModelSpec.from_name("NaiveMeanEffectsPredictor")
         runs = [drevalpy.run(spec, dataset, fold, tuning=None) for fold in folds]
         print(len(runs))

      .. code-block:: text

         5

      ``run`` returns a ``RunResult``. To train in several processes, make each worker load
      the dataset and the fold itself, as in this script. The ``if __name__ == "__main__"`` guard
      is required:

      .. snippet: skip
      .. code-block:: python

         from concurrent.futures import ProcessPoolExecutor

         import drevalpy
         from drevalpy import ModelSpec
         from drevalpy.types import Fold
         from drevalpy.types.results import ExperimentResult


         def train(fold_path):
             dataset = drevalpy.load("toy.h5mu")
             fold = Fold.load(fold_path)
             spec = ModelSpec.from_name("NaiveMeanEffectsPredictor")
             return drevalpy.run(spec, dataset, fold, tuning=None)


         if __name__ == "__main__":
             paths = [f"splits/fold_{i}.npz" for i in range(5)]
             with ProcessPoolExecutor(max_workers=2) as pool:
                 runs = list(pool.map(train, paths))
             ExperimentResult(runs).save("agg")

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
             "drevalpy run ${model} ${dataset} ${fold} ${model}_${fold.baseName}.npz"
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

Combine the runs of all models and folds into one experiment. ``aggregate`` takes every run file
explicitly, because a shell glob is not expanded in every context where you run commands. It
groups the runs by model and sorts the folds, so the order of the files does not matter.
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

         drevalpy aggregate runs/NaiveMeanEffectsPredictor_0.npz \
             runs/NaiveMeanEffectsPredictor_1.npz runs/NaiveMeanEffectsPredictor_2.npz \
             runs/NaiveMeanEffectsPredictor_3.npz runs/NaiveMeanEffectsPredictor_4.npz \
             --output agg --group-by drug

      The command writes the experiment to ``agg`` and prints its summary:

      .. code-block:: text

         Aggregated 5 runs into ExperimentResult at agg
         ExperimentResult
             Dataset: SYNTHETIC
             Split mode: LPO
             Normalized by: None
             Models: 1
                 NaiveMeanEffectsPredictor (5 folds): MSE=4.4532, RMSE=2.1055, MAE=1.6620, R^2=0.6851, Pearson=0.8298, Spearman=0.8409, Kendall=0.6466
         Metrics computed within each drug, averaged over drugs and folds (number of drugs scored in brackets):
         Model                      MSE        RMSE       MAE        R^2         Pearson    Spearman   Kendall
         NaiveMeanEffectsPredictor  0.852 (8)  0.895 (8)  0.731 (8)  -0.583 (8)  0.386 (8)  0.372 (8)  0.277 (8)

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         from drevalpy.types.results import ExperimentResult

         experiment = ExperimentResult(runs)
         experiment.save("agg")
         print(experiment)

      .. code-block:: text

         ExperimentResult
             Dataset: SYNTHETIC
             Split mode: LPO
             Normalized by: None
             Models: 1
                 NaiveMeanEffectsPredictor (5 folds): MSE=4.4532, RMSE=2.1055, MAE=1.6620, R^2=0.6851, Pearson=0.8298, Spearman=0.8409, Kendall=0.6466

These are the numbers that ``drevalpy experiment toy.h5mu LPO -m NaiveMeanEffectsPredictor --no-tuning``
prints for the same dataset and seed. The experiment directory loads with
``ExperimentResult.load`` and feeds ``drevalpy report`` as any other; see
:doc:`/how-to/make_report`. Compare several models by passing the runs of all of them to one
``aggregate`` call.

Run the robustness test as separate jobs
----------------------------------------

A robustness test repeats each fold with the order of the pairs shuffled; see
:doc:`/how-to/run_stress_tests`. ``drevalpy robustness`` writes the shuffled folds of one fold file as
fold files named ``fold_<i>_repeat_<j>.npz``. They go through the same ``run`` call. The runs
join the others in ``aggregate``, which saves them with the experiment, and the summary still
averages only the ordinary runs.

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      .. code-block:: bash

         drevalpy robustness splits/fold_0.npz 1 --output rob
         drevalpy run NaiveMeanEffectsPredictor toy.h5mu rob/fold_0_repeat_0.npz --output runs/rob_0.npz --no-tuning

      Shuffle and train the other folds the same way, then pass all the run files to ``aggregate``.
      The folds ``rob/fold_<i>_repeat_0.npz`` give the same runs as the first repeat of
      ``--robustness-repeats`` in ``experiment``.

   .. tab-item:: Python
      :sync: python

      The folds of a repeat come from ``drevalpy.robustness(fold, n_repeats)`` on each fold, or run
      the whole test in one process with ``drevalpy.experiment(...,
      robustness_repeats=1)``, as in :doc:`/how-to/run_stress_tests`.

Run the randomization test as separate jobs
-------------------------------------------

The randomization test trains the model on datasets whose views are shuffled, so the unit of
work is a shuffled dataset and a fold. ``drevalpy randomization`` and
``drevalpy.randomization`` build the shuffled datasets for a model and a mode, and ``run``
trains on each. The run records the randomization it belongs to, and the record survives
``save`` and ``load``. ``aggregate`` keeps these runs apart from the ordinary ones, so the
summary still averages only the ordinary runs.

A model without views, such as ``NaiveMeanEffectsPredictor``, has nothing to shuffle, so the
examples use ``Ridge``, which reads ``gene_expression``. A test that would change nothing is
skipped with a warning and gives no dataset; see :doc:`/how-to/run_stress_tests`.

.. tab-set::
   :sync-group: interface

   .. tab-item:: CLI
      :sync: cli

      ``randomization`` takes the model, the dataset (a registered name or a file) and one or more
      modes, and writes one file per shuffled dataset, named ``<MODE>__<view>.h5mu``, to ``--output``:

      .. code-block:: bash

         drevalpy randomization Ridge toy.h5mu SVRC --output rand

      The command writes ``rand/SVRC__gene_expression.h5mu`` and prints:

      .. code-block:: text

         Wrote 1 randomized datasets to rand

      Train on the shuffled file with ``run``, once per fold, next to the ordinary runs of
      the same model, then pass all the run files to ``aggregate``:

      .. code-block:: bash

         drevalpy run Ridge toy.h5mu splits/fold_0.npz --output runs/ridge_0.npz --no-tuning
         drevalpy run Ridge rand/SVRC__gene_expression.h5mu splits/fold_0.npz \
             --output runs/ridge_rand_0.npz --no-tuning
         drevalpy aggregate runs/ridge_0.npz runs/ridge_rand_0.npz --output agg_rand

      Train the other folds the same way. The experiment directory ``agg_rand`` holds both
      runs, and each run keeps its randomization.

   .. tab-item:: Python
      :sync: python

      ``NaiveMeanEffectsPredictor`` reads no views, so the list is empty. ``Ridge`` reads
      ``gene_expression``, so ``SVRC`` gives one shuffled dataset:

      .. code-block:: python

         print(len(drevalpy.randomization(spec, dataset, ["SVRC"])))
         ridge = ModelSpec.from_name("Ridge")
         shuffled = drevalpy.randomization(ridge, dataset, ["SVRC"])
         print(len(shuffled))
         stress_run = drevalpy.run(ridge, shuffled[0], folds[0], tuning=None)
         print(stress_run.randomization)

      .. code-block:: text

         0
         1
         ('SVRC', 'gene_expression')

      Add the shuffled run to the list of runs before ``ExperimentResult(runs)``, and train it
      for every fold. A saved experiment keeps the randomization of each run.
