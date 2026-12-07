Environment variables
=====================

DrEvalPy reads nine environment variables. All are optional. An empty variable counts as unset.
A value that does not parse, such as ``DREVALPY_FORCE_CPU=maybe``, raises an error that names the
variable.

.. list-table::
   :header-rows: 1
   :widths: 32 30 38

   * - Variable
     - Default
     - Effect
   * - ``DREVALPY_ARTIFACTS_URI``
     - ``s3://orakl-open-source-data/drevalpy/artifacts/``
     - Location of downloadable model artifacts
   * - ``DREVALPY_ARTIFACTS_STORAGE_OPTIONS``
     - ``{}``
     - fsspec options for the artifact location
   * - ``DREVALPY_CACHE_DIR``
     - ``platformdirs.user_cache_dir("drevalpy")``
     - Where downloaded datasets and artifacts are cached
   * - ``DREVALPY_CONFIG_DIR``
     - ``platformdirs.user_config_dir("drevalpy")``
     - Where user-registered datasets are stored
   * - ``DREVALPY_EXTENSIONS_DIR``
     - unset
     - Extension directories loaded without ``-e``
   * - ``DREVALPY_FORCE_CPU``
     - unset
     - Keep the built-in torch components on the CPU
   * - ``DREVALPY_GPU_LOG_INTERVAL``
     - ``60``
     - Seconds between GPU utilization log lines; ``0`` turns them off
   * - ``DREVALPY_MAX_NAN_PREDICTION_SHARE``
     - ``0.2``
     - Largest share of NaN or infinite test predictions a run may have and still be scored
   * - ``DREVALPY_STRICT_PLUGINS``
     - unset
     - Make a failing plugin an error

``DREVALPY_ARTIFACTS_URI``
--------------------------

The base URI that DrEvalPy downloads external model artifacts from, such as embeddings and
checkpoints. It can point at a mirror, a local directory or any other fsspec protocol. The
artifact ``<name>`` is cached at ``<cache dir>/artifacts/<name>``. An empty or whitespace-only
value falls back to the default.

``DREVALPY_ARTIFACTS_STORAGE_OPTIONS``
--------------------------------------

A JSON object passed to fsspec when DrEvalPy opens ``DREVALPY_ARTIFACTS_URI``, for example:

.. code-block:: bash

   export DREVALPY_ARTIFACTS_STORAGE_OPTIONS='{"anon": true}'

A value that is not valid JSON, or that is JSON but not an object, raises an error.

``DREVALPY_CACHE_DIR``
----------------------

The cache directory. It holds one ``<name>.h5mu`` file per downloaded dataset, the
``artifacts/<name>`` entries and ``msigdb/c2.cp.v6.1.symbols.gmt``, the MSigDB gene sets that
Precily downloads on first use when a dataset has no ``uns["pathways_gmt"]``. :doc:`datasets`
describes how ``load`` uses it, including how a cached dataset whose registry entry has a
``sha256`` is replaced when its hash differs. The gene-set file is checked against a pinned
SHA-256 in the same way.

``DREVALPY_CONFIG_DIR``
-----------------------

The configuration directory. It holds ``datasets.json``, the file that stores sources and
datasets registered by ``dataset_registry.register_source`` and ``dataset_registry.register``, and a ``.lock`` file
used while that file is written. See :doc:`extension_files` for the registration forms.

``DREVALPY_EXTENSIONS_DIR``
---------------------------

One extension directory, or several joined with ``os.pathsep`` (``:`` on POSIX, ``;`` on
Windows). Empty entries are dropped.

- ``drevalpy.registry.load_extensions()`` reads the variable when ``directories`` is
  ``None``. Any explicit list, including ``[]``, leaves it unread.
- The ``drevalpy`` command loads the variable's directories first, then the directories given
  with ``--extensions-dir`` / ``-e``.

See :doc:`extension_files` for what a directory may contain.

``DREVALPY_FORCE_CPU``
----------------------

Set to ``1``, ``true``, ``yes`` or ``on`` (case-insensitive) to run the built-in torch
components on the CPU even when torch finds an accelerator such as a CUDA GPU or Apple MPS.
Without the variable, a component whose ``accelerator`` is ``optional`` uses the
accelerator. A model whose component requires an accelerator then fails in ``DRPModel.train``
and ``predict`` with a ``DrEvalError``. See :ref:`how-to/install:Use a GPU or another
accelerator`.

``DREVALPY_GPU_LOG_INTERVAL``
-----------------------------

While ``drevalpy run``, ``drevalpy final-model`` and ``drevalpy experiment`` run, DrEvalPy logs the
utilization and memory of each visible accelerator every ``DREVALPY_GPU_LOG_INTERVAL`` seconds
(default 60), and a summary line per device at the end: the mean and peak utilization, the share of
samples in which the device was idle, and the peak memory. Set the variable to ``0`` to turn the log
off. Nothing is logged with ``DREVALPY_FORCE_CPU`` set, or on a machine where torch finds no accelerator.

The log is not tied to one vendor; it reads the counters through torch:

- **Memory** is ``torch.accelerator.get_memory_info``, available on every backend with an
  accelerator API (CUDA, ROCm, XPU, MPS). It is device-wide, so it counts the command's worker
  processes and any other process on the device. The first reading may create a context on the
  device in the command's own process.
- **Utilization** is the backend's own ``torch.<backend>.utilization``, which needs the vendor's
  library, not DrEvalPy: ``nvidia-ml-py`` for NVIDIA (the ``cu126`` and ``cu132`` extras install
  it), ``amdsmi`` for AMD (ROCm builds of torch) and ``pyzes`` for Intel (XPU; the sampling also
  needs the privilege Level Zero asks for). Torch has no such function for MPS. Where it is missing,
  only the memory is logged, and one log line says why.

The devices are numbered as torch numbers them, so ``CUDA_VISIBLE_DEVICES`` and its siblings apply as
they do to the command itself.

``DREVALPY_MAX_NAN_PREDICTION_SHARE``
-------------------------------------

A run that predicts NaN or infinity for more than this share of its test pairs (counting the pairs
with a finite response) raises ``NaNPredictionError`` instead of being scored on the rest; see
:doc:`metrics`. The default is ``0.2``. The value is a number from ``0`` to ``1``: ``0`` refuses any
such prediction, and ``1`` scores every run on the pairs it predicted. A run logs the share when it
is not the default, and keeps the share that applied in its ``execution`` record
(``execution["max_nan_prediction_share"]``).

Raise it for a model that cannot predict some pairs by design, for example one that needs a view
that part of the test samples lack, and then compare models on the pairs they all predicted.

``DREVALPY_STRICT_PLUGINS``
---------------------------

Set to ``1``, ``true``, ``yes`` or ``on`` (case-insensitive) to re-raise the error of a
plugin that fails to import. Importing ``drevalpy.registry`` then raises the plugin's
exception. Without the variable, the failure is logged as a warning and recorded in
``drevalpy.registry.get_failed_plugins()``.

With the variable set, ``drevalpy list plugins`` prints the traceback of the failed import and
exits with status 1. Without it, the ``--strict`` flag of that command exits with status 1
when any plugin failed to load.
