Command-line reference
======================

The ``drevalpy`` command has the subcommands listed below. The section is generated from the
command definitions.

- Each task has one name, the same in Python and on the command line: ``drevalpy <name>`` is
  ``drevalpy.<name>``, with ``-`` for ``_``. A command group is a Python subpackage: ``drevalpy curation plan``
  is ``drevalpy.curation.plan``. ``drevalpy list`` is the command-line view of ``drevalpy.registry``.
- A command reads its file arguments, calls the function with the same parameters and writes what it
  returns to ``--output`` (``-o``). The positional arguments are the required positional parameters of the
  function, in order, and every other parameter is an option of the same name, such as ``--seed``.
  A list parameter is a variadic argument when it is the last positional parameter and a repeatable option
  otherwise: ``drevalpy experiment DATASET SPLIT_MODE --model A --model B``.
- ``--tuning/--no-tuning``, ``--tuning-metric``, ``--tuning-trials`` and ``--tuning-seed`` are the fields
  of ``Tuning``.
- Extensions are loaded before a subcommand runs, from ``DREVALPY_EXTENSIONS_DIR`` and then
  from each ``--extensions-dir`` / ``-e``; see :doc:`environment` and :doc:`extension_files`.
- ``drevalpy experiment``, ``drevalpy run`` and ``drevalpy final-model`` accept zoo names and recipes; see :doc:`model_zoo` and
  :doc:`recipes`. ``drevalpy experiment`` also builds a grid from ``-S``, ``-D`` and ``-P``.
- ``drevalpy run --original RUN`` reuses the best hyperparameters of an original run and is not tuned, so it
  refuses ``--tuning`` and the ``--tuning-*`` options.
- The files the commands write are described in :doc:`results`.

.. include:: _generated_cli.rst
