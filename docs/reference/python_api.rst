Python API reference
====================

This page lists every public symbol with its signature and docstring. The pages are generated
from the source.

Top-level package
-----------------

``import drevalpy`` exposes the functions and classes below, plus ``__version__``. Everything
else is imported from the subpackages in the next section.

.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   drevalpy.experiment
   drevalpy.final_model
   drevalpy.predict
   drevalpy.run
   drevalpy.aggregate
   drevalpy.report
   drevalpy.describe
   drevalpy.load
   drevalpy.synthetic
   drevalpy.concat
   drevalpy.split
   drevalpy.randomization
   drevalpy.robustness

The root package also re-exports ``ModelSpec`` and ``DRPModel``, documented under
``drevalpy.models``, and the ``drevalpy.registry`` subpackage.

Subpackages
-----------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Package
     - Contents
   * - ``drevalpy.data``
     - Dataset loading, ``concat``, splitting, synthetic datasets and the ``CurveQuality`` rule
   * - ``drevalpy.types``
     - ``Dataset``, ``Fold`` and ``SelectionMask``, and results; enums and other value types live in their defining modules
   * - ``drevalpy.execution``
     - The ``randomization`` and ``robustness`` stress tests
   * - ``drevalpy.evaluation``
     - ``Metric``, ``evaluate`` and ``evaluate_per_group``
   * - ``drevalpy.models``
     - ``ModelSpec``, ``combinations``, ``DRPModel``, model configuration, response transformations, the zoo and tuning
   * - ``drevalpy.components``
     - Featurizers, predictors and their feature formats
   * - ``drevalpy.testing``
     - Synthetic fixtures and conformance checks for plugin test suites
   * - ``drevalpy.visualization``
     - Plots, ``save_png`` and ``save_all_png``; the report is ``drevalpy.report``
   * - ``drevalpy.plugin``
     - The import surface for third-party plugins

Submodules, classes and functions are generated recursively from the package tree.

.. autosummary::
   :toctree: _autosummary
   :recursive:

   drevalpy.data
   drevalpy.types
   drevalpy.execution
   drevalpy.evaluation
   drevalpy.models
   drevalpy.components
   drevalpy.testing
   drevalpy.visualization

Registries and extension loading
--------------------------------

``drevalpy.registry`` holds the registries for featurizers, predictors, splitters,
visualizations and datasets, the plugin discovery state and the
extension loaders. Importing it discovers the installed ``drevalpy.plugins`` entry points.

.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   drevalpy.registry.load_extensions
   drevalpy.registry.load_extension_dir
   drevalpy.registry.load_extension_file
   drevalpy.registry.load_extension_module
   drevalpy.registry.discover_plugins
   drevalpy.registry.get_loaded_plugins
   drevalpy.registry.get_failed_plugins
   drevalpy.registry.get_skipped_builtin_modules
   drevalpy.registry.register_builtins

The registries are the submodules ``drevalpy.registry.featurizer``,
``drevalpy.registry.predictor``, ``drevalpy.registry.splitter``,
``drevalpy.registry.visualization`` and ``drevalpy.registry.dataset``. One featurizer registry
serves both sides; each featurizer declares the sides it supports.

.. autosummary::
   :toctree: _autosummary

   drevalpy.registry.featurizer
   drevalpy.registry.predictor
   drevalpy.registry.splitter
   drevalpy.registry.visualization
   drevalpy.registry.dataset

Model zoo
---------

``drevalpy.models.zoo`` looks up zoo presets and registers external ones:
``list_zoo_names``, ``get_zoo_config``, ``load_external_zoo_file``,
``register_external_zoo_entry`` and ``clear_external_zoo``. It is generated with
``drevalpy.models``.

Plugin facade
-------------

``drevalpy.plugin`` defines nothing of its own. Every name on it is an alias for a symbol
documented elsewhere on this page, except a few whose defining module is private; those are
documented on the facade page itself. The page is generated without index entries, so a
cross-reference to ``Dataset`` resolves to the class and not to one of its two spellings.

.. autosummary::
   :toctree: _autosummary
   :recursive:
   :template: facade.rst

   drevalpy.plugin
