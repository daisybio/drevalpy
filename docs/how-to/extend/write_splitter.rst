Write a splitter
================

.. interface: python

A splitter turns a dataset into cross-validation folds. It is a plain function, registered under
a mode name. Once registered, the mode works anywhere a split mode is accepted: in
``drevalpy.split``, in the experiment runner, and on the command line.

Register a splitter function
----------------------------

Decorate a function with ``register_splitter(mode, *, description, validation, replace=False)``.
The registry calls it as
``fn(dataset, n_splits, validation_ratio, random_state, quality=quality)`` and expects a list
of ``Fold``, one per fold. The registry records the ``random_state`` it called the function with on
each fold, the seed a model with early stopping draws its holdout from, so leave ``random_state`` unset
on the folds you build. To record more about a fold, such as its position in a grid of training-set
sizes, pass ``labels``, a mapping from names to strings, integers, floats or booleans: drevalpy keeps
them through ``drevalpy.split``, robustness variants and ``Fold.save``/``Fold.load`` and reads none of
them. Record only what the masks do not already give, so leave out counts such as the number of
training pairs. The ``quality`` keyword is required: registering a function
without a ``quality`` parameter raises ``InvalidInputError`` (a ``ValueError``). Each ``Fold`` holds ``train``, ``test`` and ``val`` masks shaped like the
response matrix.

The dataset argument is a ``Dataset`` from ``drevalpy.plugin``. A splitter reads its ``sample_ids``,
``drug_ids`` and ``response_matrix`` properties and calls ``sample_column(column, ids)``,
``response_layer_names()`` and ``get_response_layer(name)``. A test double needs those six.
``sample_column`` returns one per-sample metadata column, such as ``tissue`` or ``study``, and raises
``KeyError`` for a column the dataset does not have.

``drevalpy.split`` and ``drevalpy.experiment`` hand your function the unfiltered dataset and the
curve-quality rule as ``quality``, a ``CurveQuality`` from ``drevalpy.plugin``. Call
``observed_mask(dataset, quality)`` to get the pairs you may use. See `Filter on curve quality`_.

.. literalinclude:: /examples/toy_splitter.py
   :language: python
   :caption: docs/examples/toy_splitter.py

Declare the leakage constraint
------------------------------

``validation`` names the constraint the registry enforces after every split. Pick one of:

- ``"LSO"``: no sample appears in both train and test.
- ``"LDO"``: no drug appears in both.
- ``"LPO"``: no sample-drug pair appears in both.
- ``"LTO"``: no tissue appears in both.
- ``"LStO"``: no study appears in both train and test (the ``study`` sample column).

The registry wraps your function, so the check also runs when someone calls the registered
splitter directly. A violation raises ``SplitValidationError``. ``validation`` takes a
``Validation`` member or its value, which are the names above.

Avoid name clashes
------------------

Registering a mode that already exists raises ``ValueError``. Pass ``replace=True`` when you
mean to replace it, so one package cannot quietly change another package's split semantics.

Try it
------

This compact splitter holds out the even-numbered samples.

.. code-block:: python

   import numpy as np

   import drevalpy
   from drevalpy.plugin import SelectionMask, Fold, observed_mask, register_splitter


   @register_splitter(
       "EVEN_ODD_LSO",
       description="Leave-Sample-Out: even-numbered samples are the test set",
       validation="LSO",
   )
   def even_odd(dataset, n_splits=5, validation_ratio=0.1, random_state=42, *, quality):
       observed = observed_mask(dataset, quality)
       rows = np.arange(observed.shape[0])
       test_rows, train_rows = rows[rows % 2 == 0], rows[rows % 2 == 1]

       def keep(selected):
           mask = np.zeros_like(observed)
           mask[selected, :] = observed[selected, :]
           return mask

       return [
           Fold(
               train=SelectionMask(keep(train_rows[1:])),
               test=SelectionMask(keep(test_rows)),
               val=SelectionMask(keep(train_rows[:1])),
           )
       ]


   dataset = drevalpy.synthetic()
   folds = drevalpy.split(dataset, mode="EVEN_ODD_LSO", n_splits=1)
   assert folds[0].split_mode == "EVEN_ODD_LSO"

For the command line, put the function in a ``.py`` file in an extension directory and pass it
with ``-e``; :doc:`load_extensions` shows how. The mode then works as the split mode of ``drevalpy experiment`` and
``drevalpy split``.

Filter on curve quality
-----------------------

The datasets ship every fitted concentration-response curve, including the meaningless ones, so treating
"has a response" as "usable" would train on junk. ``drevalpy.split`` and ``drevalpy.experiment`` therefore
pass the user's ``CurveQuality`` rule to your splitter as ``quality`` (see :doc:`/reference/datasets`),
together with the unfiltered dataset. ``observed_mask(dataset, quality)`` returns the boolean
sample-by-drug matrix of pairs that have a finite response *and* pass the rule. The user's choice
(``quality=`` in Python, ``--no-quality-filter`` on the command line) reaches your splitter without
further code. With ``CurveQuality.off()`` the mask is plain finiteness and no quality layer is read.
A rule that needs a layer the dataset lacks raises ``UnknownNameError``, a ``KeyError``.

The rule is yours to interpret. ``split`` records the rule the user asked for in each fold's
``quality`` whatever the splitter does with it, so a splitter that deliberately ignores
it, for instance to compare filtered and unfiltered pairs, should say so in its description.
To tighten the rule, change it before the call:

.. code-block:: python

   from dataclasses import replace

   from drevalpy import synthetic
   from drevalpy.plugin import CurveQuality, observed_mask

   dataset = synthetic()
   strict = observed_mask(dataset, replace(CurveQuality(), min_r2=0.8))
   everything = observed_mask(dataset, CurveQuality.off())
   assert strict.sum() <= everything.sum()

``CurveQuality(...).mask(dataset)`` computes the same mask from keyword options when you want a
rule of your own instead of the user's. Called bare, ``CurveQuality()`` applies the default rule,
``relevance_score >= -log10(0.05)`` and ``abs(fold_change) >= 0.45``, plus the range checks on the
measure. Every other quality metric is a ``CurveQuality`` field, and its default ``None`` means "not checked":

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Option
     - Effect
   * - ``min_relevance_score``, ``min_abs_fold_change``
     - The significance half of the default rule. Pass ``None`` to switch off a threshold.
   * - ``max_ic50_range_factor``, ``max_ec50_range_factor``
     - The range half of the default rule (10 and 1): how far outside the tested range an IC50 or an
       EC50 may lie. Each applies only while the dataset's measure is that concentration.
   * - ``max_p_value``, ``min_log_p_value``
     - Raw, uncorrected significance. ``min_relevance_score`` is the corrected equivalent, which is
       why these are off by default.
   * - ``min_f_value``, ``min_f_value_sam``
     - F statistic, raw and s0-corrected.
   * - ``min_r2``, ``max_rmse``, ``min_signal_quality``
     - Goodness of fit.
   * - ``min_abs_slope``, ``max_abs_slope``
     - Hill slope bounds. The upper bound excludes step-like fits.
   * - ``min_front``, ``max_back``
     - Plateau bounds of a well-formed descending curve.
   * - ``min_pec50``, ``max_pec50``
     - Inflection point range, read from the response matrix.
   * - ``regulation``
     - Keep only CurveCurator's own labels. Pass a collection from ``"up"``, ``"down"`` and
       ``"not"``, for example ``("down",)``.

A metric that is NaN always fails, because a curve CurveCurator could not score is not worth
training on. Requesting a metric whose layer is absent from the dataset raises ``KeyError``
rather than being skipped silently. That includes the default rule: a splitter that calls
``CurveQuality(...).mask(dataset)`` reads the layers even when the run used ``CurveQuality.off()``,
so it fails on a dataset that has none. Prefer ``observed_mask(dataset, quality)`` unless you need
a rule that ignores the user's.

.. code-block:: python

   from drevalpy.plugin import CurveQuality

   strict = CurveQuality(min_r2=0.8, regulation=("down",)).mask(dataset)
   assert strict.shape == dataset.response_matrix.shape

Test the splitter
-----------------

Resolve your mode through the registry rather than calling the function directly, so the
leakage check runs, and pass ``quality=CurveQuality()`` (or ``CurveQuality.off()``). :doc:`test_components` shows how to use ``drevalpy.testing`` for this.
