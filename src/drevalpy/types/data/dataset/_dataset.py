"""MuData-backed dataset class for drevalpy.

``Dataset`` wraps a MuData object and provides typed access to response data,
sample and drug features, metadata, and auxiliary model data backed by an
.h5mu file. Its name and randomization live in ``mdata.uns`` only, so they
survive ``save`` and ``load`` without a second copy.

``mudata`` and ``pandas`` are imported inside the functions that use them: this module is on the
``import drevalpy`` path, and ``mudata`` alone costs about 0.3 s. See ``tests/test_import_cost_policy.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from upath import UPath as Path

from drevalpy.errors import InvalidInputError, UnknownNameError
from drevalpy.types.data.views import X_MEASURE_KEY
from drevalpy.types.randomization import Randomization

from ._anndata import layer_names, to_dense
from ._mudata import no_pull_on_update

if TYPE_CHECKING:
    from collections.abc import Callable

    import mudata as md
    import pandas as pd

#: The measure models train on unless the caller picks one, as in drevalpy 1.x. A dataset without
#: it trains on the measure ``X`` holds.
DEFAULT_MEASURE = "LN_IC50"


class Dataset:
    """Single entry point for all dataset access in drevalpy.

    Wraps a MuData object with a ``response`` modality (sample x drug, the measure that
    ``response.uns["x_column"]`` names as ``X``, every other curve metric such as ``LN_IC50`` or ``AUC``
    a named layer; see :func:`drevalpy.curation.curate`)
    and any number of sample views. Drug features are ``response.varm`` entries, drug graphs
    ``mdata.uns["drug_graphs"]`` and other model data further ``mdata.uns`` keys; featurizers read
    them through a :class:`~drevalpy.types.data.feature_source.FeatureSource`.

    :attr:`measure` names the response models train and are scored on, and :attr:`response_matrix`
    returns it: :data:`DEFAULT_MEASURE` by default, the measure of ``X`` when the dataset lacks that
    layer, and any layer after :meth:`with_measure`.
    """

    def __init__(
        self,
        mdata: md.MuData,
        *,
        name: str,
        measure: str | None = None,
    ) -> None:
        """Wrap an existing MuData object.

        :param mdata: A MuData object with at least a "response" modality.
        :param name: Human-readable dataset name.
        :param measure: The response measure to train on, see :meth:`with_measure`; ``None``
            means :data:`DEFAULT_MEASURE` if the dataset has it, else the measure ``X`` holds.
        :raises KeyError: If the "response" modality is missing.
        :raises InvalidInputError: If ``response.uns`` does not name the measure ``X`` holds.
        :raises UnknownNameError: If *measure* is neither the measure ``X`` holds nor a response layer.
        """
        if "response" not in mdata.mod:
            raise KeyError("MuData must contain a 'response' modality.")
        if X_MEASURE_KEY not in mdata.mod["response"].uns:
            msg = f"The response modality must name the measure its X holds in uns[{X_MEASURE_KEY!r}], such as pEC50."
            raise InvalidInputError(msg)
        self._mdata = mdata
        mdata.uns["dataset_name"] = name
        if measure is not None and measure not in self.measures():
            msg = f"Dataset {self.name!r} has no response measure {measure!r}. Available: {self.measures()}"
            raise UnknownNameError(msg)
        self._measure = measure

    @classmethod
    def load(cls, path: str | Path) -> Dataset:
        """Read a Dataset from an .h5mu file on disk.

        :param path: Path to the .h5mu file.
        :returns: A Dataset wrapping the loaded MuData.
        """
        import mudata as md

        resolved = Path(path)
        with no_pull_on_update():
            mdata = md.read_h5mu(resolved)

        stored_name = mdata.uns.get("dataset_name")
        name = stored_name if isinstance(stored_name, str) else resolved.stem

        return cls(mdata, name=name)

    def save(self, path: str | Path) -> None:
        """Write this Dataset to an .h5mu file.

        :param path: Output file path.
        """
        resolved = Path(path)
        resolved.parent.mkdir(parents=True, exist_ok=True)

        with no_pull_on_update():
            self._mdata.write(str(resolved))

    @property
    def name(self) -> str:
        """Human-readable dataset name."""
        return str(self._mdata.uns["dataset_name"])

    @property
    def randomization(self) -> Randomization | None:
        """The randomization test that made this dataset, or ``None`` for a dataset that is not randomized."""
        stored = self._mdata.uns.get("randomization")
        return None if stored is None else Randomization.model_validate_json(str(stored))

    @property
    def mdata(self) -> md.MuData:
        """Return the underlying MuData object."""
        return self._mdata

    # ------------------------------------------------------------------
    # Response access
    # ------------------------------------------------------------------

    @property
    def response(self) -> md.AnnData:
        """Return the response AnnData (samples x drugs)."""
        return self._mdata.mod["response"]

    @property
    def x_measure(self) -> str:
        """The measure ``X`` holds, as ``response.uns["x_column"]`` names it."""
        return str(self.response.uns[X_MEASURE_KEY])

    @property
    def measure(self) -> str:
        """The response measure models are trained on, such as ``LN_IC50`` or ``pEC50``."""
        return self._measure or self.default_measure

    @property
    def default_measure(self) -> str:
        """The measure :attr:`measure` is unless one was chosen: :data:`DEFAULT_MEASURE`, else the one ``X`` holds."""
        return DEFAULT_MEASURE if DEFAULT_MEASURE in self.measures() else self.x_measure

    def measures(self) -> list[str]:
        """Return the measures :meth:`with_measure` accepts: the one ``X`` holds, then every layer.

        :returns: Measure names, ``X``'s first.
        """
        return [self.x_measure, *(name for name in self.response_layer_names() if name != self.x_measure)]

    def with_measure(self, measure: str) -> Dataset:
        """Return this dataset with *measure* as the response models are trained on.

        The result shares the MuData with this dataset; only :attr:`response_matrix` changes. The
        curve-quality rule keeps reading its own layers, except that its range checks follow the measure
        (see :mod:`drevalpy.data.quality`). A name the
        dataset does not have raises ``UnknownNameError`` listing :meth:`measures`.

        :param measure: The measure ``X`` holds or the name of any response layer, such as ``LN_IC50`` or ``AUC``.
        :returns: A dataset whose :attr:`response_matrix` is *measure*; this one if it already is.
        """
        if measure == self.measure:
            return self
        return Dataset(self._mdata, name=self.name, measure=measure)

    @property
    def response_matrix(self) -> np.ndarray:
        """The :attr:`measure` of every pair (n_samples x n_drugs), ``NaN`` where it is missing.

        :returns: Dense float32 array of shape (n_samples, n_drugs).
        """
        return self.get_response_layer(self.measure)

    @property
    def sample_ids(self) -> np.ndarray:
        """Sample identifiers (obs_names of the response modality).

        :returns: 1-D string array of sample IDs.
        """
        return np.asarray(self.response.obs_names)

    @property
    def drug_ids(self) -> np.ndarray:
        """Drug identifiers (var_names of the response modality).

        :returns: 1-D string array of PubChem IDs.
        """
        return np.asarray(self.response.var_names)

    def get_response_layer(self, name: str) -> np.ndarray:
        """Retrieve a named response layer (e.g. "AUC"), whatever :attr:`measure` is.

        The measure ``X`` holds (:attr:`x_measure`, usually ``pEC50``) is read from ``X``.

        :param name: Layer name within the response AnnData, or :attr:`x_measure`.
        :returns: Dense float32 array of shape (n_samples, n_drugs).
        :raises KeyError: If the layer does not exist.
        """
        if name == self.x_measure:
            return np.asarray(to_dense(self.response.X), dtype=np.float32)
        if name not in self.response.layers:
            raise KeyError(f"Response layer '{name}' not found. Available: {self.response_layer_names()}")
        return np.asarray(to_dense(self.response.layers[name]), dtype=np.float32)

    def response_layer_names(self) -> list[str]:
        """Names of the available response layers.

        :returns: Layer names of the response modality, in insertion order.
        """
        return layer_names(self.response)

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    @property
    def sample_meta(self) -> pd.DataFrame:
        """Global sample metadata (tissue, plus optional cellosaurus_id/cell_line_name for cell-line datasets).

        :returns: DataFrame from mdata.obs, indexed by sample ID.
        """
        return self._mdata.obs

    def sample_column(self, column: str, ids: np.ndarray) -> np.ndarray:
        """Return one ``obs`` column for the given sample IDs.

        :param column: Name of a column of the sample metadata (``obs``), such as
            ``"tissue"`` or ``"study"``.
        :param ids: 1-D array of sample IDs.
        :returns: 1-D array with one value per requested ID, in the order of *ids*.
            IDs that are not samples of this dataset give NaN.
        :raises KeyError: If *column* is not in ``obs``; the message lists the available columns.
        """
        obs = self._mdata.obs
        if column not in obs.columns:
            raise KeyError(f"Sample column '{column}' not found. Available: {list(obs.columns)}")
        return obs[column].reindex(np.asarray(ids, dtype=str)).to_numpy()

    # ------------------------------------------------------------------
    # Randomization
    # ------------------------------------------------------------------

    def with_randomization(self, randomization: Randomization) -> Dataset:
        """Return a copy of this Dataset made for a randomization test, which it records as its :attr:`randomization`.

        The data are not changed, and the copy shares the modalities of this dataset. A model trained on
        the copy randomizes the output of each featurizer that reads one of the test's views; see
        :doc:`/reference/split_modes`.

        :param randomization: The test, with the views, type and seed the model randomizes by.
        :returns: The copy.
        """
        uns = {**self._mdata.uns, "randomization": randomization.model_dump_json()}
        return _assemble(dict(self._mdata.mod), self._mdata.obs.copy(), uns, self.name, self._measure)

    def __reduce__(self) -> tuple[Callable[..., Dataset], tuple[Any, ...]]:
        """Pickle the dataset through its modalities, ``obs`` and ``uns``, as a worker process receives it.

        Neither a MuData nor a modality that one holds survives pickling. mudata 0.4 builds the
        backing-file manager of a MuData around a temporary ``AnnData`` that is gone at once, and the file
        manager of each modality, which a MuData read from an .h5mu file sets, points to it, so unpickling
        fails with ``cannot create weak reference to 'NoneType' object``. A copy of a modality has a file
        manager of its own, which pickles.

        :returns: The function that rebuilds the dataset, and its arguments.
        """
        mdata = self._mdata
        modalities = {name: modality.copy() for name, modality in mdata.mod.items()}
        return _assemble, (modalities, mdata.obs, dict(mdata.uns), self.name, self._measure)

    # ------------------------------------------------------------------
    # Dunder methods
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        """Return a formatted summary."""
        n_cl = len(self.sample_ids)
        n_dr = len(self.drug_ids)
        response = self.response_matrix
        n_measured = int(np.sum(~np.isnan(response)))
        mods = [m for m in self._mdata.mod.keys() if m != "response"]

        lines = [
            "Dataset",
            f"    Name: {self.name}",
            f"    Samples: {n_cl}",
            f"    Drugs: {n_dr}",
            f"    Measure: {self.measure}",
            f"    Measured pairs: {n_measured}",
            f"    Randomization: {randomization.label if (randomization := self.randomization) else None}",
            "    Modalities:",
        ]
        for mod in mods:
            shape = self._mdata.mod[mod].X.shape
            lines.append(f"        {mod}: {shape[0]} × {shape[1]}")

        return "\n".join(lines)


def _assemble(
    modalities: dict[str, Any], obs: pd.DataFrame, uns: dict[str, Any], name: str, measure: str | None
) -> Dataset:
    """Build a dataset on a new MuData that shares *modalities*.

    :param modalities: The AnnData of every modality, by name.
    :param obs: The MuData's ``obs``.
    :param uns: The MuData's ``uns``.
    :param name: Dataset name.
    :param measure: The response measure to train on, as for :class:`Dataset`.
    :returns: The dataset.
    """
    import mudata as md

    with no_pull_on_update():
        mdata = md.MuData(modalities)
    mdata.obs = obs
    mdata.uns.update(uns)
    return Dataset(mdata, name=name, measure=measure)
