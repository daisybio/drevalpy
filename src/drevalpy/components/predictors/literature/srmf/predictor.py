"""SRMF block predictor – Similarity Regularization Matrix Factorization.

Original publication: Wang, L., Li, X., Zhang, L. et al. Improved anticancer drug response prediction in cell lines
using matrix factorization with similarity regularization. BMC Cancer 17, 513 (2017).
https://doi.org/10.1186/s12885-017-3500-5.
Matlab code adapted from https://github.com/linwang1982/SRMF.

SRMF is transductive, as in DrEvalPy 1.7.0, and registered with ``transductive=True``: the similarity
matrices and the latent factors cover every entity whose features the model has seen, not only the
entities with a training response. The fit factorizes every entity of its entity tables: the training
entities and, in a transductive fit, the unlabelled entities the model will predict
(``data.unlabelled``), whose rows have no response. A new entity gets its factors from the similarity
term; the responses are always those of the training pairs, never those of the pairs to predict. A
prediction that asks for a sample or a drug outside the fitted ones, which only a predictor used
outside a model can, factorizes again over the fitted entities and the new ones of that call, so its
prediction depends on which other new entities are predicted in the same call; the predictor therefore
keeps the fitted features and the training response matrix.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from drevalpy.components.predictors._pair_loader import require_drug_pair_idx
from drevalpy.components.predictors.abstract.base import Predictor
from drevalpy.components.predictors.inputs import Inputs
from drevalpy.registry._component import LiteratureReference
from drevalpy.registry.predictor import register
from drevalpy.types.data.predictor_input import PredictorInput

if TYPE_CHECKING:
    import pandas as pd

_REFERENCE = LiteratureReference(
    repo_url="https://github.com/linwang1982/SRMF",
    citation_doi="10.1186/s12885-017-3500-5",
    citation_text="Similarity-regularized matrix factorization for drug response prediction.",
    deviations=(
        "The three regularisation weights are tuned over the published grids, with the demonstration's "
        "0.25 / 0 / 0.25 and K = 45 as defaults; as in the MATLAB reference the training responses are divided by "
        "their largest absolute value before factorization and the predictions multiplied back, so the published "
        "values apply. "
        "Alternating updates and best-objective factor selection match the MATLAB reference with shared "
        "initial factors. Use the configured feature similarities instead of the MATLAB demonstration's "
        "fixed matrices. "
        "NumPy/MATLAB RNG streams differ. A sample or drug without training response is factorized "
        "transductively, from the similarities to the training entities, when the model is fitted."
    ),
)


@dataclass(frozen=True)
class _Entities:
    """Samples and drugs of one factorization: their ids, features and the sample x drug response matrix."""

    sample_ids: np.ndarray
    sample_features: np.ndarray
    drug_ids: np.ndarray
    drug_features: np.ndarray
    #: Mean response per sample (rows) and drug (columns); ``NaN`` where no training pair was measured.
    response: np.ndarray

    def extend(
        self, sample_ids: np.ndarray, sample_features: np.ndarray, drug_ids: np.ndarray, drug_features: np.ndarray
    ) -> _Entities:
        """Add samples and drugs without a response.

        :param sample_ids: Ids of the samples to add.
        :param sample_features: Their features, one row per sample.
        :param drug_ids: Ids of the drugs to add.
        :param drug_features: Their features, one row per drug.
        :returns: The entities of both, with ``NaN`` responses for every pair of an added entity.
        """
        response = np.full((len(self.sample_ids) + len(sample_ids), len(self.drug_ids) + len(drug_ids)), np.nan)
        response[: len(self.sample_ids), : len(self.drug_ids)] = self.response
        return _Entities(
            np.concatenate([self.sample_ids, sample_ids]),
            np.concatenate([self.sample_features, sample_features]),
            np.concatenate([self.drug_ids, drug_ids]),
            np.concatenate([self.drug_features, drug_features]),
            response,
        )


@register(
    "srmf",
    description="SRMF matrix factorization model.",
    reference=_REFERENCE,
    license="NOASSERTION",
    transductive=True,
)
class SRMFPredictor(Predictor):
    """Registered SRMF predictor using similarity-regularized matrix factorization."""

    sample_inputs: ClassVar[Inputs] = Inputs.blocks("gene_expression")
    drug_inputs: ClassVar[Inputs] = Inputs.blocks("fingerprints")

    fixed_hyperparameters = {
        "K": 45,
        "max_iter": 50,
        "seed": 1,
    }

    @classmethod
    def get_hyperparameter_space(cls) -> dict[str, dict[str, Any]]:
        """Return the fixed rank and iterations and the regularisation weights, tuned.

        The paper (Wang et al., BMC Cancer 2017) fixes K = 45 for GDSC and selects the weights from
        ``lambda_l`` in 2^-3 to 2^2, ``lambda_d`` and ``lambda_c`` in 2^-5 to 2^1 and 0, on a response matrix
        scaled to [-1, 1] by its largest absolute value, as this predictor does; the demonstration script has 0.25,
        0 and 0.25, which are the defaults.

        :returns: Search-space specs with a declared default for each parameter.
        """
        small = [0.0, *(2.0**exponent for exponent in range(-5, 2))]
        return super().get_hyperparameter_space() | {
            "lambda_l": {
                "type": "categorical",
                "choices": [2.0**exponent for exponent in range(-3, 3)],
                "default": 0.25,
            },
            "lambda_d": {"type": "categorical", "choices": small, "default": 0.0},
            "lambda_c": {"type": "categorical", "choices": small, "default": 0.25},
        }

    #: The training entities, their features and responses divided by ``_scale``; set by ``_fit``.
    _training: _Entities

    #: The largest absolute training response, by which the responses are divided for the factorization.
    _scale: float

    #: The best drug and sample factors, indexed by entity id; set by ``_fit``.
    _best_u: pd.DataFrame
    _best_v: pd.DataFrame

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def _fit(self, data: PredictorInput) -> None:
        """Fit the SRMF model on training data.

        :param data: Training batch with gene_expression and fingerprints blocks.
        """
        drug = data.drug
        drug_pair_idx = require_drug_pair_idx(data.drug_pair_idx)
        sample_features = data.sample.blocks["gene_expression"].values
        drug_features = drug.blocks["fingerprints"].values
        cells = (data.sample_pair_idx, drug_pair_idx)
        sums = np.zeros((len(sample_features), len(drug_features)))
        counts = np.zeros_like(sums)
        np.add.at(sums, cells, data.response)
        np.add.at(counts, cells, 1.0)
        # Duplicate pairs are averaged, as the grouped mean of DrEvalPy 1.7.0; unobserved cells stay NaN.
        response = np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)
        # predict.m divides the response by its largest absolute value, factorizes, and multiplies back.
        self._scale = float(np.nanmax(np.abs(response))) or 1.0
        response = response / self._scale
        self._training = _Entities(
            data.sample.entity_ids.astype(str),
            sample_features,
            data.drug.entity_ids.astype(str),
            drug_features,
            response,
        )
        self._best_u, self._best_v = self._factorize(self._training)

    def _factorize(self, entities: _Entities) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Factorize the response matrix of *entities*, regularized by their feature similarities.

        :param entities: Samples and drugs to factorize, with their features and responses.
        :returns: The best drug factors and sample factors, indexed by entity id.
        """
        import pandas as pd

        # Sorted ids, as DrEvalPy 1.7.0 (np.unique): the seeded initial factors are drawn row by row.
        sample_order = np.argsort(entities.sample_ids, kind="stable")
        drug_order = np.argsort(entities.drug_ids, kind="stable")
        response = entities.response[np.ix_(sample_order, drug_order)]
        observed = ~np.isnan(response)

        # _cmf works in (drugs x samples) orientation, hence the transpositions.
        best_u, best_v = self._cmf(
            w=observed.T,
            int_mat=np.where(observed, response, 0.0).T,
            drug_mat=self._drug_similarity(entities.drug_features[drug_order]),
            cell_mat=np.corrcoef(entities.sample_features[sample_order], rowvar=True),
        )
        return (
            pd.DataFrame(best_u, index=entities.drug_ids[drug_order]),
            pd.DataFrame(best_v, index=entities.sample_ids[sample_order]),
        )

    @staticmethod
    def _drug_similarity(drug_features: np.ndarray) -> np.ndarray:
        """Compute pairwise Jaccard similarity over binary fingerprints.

        :param drug_features: Binary fingerprint matrix, one row per drug.
        :returns: Symmetric similarity matrix with ones on the diagonal.
        """
        from scipy.spatial.distance import pdist, squareform

        return 1.0 - squareform(pdist(drug_features, "jaccard"))

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def _predict(self, data: PredictorInput) -> np.ndarray:
        """Predict responses from the latent factors, factorizing again when *data* has new entities.

        :param data: Featurized pairs to score.
        :returns: One predicted response per pair.
        """
        best_u, best_v = self._best_u, self._best_v
        drug = data.drug
        drug_pair_idx = require_drug_pair_idx(data.drug_pair_idx)
        sample_rows = self._new_rows(data.sample.entity_ids, data.sample_pair_idx, best_v.index)
        drug_rows = self._new_rows(drug.entity_ids, drug_pair_idx, best_u.index)
        if sample_rows.size or drug_rows.size:
            best_u, best_v = self._factorize(
                self._training.extend(
                    data.sample.entity_ids[sample_rows].astype(str),
                    data.sample.blocks["gene_expression"].values[sample_rows],
                    drug.entity_ids[drug_rows].astype(str),
                    drug.blocks["fingerprints"].values[drug_rows],
                )
            )
        u = best_u.loc[data.drug_ids.astype(str)].to_numpy()
        v = best_v.loc[data.sample_ids.astype(str)].to_numpy()
        return self._scale * np.einsum("ij,ij->i", u, v)

    @staticmethod
    def _new_rows(entity_ids: np.ndarray, pair_idx: np.ndarray, known: pd.Index) -> np.ndarray:
        """Return the entity rows that pairs reference and that have no factors yet.

        :param entity_ids: Entity ids of one side's feature table.
        :param pair_idx: The entity row of each pair.
        :param known: Ids that already have factors.
        :returns: Sorted unique entity rows of unknown entities.
        """
        rows = np.unique(pair_idx)
        return rows[~np.isin(entity_ids[rows].astype(str), known)]

    # ------------------------------------------------------------------
    # SRMF algorithm internals
    # ------------------------------------------------------------------

    def _cmf(
        self,
        w: np.ndarray,
        int_mat: np.ndarray,
        drug_mat: np.ndarray,
        cell_mat: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Factorize the response matrix jointly with drug and sample similarity regularization.

        :param w: Binary weight matrix (drugs x samples).
        :param int_mat: Response interaction matrix (drugs x samples).
        :param drug_mat: Drug-drug similarity matrix.
        :param cell_mat: Sample similarity matrix.
        :returns: Best drug and sample latent factors.
        """
        hp = self._hyperparameters
        k = hp["K"]
        lambda_l, lambda_d, lambda_c = hp["lambda_l"], hp["lambda_d"], hp["lambda_c"]
        rng = np.random.default_rng(hp["seed"])
        m, n = w.shape
        u0 = np.sqrt(1 / k) * rng.standard_normal(size=(m, k))
        v0 = np.sqrt(1 / k) * rng.standard_normal(size=(n, k))

        best_u, best_v = u0, v0

        last_loss = self._compute_loss(u0, v0, w, int_mat, drug_mat, cell_mat)
        best_loss = last_loss
        wr = w * int_mat

        for _ in range(hp["max_iter"]):
            u = self._alg_update(u0, v0, w, wr, drug_mat, lambda_l, lambda_d)
            v = self._alg_update(v0, u, w.T, wr.T, cell_mat, lambda_l, lambda_c)
            curr_loss = self._compute_loss(u, v, w, int_mat, drug_mat, cell_mat)

            if curr_loss < best_loss:
                best_u, best_v = u, v
                best_loss = curr_loss

            delta_loss = (curr_loss - last_loss) / last_loss
            if abs(delta_loss) < 1e-6:
                break

            last_loss = curr_loss
            u0, v0 = u, v

        return best_u, best_v

    def _compute_loss(
        self,
        u: np.ndarray,
        v: np.ndarray,
        w: np.ndarray,
        int_mat: np.ndarray,
        drug_mat: np.ndarray,
        cell_mat: np.ndarray,
    ) -> np.float64:
        """Compute SRMF loss including similarity regularization.

        :param u: Drug latent factors.
        :param v: Sample latent factors.
        :param w: Binary weight matrix.
        :param int_mat: Response interaction matrix.
        :param drug_mat: Drug-drug similarity matrix.
        :param cell_mat: Sample similarity matrix.
        :returns: Total loss value.
        """
        loss = np.sum((w * (int_mat - np.dot(u, v.T))) ** 2)
        hp = self._hyperparameters
        loss += hp["lambda_l"] * (np.sum(u**2) + np.sum(v**2))
        loss += hp["lambda_d"] * np.sum((drug_mat - np.dot(u, u.T)) ** 2)
        loss += hp["lambda_c"] * np.sum((cell_mat - np.dot(v, v.T)) ** 2)
        return loss

    @staticmethod
    def _alg_update(
        u: np.ndarray,
        v: np.ndarray,
        w: np.ndarray,
        r: np.ndarray,
        s: np.ndarray,
        lambda_l: float,
        lambda_d: float,
    ) -> np.ndarray:
        """SRMF alternating update rule for latent factor matrix.

        :param u: Current latent factor matrix to update.
        :param v: Other latent factor matrix (fixed).
        :param w: Binary weight matrix.
        :param r: Weighted response matrix.
        :param s: Similarity matrix for regularization.
        :param lambda_l: L2 regularization weight.
        :param lambda_d: Similarity regularization weight.
        :returns: Updated latent factor matrix.
        """
        x = np.dot(r, v) + 2 * lambda_d * np.dot(s, u)
        y = 2 * lambda_d * np.dot(u.T, u)
        u0 = np.zeros_like(u)
        d = np.dot(v.T, v)
        m, _ = w.shape

        for i in range(m):
            ii = np.where(w[i, :] > 0)[0]
            if ii.size == 0:
                b = y + lambda_l * np.eye(u.shape[1])
            elif ii.size == w.shape[1]:
                b = d + y + lambda_l * np.eye(u.shape[1])
            else:
                a = np.dot(v[ii, :].T, v[ii, :])
                b = a + y + lambda_l * np.eye(u.shape[1])

            u0[i, :] = np.linalg.solve(b, x[i, :])
        return u0
