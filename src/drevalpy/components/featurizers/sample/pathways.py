"""Pathway featurizer for Precily."""

from __future__ import annotations

import tempfile
from typing import ClassVar, Self

import numpy as np
from upath import UPath

from drevalpy.components.featurizers._dense import dense_result
from drevalpy.components.featurizers.featurizer import Featurizer, FitEntities
from drevalpy.components.featurizers.sample._msigdb import get_precily_gmt
from drevalpy.errors import NotFittedError
from drevalpy.registry.featurizer import register
from drevalpy.types.data.feature_block import FeaturizerOutput
from drevalpy.types.data.feature_source import FeatureSource, Side
from drevalpy.types.data.views import PATHWAYS_GMT_KEY


@register(
    "pathways",
    side=Side.SAMPLE,
    description="GSVA pathway features computed per-split (set-dependent).",
    # MSigDB is CC-BY-4.0; its KEGG and BioCarta gene sets come with their own terms.
    artifact_license="CC-BY-4.0 AND LicenseRef-KEGG AND LicenseRef-BioCarta",
    transductive=True,
)
class PathwaysSampleFeaturizer(Featurizer):
    """Pathways sample featurizer component.

    Set-dependent: GSVA enrichment scores depend on the distribution of all
    samples in the expression matrix, so they must be computed per-split.

    Transductive: ``transform`` scores samples it was not fitted on by running GSVA again over the
    training samples and every new sample of the call, so the score of a new sample depends on the
    other new samples transformed with it.

    The gene sets come from ``mdata.uns["pathways_gmt"]`` when the dataset carries them, and
    otherwise from the MSigDB C2 CP v6.1 file, which is downloaded into the cache on first use.
    """

    input_views: ClassVar[tuple[str, ...]] = ("pathways",)
    source_views: ClassVar[tuple[str, ...]] = ("gene_expression",)

    def __init__(self, *, view: str = "pathways") -> None:
        """Bind the name of the emitted pathway view.

        :param view: Block name for the pathway scores; also the view name reported as input.
        """
        self._view = view
        self._fit_scores: np.ndarray | None = None
        self._fit_ids: np.ndarray | None = None
        self._pathway_names: tuple[str, ...] | None = None
        self._gmt_text: str | None = None

    def fit(self, source: FeatureSource, entities: FitEntities) -> Self:
        """Compute GSVA on the training samples, in the given order, and keep the scores as reference.

        :param source: Feature source of the sample side.
        :param entities: The usable entity IDs to fit on.
        :returns: This featurizer, fitted.
        """
        self._pathway_names = None
        self._gmt_text = None
        self._fit_scores = self._run_gsva(source, entities.train)
        self._fit_ids = entities.train
        return self

    def transform(self, source: FeatureSource, ids: np.ndarray) -> FeaturizerOutput:
        """Return GSVA scores for *ids*: the fitted ones, re-running GSVA with the training samples for others.

        :param source: Feature source of the sample side.
        :param ids: Sample IDs, in output order.
        :returns: One block named after the view, labelled with the pathway names.
        :raises NotFittedError: If called before ``fit``.
        """
        if self._fit_scores is None or self._fit_ids is None:
            msg = "PathwaysSampleFeaturizer must be fit before transform"
            raise NotFittedError(msg)
        import pandas as pd

        fitted_rows = pd.Index(self._fit_ids.astype(str)).get_indexer(ids.astype(str))
        known = fitted_rows >= 0
        if known.all():
            matrix = self._fit_scores[fitted_rows]
        else:
            all_ids = np.unique(np.concatenate([self._fit_ids, ids]))
            result = self._run_gsva(source, all_ids)
            new_rows = pd.Index(all_ids.astype(str)).get_indexer(ids.astype(str))
            matrix = np.where(known[:, None], self._fit_scores[fitted_rows], result[new_rows])
        return dense_result(ids, self._view, matrix, self._pathway_names)

    def _run_gsva(self, source: FeatureSource, entity_ids: np.ndarray) -> np.ndarray:
        """Run GSVA on the given samples.

        :param source: Feature source providing sample views.
        :param entity_ids: Sample IDs.
        :returns: Float32 array of shape (len(entity_ids), n_pathways).
        :raises ValueError: If the gene expression view has no feature names, or the GSVA output
            lacks pathways from the fitted schema.
        """
        import gseapy as gp

        if self._gmt_text is None:
            stored = source.uns(PATHWAYS_GMT_KEY)
            self._gmt_text = get_precily_gmt().read_text(encoding="utf-8") if stored is None else str(stored)

        import pandas as pd

        expr_matrix = source.view("gene_expression", entity_ids)
        gene_names = source.feature_names("gene_expression")
        if gene_names is None:
            msg = "gene_expression view must provide feature names"
            raise ValueError(msg)

        expr_df = pd.DataFrame(expr_matrix, index=entity_ids, columns=list(gene_names))
        expr_genes_by_samples = expr_df.T

        with tempfile.TemporaryDirectory() as gmt_dir:
            gmt_path = UPath(gmt_dir) / "pathways.gmt"
            gmt_path.write_text(self._gmt_text, encoding="utf-8")
            gv = gp.gsva(
                data=expr_genes_by_samples,
                gene_sets=str(gmt_path),
                kcdf="Gaussian",
                min_size=5,
                max_size=2000,
                mx_diff=True,
                threads=4,
                seed=42,
                outdir=None,
                verbose=False,
            )

        long = gv.res2d.copy()
        cols = {c.lower(): c for c in long.columns}
        term_col = cols.get("term", "Term")
        name_col = cols.get("name", "Name")
        es_col = cols.get("es", cols.get("nes", "ES"))
        wide = long.pivot(index=term_col, columns=name_col, values=es_col)
        scores = wide.T.astype(np.float32)
        if self._pathway_names is None:
            self._pathway_names = tuple(scores.columns)
        elif not set(self._pathway_names).issubset(scores.columns):
            raise ValueError("GSVA output is missing pathways from the fitted schema")
        scores = scores.loc[:, list(self._pathway_names)]

        return scores.reindex(entity_ids, fill_value=0).to_numpy(dtype=np.float32)
