"""MOLIR literature predictor consuming PredictorInput directly."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from drevalpy.components.predictors.literature._omics import SingleDrugOmicsPredictor, omic_widths
from drevalpy.registry._component import LiteratureReference
from drevalpy.registry.predictor import register
from drevalpy.types.data.predictor_input import PredictorInput

# MOLIModel lives in .utils, which imports pytorch_lightning at module scope. This
# module is imported eagerly by register_builtins(), so the import is
# deferred to the methods that construct a model - keeping the training stack off
# the critical path of `import drevalpy`. Guarded by tests/test_import_cost_policy.py.
if TYPE_CHECKING:
    from drevalpy.components.predictors.literature.molir.utils import MOLIModel

_REFERENCE = LiteratureReference(
    repo_url="https://github.com/kramerlab/Multi-Omics_analysis",
    citation_doi="10.1186/s12859-023-05166-7",
    citation_text=(
        "MOLIR is a regression adaptation of MOLI (Sharifi-Noghabi et al., Bioinformatics 2019, "
        "doi:10.1093/bioinformatics/btz318); the DOI above is the Hauptmann and Kramer benchmark that "
        "compares MOLI and Super.FELT."
    ),
    deviations=(
        "Regression adaptation of kramerlab Multi-Omics_analysis MOLI: preserve encoders and late "
        "integration, replace classification sigmoid/BCE with continuous outputs/MSE and response-based "
        "triplet sampling."
    ),
)


@register(
    "molir",
    description="MOLIR single-drug multi-omics model.",
    reference=_REFERENCE,
    license="GPL-3.0-only",
    transductive=True,
)
class MOLIRPredictor(SingleDrugOmicsPredictor):
    """MOLIR predictor: per-drug multi-omics late integration model.

    It is transductive: the model L2-normalises the concatenated encodings over the batch, at prediction too
    (``normalize(z, p=2, dim=0)``, as in the published model), so a pair's prediction depends on the pairs predicted
    with it. The responses of those pairs are never read.
    """

    _models: dict[str, MOLIModel]

    #: Untuned settings; the encoder widths are tuned, see ``get_hyperparameter_space``.
    fixed_hyperparameters = {
        "mini_batch": 32,
        "learning_rate": 0.01,
        "dropout_rate": 0.5,
        "weight_decay": 0.0001,
        "gamma": 0.5,
        "epochs": 30,
        "margin": 1.5,
    }

    @classmethod
    def get_hyperparameter_space(cls) -> dict[str, dict[str, Any]]:
        """Return the fixed settings and the DrEvalPy 1.7.0 grid of each encoder width, 64 or 16.

        :returns: Search-space specs with a declared default for each parameter.
        """
        widths = {"type": "categorical", "choices": [64, 16], "default": 64}
        return super().get_hyperparameter_space() | {name: dict(widths) for name in ("h_dim1", "h_dim2", "h_dim3")}

    def _fit_drug(self, drug_id: str, data: PredictorInput) -> MOLIModel:
        """Fit a single-drug MOLIR model.

        :param drug_id: Identifier of the drug to train on.
        :param data: Subset batch for this drug.
        :returns: The fitted model, or ``None`` when the drug has fewer pairs than one mini-batch: its pairs are then
            predicted as NaN, not by an untrained network.
        """
        if not self._trainable(data):
            return None
        model = self._build_model(omic_widths(data))
        model.fit(data, self.accelerator)
        return model

    def _build_model(self, widths: tuple[int, ...]) -> MOLIModel:
        """Construct an untrained MOLIR model sized to the three omic views.

        :param widths: Feature widths of the expression, mutation and CNV views.
        :returns: The initialized model.
        """
        from drevalpy.components.predictors.literature.molir.utils import MOLIModel

        return MOLIModel(
            hpams=dict(self._hyperparameters),
            input_dim_expr=widths[0],
            input_dim_mut=widths[1],
            input_dim_cnv=widths[2],
        )
