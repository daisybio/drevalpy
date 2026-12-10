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
        "Batch size, learning rate, dropout, weight decay and the three encoder widths are tuned on the published "
        "grid of the benchmark repository (with one value for the encoders, where the benchmark has one each); "
        "the triplet weight, the margin and the 30 epochs are fixed. "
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

    #: Untuned settings: the triplet weight and margin and the epoch budget. The rest is tuned, see
    #: ``get_hyperparameter_space``.
    fixed_hyperparameters = {
        "gamma": 0.5,
        "epochs": 30,
        "margin": 1.5,
    }

    @classmethod
    def get_hyperparameter_space(cls) -> dict[str, dict[str, Any]]:
        """Return the fixed settings and the published grid of the training knobs and encoder widths.

        The grid is the one of the Hauptmann and Kramer benchmark (``src/config/hyperparameter.yaml`` of
        kramerlab/Multi-Omics_analysis, searched there with Ax): batch size 8, 16 or 32, learning rate 1e-3 or
        1e-2, dropout 0.1, 0.3, 0.5 or 0.7, weight decay 1e-4 to 1e-1 and the encoder widths 32 to 1024. One value
        serves all three encoders and the classifier, where the benchmark tunes each separately. The
        triplet weight ``gamma`` and the ``margin`` (1.5 of the original MOLI, outside the benchmark's 0.2 to 1
        because the triplets here are response-based) and the epochs (the benchmark's range is 2 to 20) are
        fixed. The defaults are the DrEvalPy 1.7.0 values, all inside the grid.

        :returns: Search-space specs with a declared default for each parameter.
        """
        widths = {"type": "categorical", "choices": [32, 64, 128, 256, 512, 1024], "default": 64}
        return super().get_hyperparameter_space() | {
            "mini_batch": {"type": "categorical", "choices": [8, 16, 32], "default": 32},
            "learning_rate": {"type": "categorical", "choices": [1e-3, 1e-2], "default": 1e-2},
            "dropout_rate": {"type": "categorical", "choices": [0.1, 0.3, 0.5, 0.7], "default": 0.5},
            "weight_decay": {"type": "categorical", "choices": [1e-4, 1e-3, 1e-2, 5e-2, 1e-1], "default": 1e-4},
            **{name: dict(widths) for name in ("h_dim1", "h_dim2", "h_dim3")},
        }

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
