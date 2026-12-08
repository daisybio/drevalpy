"""SuperFELTR literature predictor consuming PredictorInput directly."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from drevalpy.components.predictors.literature._omics import (
    OMIC_BLOCK_NAMES,
    SingleDrugOmicsPredictor,
    fit_omics_model,
    omic_widths,
)
from drevalpy.execution._training_log import fit_scope
from drevalpy.registry._component import LiteratureReference
from drevalpy.registry.predictor import register
from drevalpy.types.data.predictor_input import PredictorInput

# .utils imports pytorch_lightning at module scope, and this module is imported
# eagerly by register_builtins(), so the encoder/regressor imports are
# deferred to the methods that construct them. Guarded by
# tests/test_import_cost_policy.py.
if TYPE_CHECKING:
    import pytorch_lightning as pl

    from .utils import SuperFELTEncoder, SuperFELTRegressor

_REFERENCE = LiteratureReference(
    repo_url="https://github.com/DMCB-GIST/Super.FELT",
    citation_doi="10.1186/s12859-023-05166-7",
    citation_text=(
        "SuperFELTR is a regression adaptation of Super.FELT (Park et al., BMC Bioinformatics 2021, "
        "doi:10.1186/s12859-021-04146-z); the DOI above is the Hauptmann and Kramer benchmark that "
        "compares MOLI and Super.FELT."
    ),
    deviations=(
        "Dropout and weight decay are tuned over the values of the eight published hyperparameter sets, one value "
        "for encoders and classifier; the 30 epochs replace the published 10, 5, 3 and 5 of the stages. "
        "Regression adaptation: preserve supervised omics encoders and triplet training; use continuous "
        "response triplets and MSE regression without the binary classifier sigmoid/BCE."
    ),
)


@register(
    "superfeltr",
    description="SuperFELTR single-drug multi-omics model.",
    reference=_REFERENCE,
    license="NOASSERTION",
)
class SuperFELTRPredictor(SingleDrugOmicsPredictor):
    """SuperFELTR predictor: per-drug multi-omics with independent encoders."""

    _models: dict[str, SuperFELTRegressor]

    fixed_hyperparameters = {
        "mini_batch": 55,
        "out_dim_expr_encoder": 256,
        "out_dim_mutation_encoder": 32,
        "out_dim_cnv_encoder": 64,
        "epochs": 30,
        "margin": 1.0,
        "learning_rate": 0.01,
    }

    @classmethod
    def get_hyperparameter_space(cls) -> dict[str, dict[str, Any]]:
        """Return the fixed settings and the published dropouts and weight decays.

        The published ``Super_FELT_main.py`` runs eight hyperparameter sets of encoder and classifier dropout and
        weight decay (dropouts 0.1, 0.3, 0.4, 0.5, 0.7; weight decays 0, 0.01, 0.05, 0.1, 0.15) with batch size 55,
        learning rate 0.01 and margin 1 fixed. One dropout and one weight decay serve encoders and classifier here,
        each tuned over the values of the sets. The default 0.5 and 0.01 is the published set 4.

        :returns: Search-space specs with a declared default for each parameter.
        """
        return super().get_hyperparameter_space() | {
            "dropout_rate": {"type": "categorical", "choices": [0.1, 0.3, 0.4, 0.5, 0.7], "default": 0.5},
            "weight_decay": {"type": "categorical", "choices": [0.0, 0.01, 0.05, 0.1, 0.15], "default": 0.01},
        }

    def _fit_drug(self, drug_id: str, data: PredictorInput) -> SuperFELTRegressor:
        """Fit a single-drug SuperFELTR model including encoders and regressor.

        :param drug_id: Identifier of the drug to train on.
        :param data: Subset batch for this drug.
        :returns: The fitted regressor, which holds the fitted encoders.
        """
        from drevalpy.components.predictors.literature.molir.utils import triplet_ranges

        ranges = triplet_ranges(data.response)
        trainable = self._trainable(data)
        encoders = self._fit_encoders(omic_widths(data), ranges, data, trainable)
        return self._fit_regressor(encoders, data, trainable)

    def _fit_encoders(
        self,
        widths: tuple[int, ...],
        ranges: tuple[float, float],
        data: PredictorInput,
        trainable: bool,
    ) -> tuple[SuperFELTEncoder, SuperFELTEncoder, SuperFELTEncoder]:
        """Train one independent encoder per omic view.

        Each encoder sees all three views in every batch and selects its own, so they
        share the loaders even though they are fitted separately.

        :param widths: Input width of each omic view.
        :param ranges: Positive and negative triplet-loss ranges.
        :param data: Training batch carrying all three omic views and optional early-stopping pairs.
        :param trainable: Whether there are enough pairs to fit at all.
        :returns: The three encoders, in ``OMIC_BLOCK_NAMES`` order.
        """
        from .utils import SuperFELTEncoder

        encoders = []
        for omic_type, width in zip(OMIC_BLOCK_NAMES, widths, strict=True):
            encoder = SuperFELTEncoder(
                input_size=width,
                hpams=dict(self._hyperparameters),
                omic_type=omic_type,
                ranges=ranges,
            )
            if trainable:
                best_ckpt = self._fit_module(encoder, data, f"{omic_type}_encoder")
                encoder = SuperFELTEncoder.load_from_checkpoint(best_ckpt.best_model_path)
            encoders.append(encoder)
        return encoders[0], encoders[1], encoders[2]

    def _fit_regressor(
        self,
        encoders: tuple[SuperFELTEncoder, SuperFELTEncoder, SuperFELTEncoder],
        data: PredictorInput,
        trainable: bool,
    ) -> SuperFELTRegressor:
        """Train the regression head on top of the frozen encoders.

        :param encoders: The fitted encoders.
        :param data: Training batch carrying all three omic views and optional early-stopping pairs.
        :param trainable: Whether there are enough pairs to fit at all.
        :returns: The regressor, loaded from its best checkpoint when it was fitted.
        """
        from .utils import ENCODER_DIM_KEYS, SuperFELTRegressor

        input_size = sum(self._hyperparameters[key] for key in ENCODER_DIM_KEYS.values())
        regressor = SuperFELTRegressor(
            input_size=input_size,
            hpams=dict(self._hyperparameters),
            encoders=encoders,
        )
        if not trainable:
            return regressor

        best_checkpoint = self._fit_module(regressor, data, "regressor")
        return SuperFELTRegressor.load_from_checkpoint(
            best_checkpoint.best_model_path,
            input_size=input_size,
            hpams=dict(self._hyperparameters),
            encoders=encoders,
        )

    def _fit_module(self, model: pl.LightningModule, data: PredictorInput, scope: str) -> pl.callbacks.ModelCheckpoint:
        """Fit one encoder or the regressor at this predictor's accelerator level, with early stopping.

        :param model: Encoder or regressor to fit.
        :param data: Training batch carrying all three omic views and optional early-stopping pairs.
        :param scope: Name its epochs are logged under, such as ``"regressor"``.
        :returns: The checkpoint callback holding the best epoch.
        """
        with fit_scope(scope):
            return fit_omics_model(
                model,
                data,
                batch_size=self._hyperparameters["mini_batch"],
                epochs=self._hyperparameters["epochs"],
                accelerator=self.accelerator,
            )
