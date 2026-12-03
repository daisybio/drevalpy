News
====

.. role:: date
    :class: date

🍫 RidgeMLPEnsemble wins the chocolate challenge! :date:`2026-12-01`
-----------------------------------------------------------------------
Wow, that was fast!! The next model wins the chocolate challenge 🥳 Congrats to @ethankershner, who has contributed the model
RidgeMLPEnsemble, which significantly outperforms EnsembleMF in the LCO setting.
The chocolate challenge is therefore updated, again:

| 1. Integrate your model into DrEval. Check out the page on :doc:`benchmarking your own model <benchmark_overview>`.
| 2. :doc:`Run your model using the splits from the leaderboard <precomputed_splits>` either using the standalone or the Nextflow pipeline.
| 3. Let us know your results!
|    3.1. 🎊If you significantly outperform **RidgeMLPEnsemble** in the LCO setting, we will personally send you chocolate 🍫.
|    3.2. 🥺If you perform significantly worse than the NaiveDrugMeanPredictor, you will have to send us chocolate.

🍫 First model wins the chocolate challenge! :date:`2026-11-03`
-----------------------------------------------------------------
This just in!! Major congrats to @jfrog64, who has contributed the model RandomForestAEMolGNet, which significantly
outperforms the RandomForest in the LCO setting. It performs on-par with our current best model EnsembleMF.
The chocolate challenge is therefore updated:

| 1. Integrate your model into DrEval. Check out the page on :doc:`benchmarking your own model <benchmark_overview>`.
| 2. :doc:`Run your model using the splits from the leaderboard <precomputed_splits>` either using the standalone or the Nextflow pipeline.
| 3. Let us know your results!
|    3.1. 🎊If you significantly outperform **EnsembleMF** in the LCO setting, we will personally send you chocolate 🍫.
|    3.2. 🥺If you perform significantly worse than the NaiveDrugMeanPredictor, you will have to send us chocolate.

📄 Our paper is finally published! :date:`2026-05-12`
--------------------------------------------------------------
After a long, long journey, our paper is finally published at `Nature Communications <https://doi.org/10.1038/s41467-026-72903-w>`__!
You can now officially cite us with:

.. note::

    **Critical evaluation of drug response prediction models with DrEval.**
    Judith Bernett,  Pascal Iversen,  Mario Picciani,  Mathias Wilhelm,  Katharina Baum,  Markus List.
    *Nat Commun* **17**, 4238 (2026); doi: https://doi.org/10.1038/s41467-026-72903-w

📄 Our preprint is out! :date:`2025-05-29`
--------------------------------------------------------------
Check out our preprint on `bioRxiv <https://www.biorxiv.org/content/10.1101/2025.05.26.655288v1>`_!

.. note::

    **From Hype to Health Check: Critical Evaluation of Drug Response Prediction Models with DrEval.**
    Judith Bernett,  Pascal Iversen,  Mario Picciani,  Mathias Wilhelm,  Katharina Baum,  Markus List.
    *bioRxiv* 2025.05.26.655288; doi: https://doi.org/10.1101/2025.05.26.655288


🚀 We have launched the DrEval Challenge 🚀 :date:`2024-11-26`
--------------------------------------------------------------

| We think that it is possible to design a meaningful drug response prediction model that outperforms simple baseline models.
|
| The DrEval challenge is simple:
|
| 1. Integrate your model into DrEval by following the Contributor Guide.
| 2. Compare your model to the baseline models provided in the DrEval package, either using the standalone or the Nextflow pipeline.
| 3. Let us know your results!
|    3.1. 🎊If you significantly outperform the RandomForest baseline (gene expression + Morgan fingerprints) in the LCO setting or the GradientBoosting model (gene expression + Morgan fingerprints) in the LDO setting, we will personally send you chocolate 🍫.
|    3.2. 🥺If you perform significantly worse than the NaiveDrugMeanPredictor, you will have to send us chocolate.

📜 Origin Story 💊 :date:`2023-11-20`
--------------------------------------------------------------

    *Long ago, the people of science lived in harmony. Researchers collaborated, data flowed freely, and models were tested with integrity.
    But then, the H-Index Nation attacked.
    Suddenly, impact factors ruled all, flashy results overshadowed rigorous testing, and biased benchmarks spread like wildfire. Science, once a beacon of knowledge, became clouded by competition and questionable practices.
    Only a fair and unbiased framework could restore balance.
    And when the field needed it most—drevalpy was born.
    A framework designed to test drug response prediction models with fairness and transparency, cutting through bias and restoring the integrity of scientific evaluation.
    Though the fight against bad practices is long, with drevalpy, balance may yet be restored.*

..
   <!-- DrEvalPy is on PyPI :date:`2024-05-29` -->
   --------------------------------------
