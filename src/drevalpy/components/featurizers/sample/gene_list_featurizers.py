"""The shipped gene-list featurizers: one per gene list of the ``gene_expression`` view.

Each is a :class:`~drevalpy.components.featurizers.sample.gene_list.GeneListFeaturizer` that sets ``gene_list`` to its
list and shares every hyperparameter with the others, so the classes differ only in the genes they keep. A test fails
on a list of ``GENE_LISTS_BY_VIEW["gene_expression"]`` without a featurizer here, or with two. The lists of the other
views are read by the ``view`` featurizer.
"""

from __future__ import annotations

from drevalpy.components.featurizers.sample.gene_list import GeneListFeaturizer
from drevalpy.registry.featurizer import register
from drevalpy.types.data.feature_source import Side


@register(
    "landmarkGenes",
    side=Side.SAMPLE,
    description="The 978 L1000 landmark genes with arcsinh and optional scaling.",
)
class LandmarkGenesFeaturizer(GeneListFeaturizer):
    """Keep the L1000 landmark genes."""

    gene_list = "landmark_genes"


@register(
    "landmarkGenesReduced",
    side=Side.SAMPLE,
    description="The landmark genes also measured in the copy-number, mutation and proteomics intersections.",
)
class LandmarkGenesReducedFeaturizer(GeneListFeaturizer):
    """Keep the landmark genes of the reduced gene universe."""

    gene_list = "landmark_genes_reduced"


@register(
    "geneExpressionIntersection",
    side=Side.SAMPLE,
    description="The genes in the expression view of every screen, with arcsinh and optional scaling.",
)
class GeneExpressionIntersectionFeaturizer(GeneListFeaturizer):
    """Keep the genes the expression view of every screen has."""

    gene_list = "gene_expression_intersection"


@register(
    "paccmannNetworkPropGenes",
    side=Side.SAMPLE,
    description="The PaccMann network-propagation genes with arcsinh and optional scaling.",
)
class PaccmannNetworkPropGenesFeaturizer(GeneListFeaturizer):
    """Keep the genes of the PaccMann network-propagation selection."""

    gene_list = "gene_list_paccmann_network_prop"


@register(
    "paccmannNetworkPropGenesReduced",
    side=Side.SAMPLE,
    description="The PaccMann network-propagation genes of the reduced gene universe.",
)
class PaccmannNetworkPropGenesReducedFeaturizer(GeneListFeaturizer):
    """Keep the PaccMann network-propagation genes of the reduced gene universe."""

    gene_list = "gene_list_paccmann_network_prop_reduced"


@register(
    "drugTargetGenes",
    side=Side.SAMPLE,
    description="The genes GDSC annotates as targets of its compounds, with arcsinh and optional scaling.",
)
class DrugTargetGenesFeaturizer(GeneListFeaturizer):
    """Keep the drug-target genes of the GDSC compound annotation."""

    gene_list = "drug_target_genes_all_drugs"


@register(
    "drugTargetGenesReduced",
    side=Side.SAMPLE,
    description="The drug-target genes of the reduced gene universe.",
)
class DrugTargetGenesReducedFeaturizer(GeneListFeaturizer):
    """Keep the drug-target genes of the reduced gene universe."""

    gene_list = "drug_target_genes_reduced"


@register(
    "tcgaAutoencoderGenes",
    side=Side.SAMPLE,
    description="The genes of the TCGA-pretrained autoencoder with arcsinh and optional scaling.",
)
class TcgaAutoencoderGenesFeaturizer(GeneListFeaturizer):
    """Keep the genes the TCGA-pretrained autoencoder reads."""

    gene_list = "tcga_autoencoder_genes_available"
