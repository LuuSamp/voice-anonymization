"""Named feature extractors for difficulty / comparison catalogs."""

from src.evaluation.features.base import FeatureSpec, SampleFeatures
from src.evaluation.features.embedder import (
    NoOpEmbedder,
    ResidualLogMelBandsEmbedder,
    ResidualLogMelEmbedder,
    ResidualLogMelEnergyEmbedder,
    ResidualLogMelStatsEmbedder,
    get_residual_embedder,
    list_residual_embedder_ids,
)
from src.evaluation.features.projection import (
    EMB_AXIS_SPECS,
    UMAP8_AXIS_SPECS,
    UMAP15_AXIS_SPECS,
    apply_per_model_pca,
    apply_per_model_umap,
    apply_umap_presets,
    emb_axes_dict,
    embedding_metadata,
    pca_project_2d,
    umap_axes_dict,
    umap_project_2d,
)
from src.evaluation.features.registry import axes_dict, get, list_extractors, register
from src.evaluation.features.separation import SeparationFeatureExtractor

__all__ = [
    "EMB_AXIS_SPECS",
    "UMAP8_AXIS_SPECS",
    "UMAP15_AXIS_SPECS",
    "FeatureSpec",
    "NoOpEmbedder",
    "ResidualLogMelBandsEmbedder",
    "ResidualLogMelEmbedder",
    "ResidualLogMelEnergyEmbedder",
    "ResidualLogMelStatsEmbedder",
    "SampleFeatures",
    "SeparationFeatureExtractor",
    "apply_per_model_pca",
    "apply_per_model_umap",
    "apply_umap_presets",
    "axes_dict",
    "emb_axes_dict",
    "embedding_metadata",
    "get",
    "get_residual_embedder",
    "list_extractors",
    "list_residual_embedder_ids",
    "pca_project_2d",
    "register",
    "umap_axes_dict",
    "umap_project_2d",
]
