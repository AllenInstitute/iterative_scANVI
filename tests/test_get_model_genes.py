"""Tests for get_model_genes — does not require GPU."""
import numpy as np
import pandas as pd
import pytest
from iterative_scANVI.mapping import get_model_genes

# Default kwargs that get_model_genes expects via **kwargs
_BASE_KWARGS = dict(
    layer=None,
    groupby="class",
    use_hvg=True,
    use_de=False,  # DE is slow; tested separately
    n_top_genes=100,
    n_downsample_ref=500,
    min_ref_cells=5,
    n_ref_genes=10,
    user_genes=None,
)


def test_get_model_genes_hvg(small_adata_ref):
    """HVG-only mode returns a non-empty list of valid gene names."""
    genes = get_model_genes(small_adata_ref.copy(), **_BASE_KWARGS)
    assert len(genes) > 0
    assert len(genes) <= small_adata_ref.n_vars
    assert all(g in small_adata_ref.var_names for g in genes)


def test_get_model_genes_returns_unique(small_adata_ref):
    """Returned gene list has no duplicates."""
    genes = get_model_genes(small_adata_ref.copy(), **_BASE_KWARGS)
    assert len(genes) == len(np.unique(genes))


def test_get_model_genes_de(small_adata_ref):
    """DE mode (use_de=True) returns genes; requires ≥2 non-Unknown categories."""
    kwargs = {**_BASE_KWARGS, "use_hvg": False, "use_de": True}
    genes = get_model_genes(small_adata_ref.copy(), **kwargs)
    # With ≥2 class labels the DE path should produce at least some genes
    assert len(genes) > 0


def test_get_model_genes_combined(small_adata_ref):
    """HVG + DE combined result is still within the gene universe."""
    kwargs = {**_BASE_KWARGS, "use_hvg": True, "use_de": True}
    genes = get_model_genes(small_adata_ref.copy(), **kwargs)
    assert len(genes) <= small_adata_ref.n_vars


def test_get_model_genes_de_single_category_warns(small_adata_ref):
    """DE mode with only one non-Unknown category emits a warning and does not crash."""
    adata = small_adata_ref.copy()
    # Collapse all cells into a single class — DE is undefined with one group
    adata.obs["class"] = pd.Categorical(["Neuron"] * adata.n_obs)
    kwargs = {**_BASE_KWARGS, "use_hvg": False, "use_de": True}
    with pytest.warns(UserWarning, match="only one label"):
        genes = get_model_genes(adata, **kwargs)
    assert isinstance(genes, (list, np.ndarray))
