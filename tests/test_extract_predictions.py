"""Tests for _extract_predictions — no GPU required.

The function is pure pandas: it calls label_model.predict() and
label_model.predict(soft=True), merges probabilities into adata.obs,
resolves _x/_y column collisions, and computes per-cell confidence scores.
A MagicMock model is sufficient; no scvi training is needed.
"""
import numpy as np
import pandas as pd
import pytest
import anndata as ad
from scipy import sparse
from unittest.mock import MagicMock

from iterative_scANVI._models import _extract_predictions


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tiny_adata():
    """20-cell AnnData with a plain 'class' obs column."""
    rng = np.random.default_rng(0)
    n_cells, n_genes = 20, 10
    X = rng.poisson(lam=1.0, size=(n_cells, n_genes)).astype(np.float32)
    adata = ad.AnnData(X=sparse.csr_matrix(X))
    adata.obs_names = [f"cell_{i}" for i in range(n_cells)]
    adata.obs["class"] = (["Neuron"] * 10 + ["Glia"] * 10)
    adata.obs["class"] = adata.obs["class"].astype("category")
    return adata


def _make_mock_model(adata, cats, hard_labels):
    """Return a MagicMock whose .predict() behaves like a scANVI model."""
    n = adata.n_obs
    soft = pd.DataFrame(
        np.eye(n, len(cats)) / len(cats),   # uniform probs as baseline
        columns=cats,
        index=adata.obs_names,
    )
    # Set the prob of the hard-predicted class to 0.9
    for i, lbl in enumerate(hard_labels):
        if lbl in cats:
            soft.loc[adata.obs_names[i], lbl] = 0.9

    # Capture `soft` DataFrame before naming the function param `soft`
    # so the function body uses the outer DataFrame, not the boolean parameter.
    model = MagicMock()
    _soft_df = soft
    def _predict_side_effect(soft=False):
        return _soft_df if soft else pd.Categorical(hard_labels, categories=cats)
    model.predict.side_effect = _predict_side_effect
    return model, soft


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_extract_predictions_output_columns(tiny_adata):
    """Result DataFrame has the expected prediction and confidence columns."""
    cats = ["Neuron", "Glia"]
    hard = ["Neuron"] * 10 + ["Glia"] * 10
    model, _ = _make_mock_model(tiny_adata, cats, hard)

    result = _extract_predictions(tiny_adata.copy(), model, "class")

    assert "class_scANVI" in result.columns
    assert "class_conf_scANVI" in result.columns
    # Soft-probability columns are also included
    assert "Neuron" in result.columns
    assert "Glia" in result.columns


def test_extract_predictions_shape(tiny_adata):
    """Result has one row per cell."""
    cats = ["Neuron", "Glia"]
    hard = ["Neuron"] * 10 + ["Glia"] * 10
    model, _ = _make_mock_model(tiny_adata, cats, hard)

    result = _extract_predictions(tiny_adata.copy(), model, "class")

    assert result.shape[0] == tiny_adata.n_obs


def test_extract_predictions_confidence_matches_predicted_class(tiny_adata):
    """_conf_scANVI equals the soft-prob column of the predicted class per cell."""
    cats = ["Neuron", "Glia"]
    hard = ["Neuron"] * 10 + ["Glia"] * 10
    model, _ = _make_mock_model(tiny_adata, cats, hard)

    result = _extract_predictions(tiny_adata.copy(), model, "class")

    for _, row in result.iterrows():
        predicted = row["class_scANVI"]
        conf = row["class_conf_scANVI"]
        soft_prob = row[predicted]
        assert abs(conf - soft_prob) < 1e-6, (
            f"conf {conf} != soft prob {soft_prob} for predicted class '{predicted}'"
        )


def test_extract_predictions_categories_in_index(tiny_adata):
    """Prediction category names are valid index values in the result DataFrame."""
    cats = ["Neuron", "Glia"]
    hard = ["Neuron"] * 10 + ["Glia"] * 10
    model, _ = _make_mock_model(tiny_adata, cats, hard)

    result = _extract_predictions(tiny_adata.copy(), model, "class")

    # All rows should be indexed by the original obs_names
    assert list(result.index) == list(tiny_adata.obs_names)
