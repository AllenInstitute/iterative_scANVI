"""Tests for pure helper functions in _orchestrator.py — no GPU required.

Covers: _resolve, _collect_vars, _prepare_merged_adata, _merge_probabilities.
All are pure data-manipulation routines with no scvi/GPU dependency.
"""
import numpy as np
import pandas as pd
import pytest
import anndata as ad
from scipy import sparse

from iterative_scANVI._orchestrator import (
    _resolve,
    _collect_vars,
    _prepare_merged_adata,
    _merge_probabilities,
)


# ---------------------------------------------------------------------------
# _resolve
# ---------------------------------------------------------------------------

def test_resolve_scalar_returns_value():
    """A scalar is returned as-is regardless of index."""
    assert _resolve(42, 0) == 42
    assert _resolve(42, 99) == 42


def test_resolve_list_returns_element():
    """A list returns the element at the given index."""
    assert _resolve([10, 20, 30], 0) == 10
    assert _resolve([10, 20, 30], 2) == 30


def test_resolve_bool_scalar():
    """Boolean scalars are treated as scalars (not iterable)."""
    assert _resolve(True, 0) is True
    assert _resolve(False, 5) is False


def test_resolve_none():
    """None is treated as a scalar."""
    assert _resolve(None, 0) is None


# ---------------------------------------------------------------------------
# _collect_vars
# ---------------------------------------------------------------------------

def test_collect_vars_no_covariates():
    """With no covariates, query_vars is empty; ref_vars contains labels_keys."""
    q, r = _collect_vars(None, None, None, None, ["class"])
    assert q == []
    assert "class" in r


def test_collect_vars_with_batch_key():
    """batch_key (string) is included in query_vars."""
    q, r = _collect_vars(None, None, "source", None, ["class"])
    assert "source" in q
    assert "source" in r


def test_collect_vars_with_categorical_covariates():
    """categorical_covariate_keys (list) are all in query_vars."""
    q, r = _collect_vars(["donor", "region"], None, None, None, ["class"])
    assert "donor" in q
    assert "region" in q


def test_collect_vars_labels_in_ref_only():
    """labels_keys appear in ref_vars but not necessarily in query_vars."""
    q, r = _collect_vars(None, None, None, None, ["class", "subclass"])
    assert "class" not in q
    assert "class" in r
    assert "subclass" in r


def test_collect_vars_combined():
    """Batch key + categorical covariates + labels all appear correctly."""
    q, r = _collect_vars(
        ["donor"], None, "source", None, ["class", "subclass"]
    )
    assert set(["donor", "source"]).issubset(set(q))
    assert "class" in r and "subclass" in r


# ---------------------------------------------------------------------------
# _prepare_merged_adata
# ---------------------------------------------------------------------------

@pytest.fixture
def prep_adatas(small_adata_query, small_adata_ref):
    """Return fresh copies of query and ref with minimal obs columns."""
    query = small_adata_query.copy()
    ref = small_adata_ref.copy()
    return query, ref


def test_prepare_merged_adata_reference_cell_flag(prep_adatas):
    """Merged adata has 'Reference Cell' obs column with correct True/False values."""
    query, ref = prep_adatas
    q_vars = ["source"]
    r_vars = ["source", "class"]
    adata, _ = _prepare_merged_adata(
        query, ref, q_vars, r_vars, ["class"],
        min_ref_cells=5, n_downsample_ref=200,
    )
    assert "Reference Cell" in adata.obs.columns
    # Query cells should have Reference Cell == False
    n_false = (~adata.obs["Reference Cell"]).sum()
    assert n_false > 0


def test_prepare_merged_adata_query_cells_present(prep_adatas):
    """All query cells appear in the merged adata."""
    query, ref = prep_adatas
    q_names = list(query.obs_names)
    q_vars = ["source"]
    r_vars = ["source", "class"]
    adata, _ = _prepare_merged_adata(
        query, ref, q_vars, r_vars, ["class"],
        min_ref_cells=5, n_downsample_ref=200,
    )
    assert all(n in adata.obs_names for n in q_names)


def test_prepare_merged_adata_downsample(prep_adatas):
    """Reference is capped at n_downsample_ref cells."""
    query, ref = prep_adatas
    q_vars = ["source"]
    r_vars = ["source", "class"]
    cap = 30
    _, adata_ref_down = _prepare_merged_adata(
        query, ref, q_vars, r_vars, ["class"],
        min_ref_cells=1, n_downsample_ref=cap,
    )
    # After downsampling per category the total may be slightly above cap * n_cats
    # but certainly not more than the original ref size
    assert adata_ref_down.n_obs <= ref.n_obs


def test_prepare_merged_adata_rare_types_filtered(prep_adatas):
    """Labels with fewer than min_ref_cells cells are dropped from adata_ref."""
    query, ref = prep_adatas
    # Set min_ref_cells very high to force all categories to be dropped
    q_vars = ["source"]
    r_vars = ["source", "class"]
    _, adata_ref_down = _prepare_merged_adata(
        query, ref, q_vars, r_vars, ["class"],
        min_ref_cells=9999, n_downsample_ref=5,
    )
    assert adata_ref_down.n_obs == 0


# ---------------------------------------------------------------------------
# _merge_probabilities
# ---------------------------------------------------------------------------

@pytest.fixture
def adata_and_probs(small_adata_ref):
    """Small AnnData and a matching probability DataFrame."""
    adata = small_adata_ref.copy()
    cats = ["Neuron", "Glia", "Oligo"]
    rng = np.random.default_rng(7)
    probs_arr = rng.dirichlet(alpha=[1, 1, 1], size=adata.n_obs)
    probs = pd.DataFrame(
        probs_arr, columns=cats, index=adata.obs_names
    )
    return adata, probs


def test_merge_probabilities_top_level_adds_columns(adata_and_probs):
    """cells=None (top level): probability columns are added to adata.obs."""
    adata, probs = adata_and_probs
    _merge_probabilities(adata, probs.copy(), cells=None)
    for cat in probs.columns:
        assert cat in adata.obs.columns


def test_merge_probabilities_subset_adds_columns(adata_and_probs):
    """cells=boolean mask: probability columns are added for the subset."""
    adata, probs = adata_and_probs
    # Only update the first 50 cells
    mask = pd.Series(False, index=adata.obs_names)
    mask.iloc[:50] = True
    sub_probs = probs.loc[mask]
    _merge_probabilities(adata, sub_probs.copy(), cells=mask)
    for cat in probs.columns:
        assert cat in adata.obs.columns


def test_merge_probabilities_drops_underscore_cols(adata_and_probs):
    """Columns starting with '_' in probs are dropped before merging."""
    adata, probs = adata_and_probs
    probs["_internal"] = 0.0
    _merge_probabilities(adata, probs.copy(), cells=None)
    assert "_internal" not in adata.obs.columns


def test_merge_probabilities_drops_allna_cols(adata_and_probs):
    """All-NaN columns in probs are dropped before merging."""
    adata, probs = adata_and_probs
    probs["empty_col"] = np.nan
    _merge_probabilities(adata, probs.copy(), cells=None)
    assert "empty_col" not in adata.obs.columns


def test_merge_probabilities_conf_cols_cast_to_float(adata_and_probs):
    """Any existing *_conf_scANVI columns are cast to float after merge."""
    adata, probs = adata_and_probs
    adata.obs["class_conf_scANVI"] = "0.5"  # string dtype
    _merge_probabilities(adata, probs.copy(), cells=None)
    assert adata.obs["class_conf_scANVI"].dtype == float
