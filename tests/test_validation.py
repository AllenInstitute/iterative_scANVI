"""Tests for iteratively_map input validation — no GPU required.

Each test exercises one error branch in the validation block (lines 218–313 of
mapping.py).  None of these reach model-training code, so they run fast on CPU.
All use copies of the session fixtures to avoid mutating shared state.
"""
import numpy as np
import pytest
import anndata as ad
from scipy import sparse as sp

from iterative_scANVI.mapping import iteratively_map

# Minimal kwargs that pass all OTHER validation checks so each test isolates
# exactly one failure mode.
_BASE_KWARGS = dict(
    output_dir="/dev/null",   # never reached — all tests raise before disk I/O
    labels_keys=["class"],
    batch_key=None,
)


# ---------------------------------------------------------------------------
# Type checks
# ---------------------------------------------------------------------------

def test_wrong_type_query(small_adata_ref):
    """Non-AnnData query raises TypeError."""
    with pytest.raises(TypeError, match="incorrect type"):
        iteratively_map({"not": "anndata"}, small_adata_ref.copy(), **_BASE_KWARGS)


def test_wrong_type_ref(small_adata_query):
    """Non-AnnData reference raises TypeError."""
    with pytest.raises(TypeError, match="incorrect type"):
        iteratively_map(small_adata_query.copy(), {"not": "anndata"}, **_BASE_KWARGS)


# ---------------------------------------------------------------------------
# labels_keys checks
# ---------------------------------------------------------------------------

def test_empty_labels_keys(small_adata_query, small_adata_ref):
    """Empty labels_keys list raises ValueError."""
    with pytest.raises(ValueError, match="at least 1 label"):
        iteratively_map(
            small_adata_query.copy(),
            small_adata_ref.copy(),
            output_dir="/dev/null",
            labels_keys=[],
        )


def test_labels_keys_not_a_list(small_adata_query, small_adata_ref):
    """Passing labels_keys as a string (not a list) raises TypeError."""
    with pytest.raises(TypeError, match="must be a list"):
        iteratively_map(
            small_adata_query.copy(),
            small_adata_ref.copy(),
            output_dir="/dev/null",
            labels_keys="class",
        )


def test_missing_labels_key_in_ref(small_adata_query, small_adata_ref):
    """A labels_key absent from ref.obs raises KeyError."""
    with pytest.raises(KeyError):
        iteratively_map(
            small_adata_query.copy(),
            small_adata_ref.copy(),
            output_dir="/dev/null",
            labels_keys=["nonexistent_column"],
        )


# ---------------------------------------------------------------------------
# Gene / var_names overlap checks
# ---------------------------------------------------------------------------

def test_no_overlapping_genes(small_adata_query, small_adata_ref):
    """Completely disjoint var_names (no overlap at all) raises IndexError."""
    query = small_adata_query.copy()
    query.var_names = [f"xyz_{i}" for i in range(query.n_vars)]
    with pytest.raises(IndexError, match="no overlapping var_names"):
        iteratively_map(query, small_adata_ref.copy(), **_BASE_KWARGS)


# ---------------------------------------------------------------------------
# Count-matrix integrity checks
# ---------------------------------------------------------------------------

def test_non_integer_x_query(small_adata_query, small_adata_ref):
    """Float (non-integer) values in query.X raise TypeError."""
    query = small_adata_query.copy()
    rng = np.random.default_rng(7)
    # Uniform(0,1) values are never integer-valued
    query.X = sp.csr_matrix(
        rng.uniform(0.1, 0.9, size=(query.n_obs, query.n_vars)).astype(np.float64)
    )
    with pytest.raises(TypeError, match="non-integer values"):
        iteratively_map(query, small_adata_ref.copy(), **_BASE_KWARGS)


def test_non_integer_x_ref(small_adata_query, small_adata_ref):
    """Float (non-integer) values in ref.X raise TypeError."""
    ref = small_adata_ref.copy()
    rng = np.random.default_rng(8)
    ref.X = sp.csr_matrix(
        rng.uniform(0.1, 0.9, size=(ref.n_obs, ref.n_vars)).astype(np.float64)
    )
    with pytest.raises(TypeError, match="non-integer values"):
        iteratively_map(small_adata_query.copy(), ref, **_BASE_KWARGS)


def test_empty_x_query(small_adata_query, small_adata_ref):
    """All-zero sparse query.X (no nonzero values) raises ValueError."""
    query = small_adata_query.copy()
    query.X = sp.csr_matrix((query.n_obs, query.n_vars), dtype=np.float32)
    with pytest.raises(ValueError, match="no non-zero values"):
        iteratively_map(query, small_adata_ref.copy(), **_BASE_KWARGS)


# ---------------------------------------------------------------------------
# Layer and batch_key checks
# ---------------------------------------------------------------------------

def test_missing_layer(small_adata_query, small_adata_ref):
    """Specifying a layer that doesn't exist in both adatas raises KeyError."""
    with pytest.raises(KeyError, match="Layer"):
        iteratively_map(
            small_adata_query.copy(),
            small_adata_ref.copy(),
            output_dir="/dev/null",
            labels_keys=["class"],
            layer="raw_counts",   # not stored in either fixture
        )


def test_missing_batch_key(small_adata_query, small_adata_ref):
    """A batch_key column absent from obs raises KeyError."""
    with pytest.raises(KeyError, match="[Bb]atch"):
        iteratively_map(
            small_adata_query.copy(),
            small_adata_ref.copy(),
            output_dir="/dev/null",
            labels_keys=["class"],
            batch_key="donor_id",  # not in either fixture
        )
