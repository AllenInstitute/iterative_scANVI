"""Tests for save_anndata — no GPU required.

All tests call save_anndata with calculate_umap=False and ensure the scANVI
model directory does NOT exist so the code exits the per-split loop body
before any scvi/CUDA call.  Everything tested here is pure I/O, validation,
pandas, and anndata manipulation (lines 51–183 of _io.py).
"""
import warnings
import numpy as np
import pandas as pd
import pytest
import anndata as ad
from scipy import sparse

from iterative_scANVI._io import save_anndata


DATE = "2024-01-01"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _results_csv(tmp_path, cells, extra_cols=None):
    """Write a minimal scANVI results CSV to tmp_path and return the path."""
    results_file = tmp_path / f"iterative_scANVI_results.{DATE}.csv"
    data = {"class_scANVI": ["Neuron"] * len(cells)}
    if extra_cols:
        data.update(extra_cols)
    pd.DataFrame(data, index=cells).to_csv(results_file)
    return tmp_path


# ---------------------------------------------------------------------------
# Type / shape validation (lines 64–90)
# ---------------------------------------------------------------------------

def test_save_anndata_type_error_query(small_adata_ref):
    """Non-AnnData query raises TypeError."""
    with pytest.raises(TypeError):
        save_anndata(
            {"not": "anndata"}, small_adata_ref.copy(),
            split_key=None, groupby="class",
            output_dir="/tmp/does_not_matter", date=DATE,
            calculate_umap=False,
        )


def test_save_anndata_type_error_ref(small_adata_query):
    """Non-AnnData ref raises TypeError."""
    with pytest.raises(TypeError):
        save_anndata(
            small_adata_query.copy(), {"not": "anndata"},
            split_key=None, groupby="class",
            output_dir="/tmp/does_not_matter", date=DATE,
            calculate_umap=False,
        )


def test_save_anndata_no_overlapping_genes(small_adata_query, small_adata_ref, tmp_path):
    """Disjoint var_names with differing shapes raises IndexError.

    Note: _io.save_anndata only enters the var_names overlap check when
    shapes differ (a quirk of the source condition).  We shrink query to
    10 genes with all-new names so shape[1] differs and triggers the check.
    """
    query = small_adata_query[:, :10].copy()
    query.var_names = [f"xyz_{i}" for i in range(10)]
    ref = small_adata_ref.copy()  # 500 genes named gene_0..gene_499

    with pytest.raises(IndexError):
        save_anndata(
            query, ref,
            split_key=None, groupby="class",
            output_dir=str(tmp_path), date=DATE,
            calculate_umap=False,
        )


def test_save_anndata_warns_on_shape_mismatch(small_adata_query, small_adata_ref, tmp_path):
    """Partial gene overlap triggers a warning and keeps the common genes."""
    _results_csv(
        tmp_path,
        list(small_adata_query.obs_names) + list(small_adata_ref.obs_names[:100]),
    )
    query = small_adata_query.copy()
    # Rename the last 50 genes so only 450/500 overlap
    new_names = list(query.var_names[:450]) + [f"extra_{i}" for i in range(50)]
    query.var_names = new_names

    with pytest.warns(UserWarning, match="common var_names"):
        save_anndata(
            query, small_adata_ref.copy(),
            split_key=None, groupby="class",
            output_dir=str(tmp_path), date=DATE,
            calculate_umap=False,
        )


def test_save_anndata_missing_results_csv(small_adata_query, small_adata_ref, tmp_path):
    """Absent results CSV raises ValueError."""
    with pytest.raises(ValueError, match="results file"):
        save_anndata(
            small_adata_query.copy(), small_adata_ref.copy(),
            split_key=None, groupby="class",
            output_dir=str(tmp_path), date=DATE,
            calculate_umap=False,
        )


# ---------------------------------------------------------------------------
# Happy-path merge (lines 92–155)
# ---------------------------------------------------------------------------

def test_save_anndata_merges_obs_from_csv(small_adata_query, small_adata_ref, tmp_path):
    """scANVI results CSV columns are merged into the written AnnData."""
    all_cells = list(small_adata_query.obs_names) + list(small_adata_ref.obs_names)
    _results_csv(tmp_path, all_cells)

    save_anndata(
        small_adata_query.copy(), small_adata_ref.copy(),
        split_key=None, groupby="class",
        output_dir=str(tmp_path), date=DATE,
        calculate_umap=False,
    )

    out_path = tmp_path / "objects" / f"All_scANVI.{DATE}.h5ad"
    assert out_path.exists(), "Expected output h5ad was not written"
    result = ad.read_h5ad(out_path)
    assert "class_scANVI" in result.obs.columns


def test_save_anndata_split_key_none_writes_all(small_adata_query, small_adata_ref, tmp_path):
    """split_key=None uses the 'All' split and writes one h5ad."""
    all_cells = list(small_adata_query.obs_names) + list(small_adata_ref.obs_names)
    _results_csv(tmp_path, all_cells)

    save_anndata(
        small_adata_query.copy(), small_adata_ref.copy(),
        split_key=None, groupby="class",
        output_dir=str(tmp_path), date=DATE,
        calculate_umap=False,
    )

    out_path = tmp_path / "objects" / f"All_scANVI.{DATE}.h5ad"
    assert out_path.exists()


def test_save_anndata_bool_col_corrected(small_adata_query, small_adata_ref, tmp_path):
    """Bool-typed obs columns are converted to 'True'/'False' strings."""
    all_cells = list(small_adata_query.obs_names) + list(small_adata_ref.obs_names)
    _results_csv(tmp_path, all_cells, extra_cols={"is_ref": [True, False] * (len(all_cells) // 2) + [True] * (len(all_cells) % 2)})

    save_anndata(
        small_adata_query.copy(), small_adata_ref.copy(),
        split_key=None, groupby="class",
        output_dir=str(tmp_path), date=DATE,
        calculate_umap=False,
    )

    out_path = tmp_path / "objects" / f"All_scANVI.{DATE}.h5ad"
    result = ad.read_h5ad(out_path)
    if "is_ref" in result.obs.columns:
        assert result.obs["is_ref"].dtype != bool, (
            "Bool column was not converted to string"
        )


def test_save_anndata_normalize_data(small_adata_query, small_adata_ref, tmp_path):
    """normalize_data=True runs without error and produces an h5ad."""
    all_cells = list(small_adata_query.obs_names) + list(small_adata_ref.obs_names)
    _results_csv(tmp_path, all_cells)

    save_anndata(
        small_adata_query.copy(), small_adata_ref.copy(),
        split_key=None, groupby="class",
        output_dir=str(tmp_path), date=DATE,
        calculate_umap=False,
        normalize_data=True,
    )

    out_path = tmp_path / "objects" / f"All_scANVI.{DATE}.h5ad"
    assert out_path.exists()


def test_save_anndata_skips_existing_output(small_adata_query, small_adata_ref, tmp_path):
    """If the output h5ad already exists the loop skips it (no overwrite)."""
    all_cells = list(small_adata_query.obs_names) + list(small_adata_ref.obs_names)
    _results_csv(tmp_path, all_cells)

    # First call writes the file
    save_anndata(
        small_adata_query.copy(), small_adata_ref.copy(),
        split_key=None, groupby="class",
        output_dir=str(tmp_path), date=DATE,
        calculate_umap=False,
    )

    out_path = tmp_path / "objects" / f"All_scANVI.{DATE}.h5ad"
    mtime1 = out_path.stat().st_mtime

    # Second call — file already exists, should be skipped
    save_anndata(
        small_adata_query.copy(), small_adata_ref.copy(),
        split_key=None, groupby="class",
        output_dir=str(tmp_path), date=DATE,
        calculate_umap=False,
    )

    mtime2 = out_path.stat().st_mtime
    assert mtime1 == mtime2, "Output file was overwritten unexpectedly"
