"""End-to-end smoke test for iteratively_map using scvi synthetic IID data.

Uses ``scvi.data.synthetic_iid()`` — an in-memory dataset generated without
any network access.  Model training is kept minimal (2 epochs, tiny
architecture) to finish quickly on a GPU node.

All tests in this module require a CUDA GPU; they are skipped automatically
on CPU-only machines.  The ``_brisc_neighbors_embed`` path is skipped by
setting ``plot_latent_space=False``.
"""
import os
import pathlib

import numpy as np
import pandas as pd
import pytest

try:
    import torch
    _HAS_GPU = torch.cuda.is_available()
except ImportError:
    _HAS_GPU = False

pytestmark = pytest.mark.skipif(not _HAS_GPU, reason="requires CUDA GPU")

from iterative_scANVI.mapping import iteratively_map

# ---------------------------------------------------------------------------
# Shared kwargs: tiny model, no plotting, no brisc embedding
# ---------------------------------------------------------------------------
_CPU_KWARGS = dict(
    batch_key="batch",
    max_epochs_scVI=2,
    max_epochs_scANVI=2,
    scVI_model_args={"n_layers": 1, "n_latent": 5},
    scANVI_model_args={"n_layers": 1},
    use_hvg=True,
    use_de=False,       # DE (Wilcoxon) is slow; HVG-only suffices for smoke test
    n_top_genes=50,
    plot_confusion=False,
    plot_latent_space=False,   # skips _brisc_neighbors_embed entirely
    save_latent_space=False,
)


# ---------------------------------------------------------------------------
# Smoke test: single-level label mapping
# ---------------------------------------------------------------------------

def test_iteratively_map_cpu_single_level(synthetic_iid_ref, synthetic_iid_query, tmp_path):
    """Full pipeline completes on CPU; results CSV written with expected columns."""
    iteratively_map(
        synthetic_iid_query.copy(),
        synthetic_iid_ref.copy(),
        labels_keys=["labels"],
        output_dir=str(tmp_path),
        **_CPU_KWARGS,
    )

    # --- Output CSV exists ---
    csvs = [f for f in os.listdir(tmp_path) if f.startswith("iterative_scANVI_results")]
    assert len(csvs) == 1, f"Expected 1 results CSV, found: {csvs}"

    results = pd.read_csv(tmp_path / csvs[0], index_col=0)

    # --- Expected columns present ---
    assert "labels_scANVI" in results.columns, "Predicted label column missing"
    assert "labels_conf_scANVI" in results.columns, "Confidence column missing"
    assert "labels_stash" in results.columns, "Stash column missing"

    # --- Every cell (ref and query) has a prediction ---
    assert results["labels_scANVI"].notna().all(), "Some cells have no prediction"

    # --- Query cells (labels_stash == "Unknown") all received a label ---
    # ref cells have known labels; query cells had "Unknown" going in
    query_rows = results[results["labels_stash"] == "Unknown"]
    assert len(query_rows) > 0, "No query cells found in results (labels_stash == 'Unknown')"
    assert query_rows["labels_scANVI"].notna().all(), "Some query cells have no prediction"

    # --- Predictions are drawn from known reference categories ---
    ref_cats = set(synthetic_iid_ref.obs["labels"].cat.categories.tolist())
    predicted = set(results["labels_scANVI"].dropna().unique())
    assert predicted.issubset(ref_cats), f"Unexpected prediction values: {predicted - ref_cats}"

    # --- Confidence scores are in [0, 1] ---
    conf = results["labels_conf_scANVI"].dropna()
    assert (conf >= 0).all() and (conf <= 1).all(), "Confidence scores out of [0, 1]"


# ---------------------------------------------------------------------------
# Smoke test: model caching — second call loads from disk, no re-training
# ---------------------------------------------------------------------------

def test_iteratively_map_cpu_cached(synthetic_iid_ref, synthetic_iid_query, tmp_path):
    """Second run with same kwargs loads cached models (no re-training)."""
    shared_kwargs = dict(
        labels_keys=["labels"],
        output_dir=str(tmp_path),
        **_CPU_KWARGS,
    )

    # First run — trains and saves models
    iteratively_map(synthetic_iid_query.copy(), synthetic_iid_ref.copy(), **shared_kwargs)

    # Count model dirs before second run
    scvi_models_before = len(list((tmp_path / "scVI_models").iterdir()))
    scanvi_models_before = len(list((tmp_path / "scANVI_models").iterdir()))

    # Second run — should load from cache, not create new model dirs
    iteratively_map(synthetic_iid_query.copy(), synthetic_iid_ref.copy(), **shared_kwargs)

    scvi_models_after = len(list((tmp_path / "scVI_models").iterdir()))
    scanvi_models_after = len(list((tmp_path / "scANVI_models").iterdir()))

    assert scvi_models_after == scvi_models_before, "New scVI model dir written on second run"
    assert scanvi_models_after == scanvi_models_before, "New scANVI model dir written on second run"


# ---------------------------------------------------------------------------
# Smoke test: partial-gene-overlap between query and ref is handled gracefully
# ---------------------------------------------------------------------------

def test_iteratively_map_partial_gene_overlap(synthetic_iid_ref, synthetic_iid_query, tmp_path):
    """Query missing some ref genes triggers the overlap-subsetting warning, not an error."""
    query = synthetic_iid_query.copy()
    # Drop every other gene from the query (50-gene overlap with 100-gene ref)
    query = query[:, query.var_names[::2]].copy()

    # Should warn and subset to common genes, not raise
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        iteratively_map(
            query,
            synthetic_iid_ref.copy(),
            labels_keys=["labels"],
            output_dir=str(tmp_path),
            **_CPU_KWARGS,
        )
    overlap_warnings = [x for x in w if "common var_names" in str(x.message)]
    assert len(overlap_warnings) > 0, "Expected a warning about partial gene overlap"
