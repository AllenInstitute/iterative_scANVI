"""GPU integration smoke test: iteratively_map end-to-end on paul15 data."""
import os
import pytest
from iterative_scANVI.mapping import iteratively_map

pytestmark = pytest.mark.gpu


def test_iteratively_map_smoke(paul15_ref, paul15_query, tmp_path):
    """iteratively_map runs to completion and writes a results CSV."""
    iteratively_map(
        paul15_query.copy(),
        paul15_ref.copy(),
        labels_keys=["cell_type"],
        output_dir=str(tmp_path),
        batch_key="batch",
        max_epochs_scVI=5,    # fast; not testing convergence
        max_epochs_scANVI=5,
        scVI_model_args={"n_layers": 1, "n_latent": 10},
        scANVI_model_args={"n_layers": 1},
        plot_confusion=False,
        plot_latent_space=False,
    )

    # A results CSV should have been written
    csvs = [f for f in os.listdir(tmp_path) if f.startswith("iterative_scANVI_results")]
    assert len(csvs) == 1, f"Expected 1 results CSV, found: {csvs}"
