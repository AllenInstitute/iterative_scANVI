"""GPU tests for run_scANVI and query_scANVI on paul15 data.

These functions have no existing dedicated tests; this file fills that gap.
A module-scoped fixture trains scVI + scANVI once and saves the model to disk
so that both ``run_scANVI`` and ``query_scANVI`` can be tested without
redundant training.
"""
import pytest

from iterative_scANVI.mapping import run_scVI, run_scANVI, query_scANVI

pytestmark = pytest.mark.gpu

# ---------------------------------------------------------------------------
# Shared kwargs
# ---------------------------------------------------------------------------
_SCVI_KWARGS = dict(
    layer=None,
    batch_key="batch",
    categorical_covariate_keys=None,
    continuous_covariate_keys=None,
    max_epochs_scVI=5,   # keep fast; correctness, not convergence, is tested
    scVI_model_args={"n_layers": 1, "n_latent": 10},
)

_SCANVI_KWARGS = dict(
    layer=None,
    batch_key="batch",
    categorical_covariate_keys=None,
    continuous_covariate_keys=None,
    labels_key="cell_type",
    max_epochs_scANVI=5,
    scANVI_model_args={"n_layers": 1},
)


# ---------------------------------------------------------------------------
# Module-scoped fixture: train once, reuse across tests in this module
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def trained_scanvi_artifacts(paul15_ref, tmp_path_factory):
    """Train scVI → scANVI on paul15 reference; save scANVI model to disk.

    Returns a dict with:
    - ``model_dir``: path to saved scANVI model directory (str)
    - ``probs``: probabilities DataFrame returned by run_scANVI
    - ``n_obs``: paul15_ref.n_obs (for shape checks)
    """
    model_dir = str(tmp_path_factory.mktemp("paul15_scanvi"))
    adata = paul15_ref.copy()

    scvi_model = run_scVI(adata, **_SCVI_KWARGS)
    label_model, probs = run_scANVI(adata, model=scvi_model, **_SCANVI_KWARGS)
    label_model.save(model_dir, overwrite=True)

    return {"model_dir": model_dir, "probs": probs, "n_obs": paul15_ref.n_obs}


# ---------------------------------------------------------------------------
# run_scANVI tests
# ---------------------------------------------------------------------------

def test_run_scANVI_returns_probs_dataframe(trained_scanvi_artifacts):
    """run_scANVI returns a DataFrame with one row per cell in the input."""
    probs = trained_scanvi_artifacts["probs"]
    n_obs = trained_scanvi_artifacts["n_obs"]

    assert probs.shape[0] == n_obs, (
        f"Expected {n_obs} rows in probs, got {probs.shape[0]}"
    )


def test_run_scANVI_predicted_column_present(trained_scanvi_artifacts):
    """Probabilities DataFrame contains the '<labels_key>_scANVI' column."""
    probs = trained_scanvi_artifacts["probs"]
    assert "cell_type_scANVI" in probs.columns, (
        f"'cell_type_scANVI' missing; columns: {probs.columns.tolist()}"
    )


def test_run_scANVI_confidence_column_present(trained_scanvi_artifacts):
    """Probabilities DataFrame contains the '<labels_key>_conf_scANVI' column."""
    probs = trained_scanvi_artifacts["probs"]
    assert "cell_type_conf_scANVI" in probs.columns


def test_run_scANVI_confidence_in_unit_interval(trained_scanvi_artifacts):
    """All confidence scores are in [0, 1]."""
    conf = trained_scanvi_artifacts["probs"]["cell_type_conf_scANVI"].dropna()
    assert (conf >= 0).all() and (conf <= 1).all(), (
        f"Confidence out of [0,1]: min={conf.min():.4f} max={conf.max():.4f}"
    )


def test_run_scANVI_no_null_predictions(trained_scanvi_artifacts):
    """No cell has a null predicted label."""
    probs = trained_scanvi_artifacts["probs"]
    nulls = probs["cell_type_scANVI"].isna().sum()
    assert nulls == 0, f"{nulls} null predictions found"


# ---------------------------------------------------------------------------
# query_scANVI tests
# ---------------------------------------------------------------------------

def test_query_scANVI_runs_and_returns_probs(paul15_query, trained_scanvi_artifacts):
    """query_scANVI loads a saved model and returns predictions for query cells."""
    model_dir = trained_scanvi_artifacts["model_dir"]

    _, probs = query_scANVI(paul15_query.copy(), model_dir=model_dir, **_SCANVI_KWARGS)

    assert probs.shape[0] == paul15_query.n_obs, (
        f"Expected {paul15_query.n_obs} query predictions, got {probs.shape[0]}"
    )
    assert "cell_type_scANVI" in probs.columns


def test_query_scANVI_predictions_from_ref_categories(paul15_ref, paul15_query, trained_scanvi_artifacts):
    """Predicted labels are drawn from the reference category set."""
    model_dir = trained_scanvi_artifacts["model_dir"]
    _, probs = query_scANVI(paul15_query.copy(), model_dir=model_dir, **_SCANVI_KWARGS)

    ref_cats = set(paul15_ref.obs["cell_type"].cat.categories.tolist())
    predicted = set(probs["cell_type_scANVI"].dropna().unique())

    unexpected = predicted - ref_cats
    assert not unexpected, f"Unexpected predicted labels: {unexpected}"
