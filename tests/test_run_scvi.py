"""GPU tests: scVI model training on real paul15 data."""
import pytest
from iterative_scANVI.mapping import run_scVI

pytestmark = pytest.mark.gpu

_SCVI_KWARGS = dict(
    layer=None,
    batch_key="batch",
    categorical_covariate_keys=None,
    continuous_covariate_keys=None,
    max_epochs_scVI=5,  # keep fast; correctness, not convergence, is tested
    scVI_model_args={"n_layers": 1, "n_latent": 10},
)


def test_run_scVI_trains(paul15_ref):
    """run_scVI completes and returns a model with a usable latent space."""
    model = run_scVI(paul15_ref.copy(), **_SCVI_KWARGS)
    latent = model.get_latent_representation()
    assert latent.shape == (paul15_ref.n_obs, _SCVI_KWARGS["scVI_model_args"]["n_latent"])
    assert latent.dtype.kind == "f"
