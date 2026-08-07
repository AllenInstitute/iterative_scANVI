# iterative_scANVI

A wrapper for mapping single-cell RNA-seq data to a reference taxonomy using scVI and scANVI iteratively.

## Requirements

- Python ≥ 3.11
- CUDA 11.8+ and compatible GPU drivers
- PyTorch with CUDA support — see the [PyTorch install guide](https://pytorch.org/get-started/locally/)
- JAX with CUDA support — see the [JAX install guide](https://jax.readthedocs.io/en/latest/installation.html)

Install PyTorch and JAX with CUDA **before** installing this package so pip picks up the right CUDA-enabled wheels.

## Installation

```bash
pip install git+https://github.com/AllenInstitute/iterative_scANVI.git
```

For development (includes test dependencies):

```bash
git clone https://github.com/AllenInstitute/iterative_scANVI.git
cd iterative_scANVI
pip install -e ".[dev]"
```

## Usage

```python
import os
import scanpy as sc
from iterative_scANVI import mapping as isc_mapping

adata_ref = sc.read_h5ad("reference_adata.h5ad")
adata_query = sc.read_h5ad("query_adata.h5ad")

iterative_scANVI_kwargs = {
    "batch_key": "source",
    "categorical_covariate_keys": ["donor_name"],
}

isc_mapping.iteratively_map(
    adata_query,
    adata_ref,
    labels_keys=["class", "subclass", "cluster"],
    output_dir=os.path.join("scANVI_output"),
    **iterative_scANVI_kwargs
)
```

## Testing

```bash
pytest                   # runs non-GPU tests
pytest -m gpu            # runs GPU tests (requires CUDA)
pytest -m gpu --no-header -rN  # compact output
```
