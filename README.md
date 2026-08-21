# iterative_scANVI

![Coverage](coverage.svg)

A wrapper for mapping single-cell RNA-seq data to a reference taxonomy using scVI and scANVI iteratively.

## Requirements

- Python ≥ 3.11
- CUDA 11.8+ and compatible GPU drivers

## Installation

`torch` is an explicit dependency, but pip resolves to the **CPU-only**
PyTorch wheel by default on Linux. Pass the PyTorch CUDA index via
`--extra-index-url` so pip picks up the right build — this makes
installation a single command:

```bash
# Adjust the cu* tag to match your driver (cu118, cu121, cu124, …)
pip install --extra-index-url https://download.pytorch.org/whl/cu118 \
    git+https://github.com/AllenInstitute/iterative_scANVI.git
```

For development (includes test dependencies):

```bash
git clone https://github.com/AllenInstitute/iterative_scANVI.git
cd iterative_scANVI
pip install --extra-index-url https://download.pytorch.org/whl/cu118 -e ".[dev]"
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
