# Installation

## Requirements

- Python ≥ 3.9
- A CUDA-capable GPU is strongly recommended for training scVI/scANVI models.

## Installing from GitHub

```bash
pip install git+https://github.com/AllenInstitute/iterative_scANVI.git
```

## Installing for development

```bash
git clone https://github.com/AllenInstitute/iterative_scANVI.git
cd iterative_scANVI
pip install -e ".[dev]"
```

## PyTorch and CUDA

`iterative_scANVI` relies on [scvi-tools](https://scvi-tools.org), which in
turn requires [PyTorch](https://pytorch.org). The default `pip install` pulls
in a CPU-only PyTorch wheel.  To enable GPU acceleration, install the CUDA
wheel *before* installing `iterative_scANVI`:

```bash
# Example for CUDA 12.1 — adjust the index URL for your CUDA version
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install git+https://github.com/AllenInstitute/iterative_scANVI.git
```

See the [PyTorch installation guide](https://pytorch.org/get-started/locally/)
for the correct index URL for your system.

## Optional: RAPIDS single-cell (GPU acceleration for UMAP / neighbors)

If `rapids_singlecell` is available, `iterative_scANVI` uses it automatically
for neighbour computation and UMAP projection, falling back to scanpy
otherwise.  Install it separately following the
[RAPIDS single-cell docs](https://rapids-singlecell.readthedocs.io).

## Verifying the installation

```bash
python -c "import iterative_scANVI; print('OK')"
```

To run the test suite:

```bash
# CPU tests only (no GPU required)
pytest tests/ -m "not gpu"

# All tests including GPU smoke tests
pytest tests/
```
