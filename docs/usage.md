# Usage

## Overview

`iterative_scANVI` trains a pair of scVI + scANVI models for **each level** of a
cell-type label hierarchy (e.g. class → subclass → cluster). At every level,
cells are first subsetted by their parent-level prediction, ensuring that the
model for each child level only sees the relevant slice of the data.

All primary interaction is through
{func}`iterative_scANVI.mapping.iteratively_map`.

---

## Minimal example

```python
import anndata as ad
import iterative_scANVI.mapping as isc_mapping

# Load your data
adata_query = ad.read_h5ad("query.h5ad")   # cells with unknown labels
adata_ref   = ad.read_h5ad("reference.h5ad")  # cells with known labels

# Run iterative mapping
isc_mapping.iteratively_map(
    adata_query,
    adata_ref,
    labels_keys=["class", "subclass", "cluster"],
    output_dir="scANVI_output",
)
```

Results are written to `scANVI_output/iterative_scANVI_results.<date>.csv`.

---

## Choosing label hierarchy levels

`labels_keys` must be an ordered list of columns present in
`adata_ref.obs`. The order should go from **coarsest** to **finest**
resolution:

```python
labels_keys=["class", "subclass", "cluster"]  # coarse → fine
```

---

## Specifying batch and covariate keys

Pass batch and covariate information to scVI/scANVI to correct for technical
variation:

```python
isc_mapping.iteratively_map(
    adata_query,
    adata_ref,
    labels_keys=["class", "subclass", "cluster"],
    output_dir="scANVI_output",
    batch_key="donor_name",
    categorical_covariate_keys=["sex", "brain_region"],
    continuous_covariate_keys=["n_genes"],
)
```

---

## Gene selection

By default the model selects genes using a combination of:

- **Highly variable genes** (`use_hvg=True`, `n_top_genes=2000`)
- **Differentially expressed genes** (`use_de=True`, `n_ref_genes=500`)

You can supply your own gene list instead:

```python
my_genes = ["GeneA", "GeneB", ...]  # same list for every level
# or a list of lists / dicts, one per label level

isc_mapping.iteratively_map(
    adata_query,
    adata_ref,
    labels_keys=["class", "subclass"],
    output_dir="scANVI_output",
    user_genes=[my_genes_class_level, my_genes_subclass_level],
)
```

---

## Per-level parameter tuning

Any parameter that accepts a scalar also accepts a **list** whose length
matches `labels_keys`:

```python
isc_mapping.iteratively_map(
    adata_query,
    adata_ref,
    labels_keys=["class", "subclass", "cluster"],
    output_dir="scANVI_output",
    n_top_genes=[5000, 2000, 2000],       # more HVGs at class level
    max_epochs_scVI=[400, 200, 200],
)
```

---

## Saving AnnData with UMAP projections

After running `iteratively_map`, use
{func}`iterative_scANVI.mapping.save_anndata` to create per-cell-type h5ad
files with UMAP coordinates derived from the scANVI latent space:

```python
isc_mapping.save_anndata(
    adata_query=adata_query,
    adata_ref=adata_ref,
    split_key="subclass_scANVI",
    groupby="cluster",
    output_dir="scANVI_output",
    date="2024-01-15",            # datestamp from the results CSV filename
    model_args={"n_top_genes": 5000},
)
```

---

## Output files

| Path | Description |
|---|---|
| `output_dir/iterative_scANVI_results.<date>.csv` | Per-cell predictions and per-class probabilities |
| `output_dir/scVI_models/<hash>/` | Saved scVI model directory |
| `output_dir/scANVI_models/<hash>/` | Saved scANVI model directory |
| `output_dir/objects/<type>_scANVI.<date>.h5ad` | AnnData with UMAP (from `save_anndata`) |

### Results CSV columns

| Column | Description |
|---|---|
| `<Label>_stash` | Original label before any correction |
| `<Label>` | Label coerced to `Unknown` where prediction disagreed with ground truth |
| `<Label>_scANVI` | Predicted cell type at this hierarchy level |
| `<Label>_conf_scANVI` | Confidence of prediction (probability of winning class) |
| `<CellType>` | Per-class probability columns for every cell type at this level |

---

## Tips

- Raw integer counts must be in `adata.X` (or a layer specified with
  `layer=`). Normalized data will raise an error.
- Models are **cached**: re-running `iteratively_map` with the same
  parameters re-uses existing models in `output_dir`.
- Set `run_inference=True` to force re-prediction even when models exist.
