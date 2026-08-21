# iterative_scANVI

A Python package for mapping single-cell RNA-seq data to a reference taxonomy
using scVI and scANVI **iteratively across label hierarchies**
(e.g. class → subclass → cluster).

The approach trains an scVI embedding followed by an scANVI semi-supervised
classifier at each level of a user-defined label hierarchy, subsetting cells
by the predicted parent label before fitting the child-level model. This
mirrors the hierarchical structure of cell-type taxonomies used by the
Allen Institute and others.

```{image} https://raw.githubusercontent.com/AllenInstitute/iterative_scANVI/main/docs/_static/overview.png
:alt: iterative_scANVI workflow overview
:class: only-light
:align: center
:width: 80%
```

---

```{toctree}
:maxdepth: 2
:caption: Contents

installation
usage
api
```

## Quick start

```python
import iterative_scANVI.mapping as isc_mapping

isc_mapping.iteratively_map(
    adata_query,
    adata_ref,
    labels_keys=["class", "subclass", "cluster"],
    output_dir="scANVI_output",
)
```

## Citation

If you use *iterative_scANVI* in your research, please cite the underlying
models:

> Xu *et al.* (2021). Probabilistic harmonization and annotation of
> single-cell transcriptomics data with deep generative models.
> *Molecular Systems Biology*, 17(1), e9620.
> <https://doi.org/10.15252/msb.20209620>

## Links

- **Source code:** <https://github.com/AllenInstitute/iterative_scANVI>
- **Issue tracker:** <https://github.com/AllenInstitute/iterative_scANVI/issues>
- **Allen Institute:** <https://alleninstitute.org>
