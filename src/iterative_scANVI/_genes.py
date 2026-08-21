import random
import warnings
import numpy as np
import pandas as pd
import scanpy as sc
from joblib import parallel_backend


def get_model_genes(adata_ref, **kwargs):
    '''Creates a list of genes that are either highly variable or differentially
    expressed in the given labels. Called from iteratively_map.

    Input arguments:
    adata_ref: (AnnData) object with reference labels
    **kwargs: (dict) Passed to several functions, details below:

        layer: (None or str, default None) None if unnormalized counts are in
            AnnData.X, else a str where they are stored in AnnData.layers

        use_hvg: (bool, default True) Whether to calculate and include highly
            variable genes from the reference dataset

        use_de: (bool, default True) Whether to calculate and include
            differentially expressed genes from the reference dataset

        n_top_genes: (int or list, default 2000) Number of highly variable
            genes to pass in each iteration. Not used if use_hvg == False

        n_downsample_ref: (int or list, default 1000) Number of cells to
            downsample reference groups to when calculating DE genes

        n_ref_genes: (int or list, default 500) Number of DE genes per group
            to include from the reference dataset

    Returns:
    numpy array of unique gene names.
    '''
    layer = kwargs["layer"]
    groupby = kwargs["groupby"]
    use_hvg = kwargs["use_hvg"]
    use_de = kwargs["use_de"]
    n_top_genes = kwargs["n_top_genes"]
    n_downsample_ref = kwargs["n_downsample_ref"]
    min_ref_cells = kwargs["min_ref_cells"]
    n_ref_genes = kwargs["n_ref_genes"]
    # user_genes is passed via kwargs for interface consistency but handled
    # upstream in iteratively_map — get_model_genes is only called when it is None
    _ = kwargs["user_genes"]

    markers = []

    if "log1p" not in adata_ref.uns_keys():
        if layer is None:
            adata_ref.layers["log_normalized"] = adata_ref.X.copy()
        else:
            adata_ref.layers["log_normalized"] = adata_ref.layers[layer].copy()

        with parallel_backend('threading', n_jobs=-1):
            sc.pp.normalize_total(adata_ref, target_sum=1e4, layer="log_normalized")
            sc.pp.log1p(adata_ref, layer="log_normalized")

    if use_hvg:
        try:
            sc.pp.highly_variable_genes(
                adata_ref, flavor="seurat_v3", n_top_genes=n_top_genes, layer=layer
            )
        except:
            sc.pp.highly_variable_genes(
                adata_ref, min_mean=1, min_disp=0.5, max_mean=np.inf, layer="log_normalized"
            )
        markers = adata_ref.var[adata_ref.var.highly_variable == True].index.to_list()

    if use_de:
        if np.setdiff1d(adata_ref.obs[groupby].cat.categories, "Unknown").shape[0] > 1:

            ref_counts = adata_ref.obs[groupby].value_counts()
            adata_ref = adata_ref[
                ~adata_ref.obs[groupby].isin(ref_counts[ref_counts < min_ref_cells].index)
            ]

            cells = []
            for i in adata_ref.obs[groupby].cat.categories:
                tmp_cells = adata_ref[adata_ref.obs[groupby] == i].obs_names.to_list()
                if len(tmp_cells) > n_downsample_ref:
                    cells = cells + random.sample(tmp_cells, k=n_downsample_ref)
                else:
                    cells.extend(tmp_cells)

            adata_ref = adata_ref[cells]

            sc.tl.rank_genes_groups(
                adata_ref, method="wilcoxon", tie_correct=True,
                groupby=groupby, pts=True, layer="log_normalized"
            )

            result = adata_ref.uns['rank_genes_groups']
            groups = result['names'].dtype.names
            marker_genes = {
                group: pd.DataFrame(
                    {key: result[key][group] for key in ['names', 'pvals_adj', 'logfoldchanges']}
                )
                for group in groups
            }

            for group in groups:
                marker_genes[group]['pts'] = result['pts'][group][result['names'][group]].to_list()
                marker_genes[group]['pts_rest'] = result['pts_rest'][group][result['names'][group]].to_list()
                marker_genes[group].index = marker_genes[group].names
                marker_genes[group] = marker_genes[group].drop(columns=['names'])
                tmp_genes = marker_genes[group].copy()
                tmp_genes = tmp_genes[tmp_genes.pvals_adj < 0.05]
                tmp_genes = tmp_genes.sort_values(by="logfoldchanges", axis=0, ascending=False)
                markers.extend(tmp_genes.head(n_ref_genes).index.to_list())
        else:
            warnings.warn(
                groupby + " contains only one label. "
                "Differentially expressed genes were NOT included in the model"
            )

    return np.unique(markers)
