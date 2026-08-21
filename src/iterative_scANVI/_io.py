import os
import warnings
import scvi
import numpy as np
import pandas as pd
import anndata as ad
import scanpy as sc
from scipy import sparse as sp_sparse
from joblib import parallel_backend

from ._embed import _brisc_neighbors_embed
from ._models import get_model_names, _DEFAULT_MODEL_KWARGS


def save_anndata(
    adata_query, adata_ref, split_key, groupby, output_dir, date,
    diagnostic_plots=None, model_args={}, **kwargs
):
    '''Writes AnnData objects to disk with scANVI results and UMAP projections
    based on the scANVI latent representation.

    Input arguments:
    adata_query: (AnnData) Object with unknown cells
    adata_ref: (AnnData) Object with reference labels
    split_key: (str) scANVI metadata value to iteratively subset and split on
        (e.g. "subclass_scANVI")
    groupby: (str) Label predicted within the split_key
        (e.g. "cluster" if split_key is "subclass_scANVI")
    output_dir: (str) Location to write AnnData objects
    date: (str) Datestamp on the iterative_scANVI results file in output_dir
    model_args: (dict) Changes to made to default model kwargs during training
        (e.g. {"n_top_genes": 5000})
    **kwargs: (dict)
        normalize_data: (bool, default False) Whether to log-normalize AnnData.X
        calculate_umap: (bool, default True) Whether to project cells into 2D

    Writes:
    AnnData objects at output_dir/objects/<split_key value>_scANVI.<date>.h5ad

    Example Usage:
    save_anndata(
        adata=adata,
        adata_ref=adata_ref,
        split_key="subclass_scANVI",
        groupby="cluster",
        output_dir="output_scANVI",
        date="2022-02-14",
        model_args={"n_top_genes": 5000},
    )
    '''
    model_args = {**_DEFAULT_MODEL_KWARGS, **model_args}

    default_kwargs = {
        "normalize_data": False,
        "calculate_umap": True,
    }
    kwargs = {**default_kwargs, **kwargs}

    normalize_data = kwargs["normalize_data"]
    calculate_umap = kwargs["calculate_umap"]

    results_file = "iterative_scANVI_results." + date + ".csv"

    if not isinstance(adata_query, ad.AnnData) or not isinstance(adata_ref, ad.AnnData):
        raise TypeError("One or more of the AnnData objects have an incorrect type,")

    if adata_query.shape[1] != adata_ref.shape[1] or all(adata_query.var_names != adata_ref.var_names) != True:
        common_labels = np.intersect1d(adata_query.var_names, adata_ref.var_names)

        if len(common_labels) == 0:
            raise IndexError(
                "Reference and query AnnData objects have different shapes and no overlapping var_names."
            )

        adata_ref = adata_ref[:, common_labels].copy()
        adata_query = adata_query[:, common_labels].copy()
        warnings.warn(
            "Reference and query AnnData objects have different shapes, using "
            + str(len(common_labels))
            + " common var_names. This may have a deterimental effect on model performance."
        )

    if split_key is not None:
        # Note: the original equality check has a Python operator-precedence quirk;
        # preserved here for behavioral compatibility.
        if split_key in adata_ref.obs.columns == False or split_key in adata_query.obs.columns == False:
            raise KeyError("One or more labels_keys do not exist in the reference AnnData object.")

    if not os.path.exists(os.path.join(output_dir, results_file)):
        raise ValueError("Output directory lacks an iterative scANVI results file.")

    adata = ad.concat([adata_query, adata_ref], join="outer", merge="unique")
    del adata_query

    try:
        scANVI_results = pd.read_csv(os.path.join(output_dir, results_file), index_col=0)
        scANVI_results.index = [str(l) for l in scANVI_results.index]

        if scANVI_results.shape[0] != adata.shape[0]:
            common_cells = np.intersect1d(adata.obs_names, scANVI_results.index)
            adata = adata[common_cells].copy()
            print(
                "WARNING: Mismatch between cells in scANVI results and merged AnnData object, using "
                + str(len(common_cells)) + " common cells. Was this expected?"
            )

        if groupby in adata.obs.columns:
            adata.obs = adata.obs.drop([groupby], axis=1)

        scANVI_results = scANVI_results.loc[:, np.setdiff1d(scANVI_results.columns, adata.obs.columns)]
        adata.obs = pd.concat([adata.obs, scANVI_results.loc[adata.obs_names, :]], axis=1)

    except:
        warnings.warn("WARNING: Error merging scANVI results, saving AnnData without them.")
        pass

    if not os.path.exists(os.path.join(output_dir, "objects")):
        os.makedirs(os.path.join(output_dir, "objects"))

    for j in adata.obs.columns:
        if adata.obs[j].dtype == bool:
            print("Correcting bool for " + j)
            adata.obs[j] = adata.obs[j].astype("object")
            adata.obs[j] = adata.obs[j].replace({True: "True", False: "False"})

    for i in adata.obs.columns[adata.obs.isna().sum(axis=0) > 0]:
        if not any(adata.obs[i].notna()):
            print("Dropping no-value column " + i)
            adata.obs = adata.obs.drop([i], axis=1)
        else:
            replace_with = ""

            if (
                isinstance(adata.obs.loc[adata.obs[i].notna(), i][0], np.float64)
                or isinstance(adata.obs.loc[adata.obs[i].notna(), i][0], np.float32)
            ):
                replace_with = 0.0

            if isinstance(adata.obs[i].dtype, pd.core.dtypes.dtypes.CategoricalDtype):
                adata.obs[i] = adata.obs[i].astype("object")

            print(
                "Replacing NaNs with " + str(replace_with) + " for " + i
                + " with dtype " + str(type(adata.obs.loc[adata.obs[i].notna(), i][0]))
            )
            adata.obs.loc[adata.obs[i].isna(), i] = replace_with

            if isinstance(
                adata.obs.loc[(adata.obs[i].notna()) & (adata.obs[i] != ""), i][0], bool
            ):
                adata.obs[i] = [str(l) for l in adata.obs[i]]

    if split_key is not None:
        if not isinstance(adata.obs[split_key].dtype, pd.core.dtypes.dtypes.CategoricalDtype):
            adata.obs[split_key] = adata.obs[split_key].astype("category")

        if len(adata.obs[split_key].cat.categories) == 1:
            print("WARNING: Chosen split key has only 1 category.")

        splits = adata.obs[split_key].cat.categories
        model_split_key = split_key.replace("_scANVI", "")

    else:
        splits = ["All"]
        model_split_key = None

    for i in splits:
        if i == "" or os.path.exists(
            os.path.join(output_dir, "objects", i.replace("/", " ") + "_scANVI." + date + ".h5ad")
        ):
            continue

        elif i != "All":
            cells = adata.obs[split_key] == i
            sub = adata[cells].copy()
        else:
            cells = adata.obs_names
            sub = adata

        with parallel_backend('threading', n_jobs=-1):
            if normalize_data:
                sc.pp.normalize_total(sub, 1e4)
                sc.pp.log1p(sub)

            if calculate_umap:
                model_name, label_model_name = get_model_names(model_split_key, i, groupby, **model_args)

                if not os.path.exists(os.path.join(output_dir, "scANVI_models", label_model_name)):
                    # To do: implement option to perform 1-off training of an scVI model
                    print("WARNING: Cannot find the scVI model, did you run iterative_scANVI?")

                else:
                    markers = pd.read_csv(
                        os.path.join(output_dir, "scANVI_models", label_model_name, "var_names.csv"),
                        header=None
                    )[0].to_list()
                    sub_markers_only = sub[:, markers].copy()

                    try:
                        sub_markers_only.obs[groupby] = sub_markers_only.obs[groupby].astype("object")
                        sub_markers_only.obs[split_key] = sub_markers_only.obs[split_key].astype("object")
                        sub_markers_only.obs[split_key.replace("_scANVI", "")] = (
                            sub_markers_only.obs[split_key.replace("_scANVI", "")].astype("object")
                        )
                        sub_markers_only.obs.loc[
                            sub_markers_only.obs[split_key.replace("_scANVI", "")]
                            != sub_markers_only.obs[split_key],
                            groupby,
                        ] = "Unknown"
                        sub_markers_only.obs.loc[
                            sub_markers_only.obs[groupby] == "", groupby
                        ] = "Unknown"
                        sub_markers_only.obs[groupby] = sub_markers_only.obs[groupby].astype("category")
                    except KeyError:
                        pass

                    scvi.model.SCANVI.setup_anndata(
                        sub_markers_only,
                        layer=model_args["layer"],
                        batch_key=model_args["batch_key"],
                        categorical_covariate_keys=model_args["categorical_covariate_keys"],
                        continuous_covariate_keys=model_args["continuous_covariate_keys"],
                        labels_key=groupby,
                        unlabeled_category="Unknown",
                    )

                    label_model = scvi.model.SCANVI.load(
                        os.path.join(output_dir, "scANVI_models", label_model_name),
                        sub_markers_only,
                    )
                    sub.obsm["X_scVI"] = label_model.get_latent_representation()
                    _brisc_neighbors_embed(sub, use_rep="X_scVI")

        sub.write(
            os.path.join(output_dir, "objects", i.replace("/", " ") + "_scANVI." + date + ".h5ad")
        )
