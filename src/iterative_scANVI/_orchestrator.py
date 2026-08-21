import os
import json
import hashlib
import random
import warnings
import scvi
import numpy as np
import pandas as pd
import anndata as ad
import scanpy as sc
from scipy import sparse as sp_sparse
from matplotlib import pyplot as plt
from datetime import datetime

from ._embed import _brisc_neighbors_embed
from ._genes import get_model_genes
from ._models import run_scVI, run_scANVI, query_scANVI, _DEFAULT_MODEL_KWARGS


# ---------------------------------------------------------------------------
# Small module-level helpers
# ---------------------------------------------------------------------------

def _resolve(val, i):
    """Return ``val[i]`` when *val* is a list, otherwise return *val* as-is.

    Used to resolve per-level or scalar training parameters (e.g.
    ``n_top_genes=[5000, 2000, 2000]`` vs ``n_top_genes=2000``).
    """
    return val[i] if isinstance(val, list) else val


def _ensure_sparse_counts(adata, layer):
    """Ensure the counts matrix is a CSR matrix and contains valid raw counts.

    Modifies *adata* in place.  Raises if the matrix is all-zero or contains
    non-integer values.
    """
    mat = adata.layers[layer] if layer is not None else adata.X
    key = f"layers[{layer!r}]" if layer is not None else "X"

    if not isinstance(mat, sp_sparse.csr_matrix):
        mat = sp_sparse.csr_matrix(mat)
        if layer is not None:
            adata.layers[layer] = mat
        else:
            adata.X = mat
        warnings.warn(
            f"Counts matrix in .{key} was stored as a dense matrix, "
            "converting to scipy.sparse.csr_matrix."
        )

    if len(mat.data) == 0:
        raise ValueError(
            f"There are no non-zero values in the .{key} counts matrix."
        )
    if not all(v.is_integer() for v in mat.data):
        raise TypeError(
            f"The .{key} counts matrix has non-integer values. "
            "This is often caused by data normalization. "
            "scVI and scANVI require the raw count matrix."
        )


def _validate_inputs(
    adata_query, adata_ref, labels_keys, layer,
    batch_key, categorical_covariate_keys, continuous_covariate_keys,
    add_vars_to_plot, use_hvg, use_de, n_top_genes, n_downsample_ref,
    min_ref_cells, n_ref_genes, user_genes, max_epochs_scVI, max_epochs_scANVI,
    skip_count_check=False,
):
    """Raise informative errors or warnings when inputs are invalid.

    Called once at the top of ``iteratively_map`` unless ``skipchecks=True``.
    Does not return a value; all mutations are to the callers' objects and
    are intentional (e.g. aligning var_names, casting obs columns to category).
    """
    if not isinstance(adata_query, ad.AnnData) or not isinstance(adata_ref, ad.AnnData):
        raise TypeError("One or more of the AnnData objects have an incorrect type.")

    if adata_query.shape[1] != adata_ref.shape[1] or any(adata_query.var_names != adata_ref.var_names):
        common = np.intersect1d(adata_query.var_names, adata_ref.var_names)
        if len(common) == 0:
            raise IndexError(
                "Reference and query AnnData objects have different shapes and no overlapping var_names."
            )
        adata_ref = adata_ref[:, common].copy()
        adata_query = adata_query[:, common].copy()
        warnings.warn(
            f"Reference and query AnnData objects have different shapes; using "
            f"{len(common)} common var_names. This may degrade model performance."
        )

    if len(labels_keys) == 0:
        raise ValueError("You must specify at least 1 label to map to.")
    if not isinstance(labels_keys, list):
        raise TypeError("labels_keys must be a list.")
    if not all(k in adata_ref.obs.columns for k in labels_keys):
        raise KeyError("One or more labels_keys do not exist in the reference AnnData object.")

    for lk in labels_keys:
        adata_ref.obs[lk] = adata_ref.obs[lk].astype("category")
        cats = adata_ref.obs[lk].cat.categories
        for covariate_name, covariate_val in [
            ("batch_key", batch_key),
            ("categorical_covariate_keys", categorical_covariate_keys),
            ("continuous_covariate_keys", continuous_covariate_keys),
        ]:
            if covariate_val is not None and len(np.intersect1d(cats, covariate_val)) > 0:
                raise ValueError(
                    f"{covariate_name} values overlap with label categories in {lk!r}."
                )

    if layer is not None:
        if layer not in adata_query.layers or layer not in adata_ref.layers:
            raise KeyError(f"Layer {layer!r} does not exist in both AnnData objects.")
        if not skip_count_check:
            _ensure_sparse_counts(adata_query, layer)
            _ensure_sparse_counts(adata_ref, layer)
    else:
        if not skip_count_check:
            _ensure_sparse_counts(adata_query, None)
            _ensure_sparse_counts(adata_ref, None)

    if batch_key is not None:
        if batch_key not in adata_query.obs.columns or batch_key not in adata_ref.obs.columns:
            raise KeyError("batch_key does not exist in both AnnData objects.")

    for covariate_name, covariate_keys in [
        ("categorical_covariate_keys", categorical_covariate_keys),
        ("continuous_covariate_keys", continuous_covariate_keys),
        ("add_vars_to_plot", add_vars_to_plot),
    ]:
        if covariate_keys is not None:
            if (
                not all(k in adata_query.obs.columns for k in covariate_keys)
                or not all(k in adata_ref.obs.columns for k in covariate_keys)
            ):
                raise KeyError(
                    f"One or more {covariate_name} columns do not exist in both AnnData objects."
                )

    for val in [use_hvg, use_de, n_top_genes, n_downsample_ref, min_ref_cells,
                n_ref_genes, user_genes, max_epochs_scVI, max_epochs_scANVI]:
        seq = [val] if isinstance(val, (bool, str, int)) or val is None else val
        if len(seq) != 1 and len(seq) != len(labels_keys):
            raise ValueError(
                f"{val!r} must be a single value or a list of the same length as labels_keys."
            )


def _collect_vars(
    categorical_covariate_keys, continuous_covariate_keys,
    batch_key, add_vars_to_plot, labels_keys,
):
    """Return ``(query_vars, ref_vars)`` obs-column lists for bookkeeping.

    ``query_vars`` are the obs columns kept on the query AnnData;
    ``ref_vars`` also includes the label columns from the reference.
    """
    query_vars = []
    for item in [categorical_covariate_keys, continuous_covariate_keys,
                 batch_key, add_vars_to_plot]:
        if item is not None:
            query_vars.extend([item] if isinstance(item, str) else item)
    return query_vars, query_vars + list(labels_keys)


def _prepare_merged_adata(
    adata_query, adata_ref, query_vars, ref_vars,
    labels_keys, min_ref_cells, n_downsample_ref,
):
    """Concatenate query + reference, filter rare leaf types, downsample reference.

    Returns ``(adata, adata_ref)`` — both ready for the iterative training loop.
    The returned ``adata_ref`` is downsampled; the full ``adata`` contains all cells.
    """
    adata_query.obs = adata_query.obs.loc[:, query_vars].copy()
    adata_query.obs["Reference Cell"] = False

    adata_ref.obs = adata_ref.obs.loc[:, ref_vars].copy()
    adata_ref.obs["Reference Cell"] = True

    adata = ad.concat([adata_query, adata_ref], join="outer", merge="unique")
    del adata_query

    adata.obs_names = [str(n) for n in adata.obs_names]
    adata_ref.obs_names = [str(n) for n in adata_ref.obs_names]

    # Scalar or last-level value for filtering/downsampling
    _min = min_ref_cells[-1] if isinstance(min_ref_cells, list) else min_ref_cells
    _n   = n_downsample_ref[-1] if isinstance(n_downsample_ref, list) else n_downsample_ref

    leaf_key = labels_keys[-1]
    counts = adata_ref.obs[leaf_key].value_counts()
    adata_ref = adata_ref[~adata_ref.obs[leaf_key].isin(counts[counts < _min].index)]

    sampled = []
    for cat in adata_ref.obs[leaf_key].cat.categories:
        names = adata_ref[adata_ref.obs[leaf_key] == cat].obs_names.to_list()
        sampled.extend(random.sample(names, k=_n) if len(names) > _n else names)
    adata_ref = adata_ref[sampled].copy()

    return adata, adata_ref


def _merge_probabilities(adata, probabilities, cells):
    """Merge per-level prediction probabilities into ``adata.obs`` in place.

    For the top level (``cells=None``) a simple concat is safe because all
    probability columns are new.  For subsequent levels a left-merge is used
    to fill only the subset rows, and ``_x``/``_y`` suffix conflicts from
    previous parent-type iterations are resolved by coalescing ``_y`` into
    ``_x`` (new subset result takes priority, falling back to prior result).
    """
    # Drop all-NaN and internal ``_``-prefixed columns
    probabilities = probabilities.dropna(axis=1, how="all")
    probabilities = probabilities.drop(
        [c for c in probabilities.columns if c.startswith("_")], axis=1
    )

    if cells is None:
        adata.obs = pd.concat([adata.obs, probabilities], axis=1)
    else:
        tmp = pd.merge(
            adata.obs, probabilities, left_index=True, right_index=True, how="left"
        )
        for col in [c for c in tmp.columns if c.endswith("_y")]:
            base = col[:-2]  # strip "_y"
            tmp[base + "_x"] = tmp[base + "_x"].astype("object")
            tmp[base + "_y"] = tmp[base + "_y"].astype("object")
            tmp[base] = tmp[base + "_y"].fillna(tmp[base + "_x"]).astype("category")
            tmp = tmp.drop([base + "_x", base + "_y"], axis=1)
        adata.obs = tmp.copy()

    for col in [c for c in adata.obs.columns if c.endswith("_conf_scANVI")]:
        adata.obs[col] = adata.obs[col].astype("float")


# ---------------------------------------------------------------------------
# Core per-level routine
# ---------------------------------------------------------------------------

def _run_one_level(
    adata,
    adata_ref_sub,
    label_key,
    labels_keys,
    parent_key,
    parent_value,
    cells,
    hash_prefix,
    user_genes_for_level,
    get_model_genes_kwargs,
    run_scVI_kwargs,
    run_scANVI_kwargs,
    output_dir,
    save_latent_space,
    plot_latent_space,
    plot_confusion,
    min_accuracy,
    ref_vars,
    run_inference,
):
    """Run one scVI + scANVI training/inference cycle for a single taxonomy level.

    Handles both the top-level case (``cells=None``, full dataset) and
    per-parent-category subsets (``cells`` is a boolean mask), eliminating the
    ~360-line duplication that previously existed between the ``if i == 0`` and
    ``else`` branches of ``iteratively_map``.

    Mutates ``adata.obs`` in place with predictions, probabilities, and
    confidence scores for ``label_key``.

    Parameters
    ----------
    adata:
        Full merged AnnData object (query + reference).
    adata_ref_sub:
        Reference AnnData subset appropriate for gene selection
        (full reference for i==0; parent-type subset for i>0).
    label_key:
        Current taxonomy label column (e.g. ``"subclass"``).
    labels_keys:
        Ordered list of all taxonomy levels (used for latent-space plotting).
    parent_key:
        Parent taxonomy column (e.g. ``"class"``), or ``None`` for i==0.
    parent_value:
        Specific parent category being processed (e.g. ``"Neuron"``), or
        ``None`` for i==0.
    cells:
        Boolean pandas Series mask selecting the current subset of ``adata``,
        or ``None`` meaning all cells.
    hash_prefix:
        Dict prepended to the MD5 input to make model names unique per
        parent-type (empty ``{}`` for i==0).
    user_genes_for_level:
        Per-level gene list/dict resolved upstream, or ``None`` to run
        ``get_model_genes`` automatically.
    get_model_genes_kwargs, run_scVI_kwargs, run_scANVI_kwargs:
        Kwargs dicts built for this level in ``iteratively_map``.
    output_dir:
        Root output directory (models and results are written here).
    save_latent_space, plot_latent_space, plot_confusion:
        Visualization/save flags.
    min_accuracy:
        Accuracy threshold below which a reference label triggers a warning.
    ref_vars:
        obs column names to include in latent-space UMAP plots.
    run_inference:
        Force re-running inference even if an existing model is found.
    """
    # ---------------------------------------------------------------------- #
    # Deterministic model directory names                                      #
    # ---------------------------------------------------------------------- #
    def _md5(d):
        return hashlib.md5(
            str(json.dumps({**hash_prefix, **d})).replace("/", " ").encode()
        ).hexdigest()

    model_name = _md5({**get_model_genes_kwargs, **run_scVI_kwargs})
    label_model_name = _md5({**get_model_genes_kwargs, **run_scANVI_kwargs})

    scVI_model_dir = os.path.join(output_dir, "scVI_models", model_name)
    scANVI_model_dir = os.path.join(output_dir, "scANVI_models", label_model_name)

    # Convenience view: subset or full dataset
    adata_sub = adata if cells is None else adata[cells]

    # ---------------------------------------------------------------------- #
    # Label correction (subsequent levels only)                                #
    # Cells where the parent prediction disagrees with the parent ground-truth  #
    # label are demoted to "Unknown" at this finer level.                       #
    # ---------------------------------------------------------------------- #
    if parent_key is not None:
        adata.obs[parent_key] = adata.obs[parent_key].astype("object")
        adata.obs[parent_key + "_scANVI"] = adata.obs[parent_key + "_scANVI"].astype("object")
        adata.obs.loc[
            (adata.obs[parent_key] != adata.obs[parent_key + "_scANVI"]) & cells,
            label_key,
        ] = "Unknown"
        adata.obs[parent_key] = adata.obs[parent_key].astype("category")
        adata.obs[parent_key + "_scANVI"] = adata.obs[parent_key + "_scANVI"].astype("category")

    # ---------------------------------------------------------------------- #
    # Model training / loading                                                 #
    # ---------------------------------------------------------------------- #
    if not os.path.exists(scANVI_model_dir) or run_inference:

        # -- scVI ----------------------------------------------------------- #
        if not os.path.exists(scVI_model_dir):
            if user_genes_for_level is None:
                markers = get_model_genes(adata_ref_sub, **get_model_genes_kwargs)
            elif isinstance(user_genes_for_level, dict) and parent_value is not None:
                markers = user_genes_for_level[parent_value]
            else:
                markers = user_genes_for_level

            adata_train = adata[:, markers] if cells is None else adata[cells, markers]
            model = run_scVI(adata_train, **run_scVI_kwargs)
            model.save(scVI_model_dir, overwrite=True)
            pd.DataFrame(markers).to_csv(
                os.path.join(scVI_model_dir, "var_names.csv"), index=False, header=False
            )
        else:
            markers = pd.read_csv(
                os.path.join(scVI_model_dir, "var_names.csv"), header=None
            )[0].to_list()
            adata_load = adata[:, markers].copy() if cells is None else adata[cells, markers].copy()
            model = scvi.model.SCVI.load(scVI_model_dir, adata_load)

        if save_latent_space:
            pd.DataFrame(adata.obs_names).to_csv(
                os.path.join(scVI_model_dir, "obs_names.csv"), index=False, header=False
            )
            np.save(
                file=os.path.join(scVI_model_dir, "X_scVI.npy"),
                arr=model.get_latent_representation(),
            )

        # -- One-type fallback: add a dummy "Random" category so scANVI has  #
        #    at least two classes to train on.                                 #
        ref_types = np.setdiff1d(adata_sub.obs[label_key].unique(), "Unknown")
        if len(ref_types) < 2:
            warnings.warn(
                "Adding a random cell type category because only one reference cell type exists"
            )
            ref_type = ref_types[0]
            if cells is None:
                ref_cell_mask = adata.obs["Reference Cell"] == True
            else:
                ref_cell_mask = (
                    (adata.obs[parent_key] == parent_value)
                    & (adata.obs["Reference Cell"] == True)
                )
            random_ref_cell = random.sample(adata.obs_names[ref_cell_mask].to_list(), k=3)
            adata.obs[label_key] = adata.obs[label_key].cat.add_categories(["Random"])
            adata.obs.loc[random_ref_cell, label_key] = "Random"

        # Re-slice after potential obs mutation above to pick up the "Random" edits
        adata_train = adata[:, markers] if cells is None else adata[cells, markers]

        # -- scANVI --------------------------------------------------------- #
        if not os.path.exists(scANVI_model_dir):
            label_model, probabilities = run_scANVI(adata_train, model=model, **run_scANVI_kwargs)
            label_model.save(scANVI_model_dir, overwrite=True)
            pd.DataFrame(markers).to_csv(
                os.path.join(scANVI_model_dir, "var_names.csv"), index=False, header=False
            )
        else:
            label_model, probabilities = query_scANVI(
                adata_train, model_dir=scANVI_model_dir, **run_scANVI_kwargs
            )

        # -- Undo dummy "Random" category ----------------------------------- #
        if len(ref_types) < 2:
            adata.obs.loc[adata.obs[label_key] == "Random", label_key] = ref_type
            probabilities.loc[
                probabilities[label_key + "_scANVI"] == "Random", label_key + "_scANVI"
            ] = ref_type
            probabilities.loc[:, label_key + "_conf_scANVI"] = 1
            probabilities.loc[:, ref_type] = 1
            probabilities = probabilities.drop(["Random"], axis=1)
            adata.obs[label_key] = adata.obs[label_key].cat.remove_unused_categories()

        probabilities.to_csv(os.path.join(scANVI_model_dir, "probabilities.csv"))

        # -- Save scANVI latent space --------------------------------------- #
        if save_latent_space or plot_latent_space:
            if not save_latent_space and plot_latent_space:
                warnings.warn(
                    "The scANVI model latent space is saved by default when "
                    "plot_latent_space==True and save_latent_space==False."
                )
            # Top level: save obs_names for the full dataset.
            # Subset levels: save only the subset's obs_names to match the
            # latent representation shape.
            obs_names_to_save = (
                adata.obs_names if cells is None else adata[cells, markers].obs_names
            )
            pd.DataFrame(obs_names_to_save).to_csv(
                os.path.join(scANVI_model_dir, "obs_names.csv"), index=False, header=False
            )
            np.save(
                file=os.path.join(scANVI_model_dir, "X_scVI.npy"),
                arr=label_model.get_latent_representation(),
            )

    else:
        probabilities = pd.read_csv(
            os.path.join(scANVI_model_dir, "probabilities.csv"), index_col=0
        )

    # ---------------------------------------------------------------------- #
    # Merge probabilities into adata.obs                                       #
    # ---------------------------------------------------------------------- #
    probabilities = probabilities.dropna(axis=1, how='all')
    probabilities = probabilities.drop(
        [col for col in probabilities.columns if col.startswith("_")], axis=1
    )

    if cells is None:
        # Top level: all rows are new — simple concat is safe
        tmp = pd.concat([adata.obs, probabilities], axis=1)
    else:
        # Subsequent levels: merge per-subset results into the full obs,
        # resolving duplicate columns created when the same probability column
        # already exists from a previous parent-type iteration
        tmp = pd.merge(
            adata.obs, probabilities, left_index=True, right_index=True, how="left"
        )
        for col in [c for c in tmp.columns if c.endswith("_y")]:
            base = col.replace("_y", "")
            tmp[base + "_x"] = tmp[base + "_x"].astype("object")
            tmp[base + "_y"] = tmp[base + "_y"].astype("object")
            tmp[base] = tmp[base + "_y"].fillna(tmp[base + "_x"])
            tmp[base] = tmp[base].astype("category")
            tmp = tmp.drop([base + "_y", base + "_x"], axis=1)

    adata.obs = tmp.copy()

    # Cast all conf columns to float (needed after left-merge fills NaN)
    for col in [c for c in adata.obs.columns if c.endswith("_conf_scANVI")]:
        adata.obs[col] = adata.obs[col].astype('float')

    # ---------------------------------------------------------------------- #
    # Confusion matrix                                                         #
    # ---------------------------------------------------------------------- #
    obs_for_conf = adata.obs if cells is None else adata[cells].obs
    conf_mat = (
        obs_for_conf
        .groupby([label_key, label_key + "_scANVI"])
        .size()
        .unstack(fill_value=0)
    )

    if plot_confusion:
        try:
            display(conf_mat)
        except:
            print(conf_mat)

    conf_mat = conf_mat.div(conf_mat.sum(axis=1), axis=0)
    conf_mat[conf_mat.isna()] = 0
    conf_mat = conf_mat.reindex(sorted(conf_mat.columns), axis=1)
    conf_mat = conf_mat.reindex(sorted(conf_mat.index), axis=0)

    for label in conf_mat.index:
        if label == "Unknown":
            continue
        elif label not in conf_mat.columns:
            print(
                "WARNING: Label " + label + " fell below accruacy threshold "
                + str(min_accuracy) + " on reference cells. Label was not used."
            )
        elif conf_mat.loc[label, label] < min_accuracy:
            print(
                "WARNING: Label " + label + " fell below accruacy threshold "
                + str(min_accuracy) + " on reference cells. Accuracy="
                + str(conf_mat.loc[label, label])
            )

    if plot_confusion:
        plt.figure(figsize=(10, 10))
        plt.pcolor(conf_mat)
        plt.xticks(np.arange(0.5, len(conf_mat.columns), 1), conf_mat.columns, rotation=90)
        plt.yticks(np.arange(0.5, len(conf_mat.index), 1), conf_mat.index)
        plt.xlabel("Predicted")
        plt.ylabel("Observed")
        plt.colorbar()
        plt.show()

    # ---------------------------------------------------------------------- #
    # Latent space UMAP plot                                                   #
    # ---------------------------------------------------------------------- #
    if plot_latent_space:
        adata_min = ad.AnnData(
            X=sp_sparse.csr_matrix(np.zeros((adata_sub.obs.shape[0], 0))),
            obs=adata_sub.obs.copy(),
        )
        adata_min.obsm["X_scVI"] = np.load(os.path.join(scANVI_model_dir, "X_scVI.npy"))
        _brisc_neighbors_embed(adata_min, use_rep="X_scVI")

        for a in labels_keys:
            adata_min.obs.loc[adata_min.obs[a] == "Unknown", a] = np.nan

        sc.pp.subsample(adata_min, fraction=1)
        sc.pl.umap(
            adata_min,
            color=ref_vars,
            sort_order=False,
            frameon=False,
            ncols=2,
            na_color="red",
            legend_loc="on data",
            size=np.min([5e5 / adata_min.shape[0], 100]),
        )
        sc.pl.umap(
            adata_min,
            color=[label_key + "_scANVI", label_key + "_conf_scANVI"],
            sort_order=False,
            frameon=False,
            ncols=2,
            cmap="YlGnBu_r",
            legend_loc="on data",
            size=np.min([5e5 / adata_min.shape[0], 100]),
        )
        del adata_min


def iteratively_map(
    adata_query, adata_ref, labels_keys, output_dir,
    skipchecks=False, skip_count_check=False, merged=False, **kwargs
):
    '''Integrates and predicts labels for a query dataset iteratively using scVI
    and scANVI (Xu et al 2021 Mol Syst Biol).

    Input arguments:
    adata_query: (AnnData) Object with unknown cells
    adata_ref: (AnnData) Object with reference labels
    labels_keys: (list) Ordered list of labels to iteratively predict and split
        (e.g. ["class", "subclass", "cluster"])
    output_dir: (str) Location to store trained models and final results CSV
    **kwargs: (dict) Passed to several functions, details below:

        layer: (None or str, default None) None if unnormalized counts are in
            AnnData.X, else a str where they are stored in AnnData.layers

        batch_key: (None or str, default None) Name of the batch variable

        categorical_covariate_keys: (list) List of categorical covariates

        continuous_covariate_keys: (list) List of continuous covariates

        use_hvg: (bool, default True) Whether to use highly variable genes

        use_de: (bool, default True) Whether to use differentially expressed genes

        n_top_genes: (int or list, default 2000) Number of HVGs per iteration

        n_downsample_ref: (int or list, default 1000) Reference cells to
            downsample to per group when calculating DE genes

        n_ref_genes: (int or list, default 500) DE genes per group per iteration

        user_genes: (list, default None) List of gene lists or dicts to use
            instead of automatic gene selection

        max_epochs_scVI: (int or list, default 200) scVI training epochs

        max_epochs_scANVI: (int or list, default 20) scANVI training epochs

        min_accuracy: (float, default 0.85) Self-projection accuracy threshold

        plot_confusion: (bool, default True) Whether to plot the confusion matrix

        plot_latent_space: (bool, default False) Whether to plot a UMAP of the
            latent space

        save_latent_space: (bool, default False) Whether to save the latent
            space as a numpy matrix

        scVI_model_args: (dict, default {"n_layers": 2}) kwargs for scvi.model.SCVI

        scANVI_model_args: (dict, default {"n_layers": 2}) kwargs for
            scvi.model.SCANVI.from_scvi_model

    Outputs:
    scVI models in output_dir/scVI_models
    scANVI models in output_dir/scANVI_models
    CSV "iterative_scANVI_results.<date>.csv" in output_dir

    Example Usage:
    iteratively_map(
        adata_query,
        adata_ref,
        labels_keys=["class", "subclass", "cluster"],
        output_dir="scANVI_output",
        categorical_covariate_keys=["donor_name"],
        n_top_genes=[5000, 2000, 2000],
    )
    '''
    default_kwargs = {
        **_DEFAULT_MODEL_KWARGS,
        "save_latent_space": False,
        "min_accuracy": 0.85,
        "plot_confusion": True,
        "plot_latent_space": False,
        "add_vars_to_plot": None,
        "run_inference": False,
    }
    kwargs = {**default_kwargs, **kwargs}

    layer = kwargs["layer"]
    batch_key = kwargs["batch_key"]
    categorical_covariate_keys = kwargs["categorical_covariate_keys"]
    continuous_covariate_keys = kwargs["continuous_covariate_keys"]
    use_hvg = kwargs["use_hvg"]
    use_de = kwargs["use_de"]
    n_top_genes = kwargs["n_top_genes"]
    min_ref_cells = kwargs["min_ref_cells"]
    n_downsample_ref = kwargs["n_downsample_ref"]
    n_ref_genes = kwargs["n_ref_genes"]
    user_genes = kwargs["user_genes"]
    max_epochs_scVI = kwargs["max_epochs_scVI"]
    max_epochs_scANVI = kwargs["max_epochs_scANVI"]
    scVI_model_args = kwargs["scVI_model_args"]
    scANVI_model_args = kwargs["scANVI_model_args"]
    save_latent_space = kwargs["save_latent_space"]
    min_accuracy = kwargs["min_accuracy"]
    plot_confusion = kwargs["plot_confusion"]
    plot_latent_space = kwargs["plot_latent_space"]
    add_vars_to_plot = kwargs["add_vars_to_plot"]
    run_inference = kwargs["run_inference"]

    # ---------------------------------------------------------------------- #
    # Input validation                                                         #
    # ---------------------------------------------------------------------- #
    if not skipchecks:
        _validate_inputs(
            adata_query, adata_ref, labels_keys, layer,
            batch_key, categorical_covariate_keys, continuous_covariate_keys,
            add_vars_to_plot, use_hvg, use_de, n_top_genes, n_downsample_ref,
            min_ref_cells, n_ref_genes, user_genes, max_epochs_scVI, max_epochs_scANVI,
            skip_count_check=skip_count_check,
        )
    print(f"{datetime.now()} -- All validation steps completed.")

    # ---------------------------------------------------------------------- #
    # Build metadata column lists                                              #
    # ---------------------------------------------------------------------- #
    query_vars = []
    for i in [categorical_covariate_keys, continuous_covariate_keys, batch_key, add_vars_to_plot]:
        if i is not None:
            if isinstance(i, str):
                query_vars.append(i)
            else:
                query_vars.extend(i)

    ref_vars = query_vars + labels_keys

    # ---------------------------------------------------------------------- #
    # Merge query + reference; downsample reference                            #
    # ---------------------------------------------------------------------- #
    if not merged:
        adata_query.obs = adata_query.obs.loc[:, query_vars].copy()
        adata_query.obs["Reference Cell"] = False

        adata_ref.obs = adata_ref.obs.loc[:, ref_vars].copy()
        adata_ref.obs["Reference Cell"] = True

        ref_vars = ref_vars + ["Reference Cell"]

        adata = ad.concat([adata_query, adata_ref], join="outer", merge="unique")
        del adata_query

        adata.obs_names = [str(i) for i in adata.obs_names]
        adata_ref.obs_names = [str(i) for i in adata_ref.obs_names]

        try:
            iter(min_ref_cells)
            _min_ref_cells = min_ref_cells[-1]
        except:
            _min_ref_cells = min_ref_cells

        try:
            iter(n_downsample_ref)
            _n_downsample_ref = n_downsample_ref[-1]
        except:
            _n_downsample_ref = n_downsample_ref

        ref_counts = adata_ref.obs[labels_keys[-1]].value_counts()
        adata_ref = adata_ref[
            ~adata_ref.obs[labels_keys[-1]].isin(ref_counts[ref_counts < _min_ref_cells].index)
        ]

        cells = []
        for i in adata_ref.obs[labels_keys[-1]].cat.categories:
            tmp_cells = adata_ref[adata_ref.obs[labels_keys[-1]] == i].obs_names.to_list()
            if len(tmp_cells) > _n_downsample_ref:
                cells = cells + random.sample(tmp_cells, k=_n_downsample_ref)
            else:
                cells.extend(tmp_cells)

        adata_ref = adata_ref[cells].copy()

    else:
        adata = adata_query
        ref_vars = ref_vars + ["Reference Cell"]

    print(str(datetime.now()) + " -- Finished creating merged and downsampled AnnData objects.")

    # ---------------------------------------------------------------------- #
    # Iterative training loop                                                  #
    # ---------------------------------------------------------------------- #
    for i, j in enumerate(labels_keys):

        get_model_genes_kwargs = {
            "layer": layer,
            "groupby": j,
            "use_hvg": use_hvg[i] if isinstance(use_hvg, list) else use_hvg,
            "use_de": use_de[i] if isinstance(use_de, list) else use_de,
            "n_top_genes": n_top_genes[i] if isinstance(n_top_genes, list) else n_top_genes,
            "n_downsample_ref": n_downsample_ref[i] if isinstance(n_downsample_ref, list) else n_downsample_ref,
            "min_ref_cells": min_ref_cells[i] if isinstance(min_ref_cells, list) else min_ref_cells,
            "n_ref_genes": n_ref_genes[i] if isinstance(n_ref_genes, list) else n_ref_genes,
            "user_genes": user_genes[i] if isinstance(user_genes, list) else None,
        }
        run_scVI_kwargs = {
            "layer": layer,
            "max_epochs_scVI": max_epochs_scVI[i] if isinstance(max_epochs_scVI, list) else max_epochs_scVI,
            "batch_key": batch_key,
            "categorical_covariate_keys": categorical_covariate_keys,
            "continuous_covariate_keys": continuous_covariate_keys,
            "scVI_model_args": scVI_model_args,
        }
        run_scANVI_kwargs = {
            "layer": layer,
            "max_epochs_scANVI": max_epochs_scANVI[i] if isinstance(max_epochs_scANVI, list) else max_epochs_scANVI,
            "batch_key": batch_key,
            "categorical_covariate_keys": categorical_covariate_keys,
            "continuous_covariate_keys": continuous_covariate_keys,
            "labels_key": j,
            "scANVI_model_args": scANVI_model_args,
        }

        adata.obs[j] = adata.obs[j].astype('object')
        adata.obs.loc[adata.obs[j].isna(), j] = "Unknown"
        adata.obs[j] = adata.obs[j].astype('category')
        adata.obs[j + "_stash"] = adata.obs[j].copy()

        # Per-level user genes: a list of gene names, a dict (genes per parent
        # type), or None (auto-select via get_model_genes)
        user_genes_for_level = user_genes[i] if isinstance(user_genes, list) else None

        shared_kwargs = dict(
            get_model_genes_kwargs=get_model_genes_kwargs,
            run_scVI_kwargs=run_scVI_kwargs,
            run_scANVI_kwargs=run_scANVI_kwargs,
            output_dir=output_dir,
            save_latent_space=save_latent_space,
            plot_latent_space=plot_latent_space,
            plot_confusion=plot_confusion,
            min_accuracy=min_accuracy,
            ref_vars=ref_vars,
            run_inference=run_inference,
        )

        if i == 0:
            print(
                str(datetime.now())
                + " --- Training model predicting " + j + " on entire dataset"
            )
            _run_one_level(
                adata=adata,
                adata_ref_sub=adata_ref,
                label_key=j,
                labels_keys=labels_keys,
                parent_key=None,
                parent_value=None,
                cells=None,
                hash_prefix={},
                user_genes_for_level=user_genes_for_level,
                **shared_kwargs,
            )

        else:
            parent_key = labels_keys[i - 1]
            for k in adata_ref.obs[parent_key].cat.categories:
                if k == "Unknown":
                    continue
                cells = adata.obs[parent_key + "_scANVI"] == k
                if not any(cells):
                    continue
                print(
                    str(datetime.now())
                    + " --- Training model predicting " + j
                    + " on " + parent_key + "_scANVI=" + k + " subsetted dataset"
                )
                _run_one_level(
                    adata=adata,
                    adata_ref_sub=adata_ref[adata_ref.obs[parent_key] == k],
                    label_key=j,
                    labels_keys=labels_keys,
                    parent_key=parent_key,
                    parent_value=k,
                    cells=cells,
                    hash_prefix={parent_key: k},
                    user_genes_for_level=user_genes_for_level,
                    **shared_kwargs,
                )

    # ---------------------------------------------------------------------- #
    # Write final results CSV                                                  #
    # ---------------------------------------------------------------------- #
    tmp = pd.concat(
        [
            adata.obs.iloc[
                :,
                int(np.where(adata.obs.columns == labels_keys[0] + "_stash")[0]):,
            ],
            adata.obs.iloc[
                :,
                np.where([col in labels_keys for col in adata.obs.columns])[0],
            ],
        ],
        axis=1,
    )
    tmp.to_csv(
        os.path.join(
            output_dir,
            "iterative_scANVI_results." + str(datetime.date(datetime.now())) + ".csv",
        )
    )
