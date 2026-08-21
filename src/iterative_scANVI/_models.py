import json
import hashlib
import scvi
import numpy as np
import pandas as pd


# Shared default kwargs used by iteratively_map, save_anndata, and get_model_names.
# Import and splat into local defaults rather than repeating this dict in each function.
_DEFAULT_MODEL_KWARGS = {
    "layer": None,
    "batch_key": None,
    "categorical_covariate_keys": None,
    "continuous_covariate_keys": None,
    "use_hvg": True,
    "use_de": True,
    "n_top_genes": 2000,
    "n_downsample_ref": 1000,
    "min_ref_cells": 15,
    "n_ref_genes": 500,
    "max_epochs_scVI": 200,
    "max_epochs_scANVI": 20,
    "scVI_model_args": {"n_layers": 2},
    "scANVI_model_args": {"n_layers": 2},
    "user_genes": None,
}


def _extract_predictions(adata, label_model, labels_key):
    """Run ``predict()`` / ``predict(soft=True)``, merge into ``adata.obs``,
    compute per-cell confidence scores, and return a tidy DataFrame.

    Shared by ``run_scANVI`` and ``query_scANVI`` to avoid duplicating ~40
    lines of identical post-processing.

    Parameters
    ----------
    adata:
        AnnData already copied by the caller (modified in-place here).
    label_model:
        A trained or loaded ``scvi.model.SCANVI`` instance.
    labels_key:
        The obs column name for which predictions are being made (e.g. ``"class"``).

    Returns
    -------
    pd.DataFrame indexed like ``adata.obs`` with columns
    ``[labels_key + "_scANVI", labels_key + "_conf_scANVI", <soft probability columns>]``.
    """
    adata.obs[labels_key + "_scANVI"] = label_model.predict()
    adata.obs[labels_key + "_scANVI"] = adata.obs[labels_key + "_scANVI"].astype("category")

    probabilities = label_model.predict(soft=True)

    tmp = pd.concat([adata.obs, probabilities], axis=1)
    for col in [c for c in tmp.columns if c.endswith("_y")]:
        base = col.replace("_y", "")
        tmp[base + "_x"] = tmp[base + "_x"].astype("object")
        tmp[base + "_y"] = tmp[base + "_y"].astype("object")
        tmp[base] = tmp[base + "_y"].fillna(tmp[base + "_x"])
        tmp[base] = tmp[base].astype("category")
        tmp = tmp.drop([base + "_y", base + "_x"], axis=1)
    adata.obs = tmp.copy()

    adata.obs[labels_key + "_conf_scANVI"] = 0
    adata.obs[labels_key + "_conf_scANVI"] = adata.obs[labels_key + "_conf_scANVI"].astype("float")
    adata.obs = adata.obs.copy()

    for cat in adata.obs[labels_key + "_scANVI"].cat.categories:
        adata.obs[cat] = adata.obs[cat].astype("float")
        mask = adata.obs[labels_key + "_scANVI"] == cat
        adata.obs.loc[mask, labels_key + "_conf_scANVI"] = adata.obs.loc[mask, cat]

    to_pass = [labels_key + "_scANVI", labels_key + "_conf_scANVI"]
    to_pass.extend(probabilities.columns)
    return adata.obs.loc[:, to_pass]


def run_scVI(adata, **kwargs):
    '''Wrapper for scVI. Called from iteratively_map.

    Input arguments:
    adata: (AnnData) Merged AnnData object (copied internally)
    **kwargs: (dict)
        layer: (None or str) None if unnormalized counts are in AnnData.X
        batch_key: (None or str) Batch variable name
        categorical_covariate_keys: (list) Categorical covariates
        continuous_covariate_keys: (list) Continuous covariates
        max_epochs_scVI: (int, default 200) Number of training epochs
        scVI_model_args: (dict) kwargs passed to scvi.model.SCVI

    Returns:
    Trained scVI model.
    '''
    layer = kwargs["layer"]
    max_epochs_scVI = kwargs["max_epochs_scVI"]
    batch_key = kwargs["batch_key"]
    categorical_covariate_keys = kwargs["categorical_covariate_keys"]
    continuous_covariate_keys = kwargs["continuous_covariate_keys"]
    scVI_model_args = kwargs["scVI_model_args"]

    adata = adata.copy()

    scvi.model.SCVI.setup_anndata(
        adata,
        layer=layer,
        batch_key=batch_key,
        categorical_covariate_keys=categorical_covariate_keys,
        continuous_covariate_keys=continuous_covariate_keys
    )
    model = scvi.model.SCVI(adata, **scVI_model_args)
    model.train(
        max_epochs=max_epochs_scVI,
        early_stopping=True,
        accelerator="gpu",
        devices=-1,
        strategy="ddp_find_unused_parameters_true",
    )

    return model


def run_scANVI(adata, model, **kwargs):
    '''Wrapper for training scANVI from a scVI model. Called from iteratively_map.

    Input arguments:
    adata: (AnnData) Merged AnnData object (copied internally)
    model: (SCVI) Trained scVI model
    **kwargs: (dict)
        layer: (None or str) None if unnormalized counts are in AnnData.X
        batch_key: (None or str) Batch variable name
        categorical_covariate_keys: (list) Categorical covariates
        continuous_covariate_keys: (list) Continuous covariates
        labels_key: (str) obs column holding cell type labels
        max_epochs_scANVI: (int, default 20) Number of training epochs
        scANVI_model_args: (dict) kwargs passed to scvi.model.SCANVI.from_scvi_model

    Returns:
    Tuple of (trained scANVI model, predictions/probabilities DataFrame).
    '''
    layer = kwargs["layer"]
    max_epochs_scANVI = kwargs["max_epochs_scANVI"]
    batch_key = kwargs["batch_key"]
    categorical_covariate_keys = kwargs["categorical_covariate_keys"]
    continuous_covariate_keys = kwargs["continuous_covariate_keys"]
    labels_key = kwargs["labels_key"]
    scANVI_model_args = kwargs["scANVI_model_args"]

    adata = adata.copy()

    scvi.model.SCANVI.setup_anndata(
        adata,
        layer=layer,
        batch_key=batch_key,
        categorical_covariate_keys=categorical_covariate_keys,
        continuous_covariate_keys=continuous_covariate_keys,
        labels_key=labels_key,
        unlabeled_category="Unknown"
    )
    label_model = scvi.model.SCANVI.from_scvi_model(
        model,
        unlabeled_category="Unknown",
        labels_key=labels_key,
        adata=adata,
        **scANVI_model_args
    )
    label_model.train(
        max_epochs=max_epochs_scANVI,
        early_stopping=True,
        accelerator="gpu",
        devices=-1,
        strategy="ddp_find_unused_parameters_true",
    )

    return (label_model, _extract_predictions(adata, label_model, labels_key))


def query_scANVI(adata, model_dir, **kwargs):
    '''Wrapper for running inference with a saved scANVI model. Called from iteratively_map.

    Input arguments:
    adata: (AnnData) Merged AnnData object (copied internally)
    model_dir: (str) Path to the saved scANVI model directory
    **kwargs: (dict)
        layer: (None or str) None if unnormalized counts are in AnnData.X
        batch_key: (None or str) Batch variable name
        categorical_covariate_keys: (list) Categorical covariates
        continuous_covariate_keys: (list) Continuous covariates
        labels_key: (str) obs column holding cell type labels
        max_epochs_scANVI: (int) Unused for inference, kept for interface compatibility
        scANVI_model_args: (dict) Unused for inference, kept for interface compatibility

    Returns:
    Tuple of (loaded scANVI model, predictions/probabilities DataFrame).
    '''
    layer = kwargs["layer"]
    batch_key = kwargs["batch_key"]
    categorical_covariate_keys = kwargs["categorical_covariate_keys"]
    continuous_covariate_keys = kwargs["continuous_covariate_keys"]
    labels_key = kwargs["labels_key"]
    # max_epochs_scANVI and scANVI_model_args are not used for inference
    # but are extracted to avoid unexpected-kwarg errors if callers pass them
    _ = kwargs.get("max_epochs_scANVI")
    _ = kwargs.get("scANVI_model_args")

    adata = adata.copy()

    scvi.model.SCANVI.setup_anndata(
        adata,
        layer=layer,
        batch_key=batch_key,
        categorical_covariate_keys=categorical_covariate_keys,
        continuous_covariate_keys=continuous_covariate_keys,
        labels_key=labels_key,
        unlabeled_category="Unknown"
    )
    label_model = scvi.model.SCANVI.load(model_dir, adata)

    return (label_model, _extract_predictions(adata, label_model, labels_key))


def get_model_names(split_key, split_value, groupby, **kwargs):
    '''Gets the scVI and scANVI model directory names based on the supplied args.
    Called by save_anndata.

    Input arguments:
    split_key: (str or None) Parent taxonomy column (e.g. "class"), or None for top level
    split_value: (str) Specific value for split_key (e.g. "Neuron")
    groupby: (str) Label being predicted (e.g. "subclass")
    **kwargs: (dict) Same model/training kwargs as iteratively_map

    Returns:
    Tuple of (scVI model name, scANVI model name) — both are MD5 hex strings.
    '''
    kwargs = {**_DEFAULT_MODEL_KWARGS, **kwargs}

    layer = kwargs["layer"]
    batch_key = kwargs["batch_key"]
    categorical_covariate_keys = kwargs["categorical_covariate_keys"]
    continuous_covariate_keys = kwargs["continuous_covariate_keys"]
    use_hvg = kwargs["use_hvg"]
    use_de = kwargs["use_de"]
    n_top_genes = kwargs["n_top_genes"]
    n_downsample_ref = kwargs["n_downsample_ref"]
    min_ref_cells = kwargs["min_ref_cells"]
    n_ref_genes = kwargs["n_ref_genes"]
    max_epochs_scVI = kwargs["max_epochs_scVI"]
    max_epochs_scANVI = kwargs["max_epochs_scANVI"]
    scVI_model_args = kwargs["scVI_model_args"]
    scANVI_model_args = kwargs["scANVI_model_args"]
    user_genes = kwargs["user_genes"]

    get_model_genes_kwargs = {
        "layer": layer,
        "groupby": groupby,
        "use_hvg": use_hvg,
        "use_de": use_de,
        "n_top_genes": n_top_genes,
        "n_downsample_ref": n_downsample_ref,
        "min_ref_cells": min_ref_cells,
        "n_ref_genes": n_ref_genes,
        "user_genes": user_genes,
    }
    run_scVI_kwargs = {
        "layer": layer,
        "max_epochs_scVI": max_epochs_scVI,
        "batch_key": batch_key,
        "categorical_covariate_keys": categorical_covariate_keys,
        "continuous_covariate_keys": continuous_covariate_keys,
        "scVI_model_args": scVI_model_args,
    }
    run_scANVI_kwargs = {
        "layer": layer,
        "max_epochs_scANVI": max_epochs_scANVI,
        "batch_key": batch_key,
        "categorical_covariate_keys": categorical_covariate_keys,
        "continuous_covariate_keys": continuous_covariate_keys,
        "labels_key": groupby,
        "scANVI_model_args": scANVI_model_args,
    }

    def _md5(d):
        return hashlib.md5(
            str(json.dumps(d)).replace("/", " ").encode()
        ).hexdigest()

    if split_key is None:
        model_name = _md5({**get_model_genes_kwargs, **run_scVI_kwargs})
        label_model_name = _md5({**get_model_genes_kwargs, **run_scANVI_kwargs})
    else:
        prefix = {split_key: split_value}
        model_name = _md5({**prefix, **get_model_genes_kwargs, **run_scVI_kwargs})
        label_model_name = _md5({**prefix, **get_model_genes_kwargs, **run_scANVI_kwargs})

    return (model_name, label_model_name)
