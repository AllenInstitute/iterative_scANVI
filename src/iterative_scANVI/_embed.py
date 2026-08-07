import os
import tempfile
import anndata as ad
from brisc import SingleCell


def _brisc_neighbors_embed(adata, use_rep="X_scVI", n_neighbors=15):
    """Run nearest-neighbor graph construction and PaCMAP embedding via brisc.

    Writes the embedding stored in ``adata.obsm[use_rep]`` to a temporary
    h5ad file, runs ``SingleCell.neighbors().pacmap()``, and transfers the
    resulting graph and 2-D coordinates back into *adata* under the standard
    scanpy keys (``obsp["connectivities"]``, ``obsp["distances"]``,
    ``obsm["X_umap"]``) so that downstream ``sc.pl.umap`` calls work
    unchanged.

    Parameters
    ----------
    adata:
        AnnData object whose ``obsm[use_rep]`` holds the pre-computed latent
        representation (e.g. the scVI/scANVI latent space).
    use_rep:
        Key in ``adata.obsm`` to use as input features for neighbor search.
    n_neighbors:
        Number of nearest neighbors.
    """
    emb = adata.obsm[use_rep]
    tmp_adata = ad.AnnData(X=emb, obs=adata.obs.copy())

    with tempfile.NamedTemporaryFile(suffix=".h5ad", delete=False) as f:
        tmp_path = f.name

    try:
        tmp_adata.write_h5ad(tmp_path)
        result_sc = (
            SingleCell(tmp_path)
            .neighbors(num_neighbors=n_neighbors)
            .pacmap()
        )
        result_sc.save(tmp_path, overwrite=True)
        result = ad.read_h5ad(tmp_path)
    finally:
        os.remove(tmp_path)

    # Transfer embedding — find the pacmap obsm key
    pacmap_key = next(
        (k for k in result.obsm if "pacmap" in k.lower()), None
    )
    if pacmap_key is not None:
        adata.obsm["X_umap"] = result.obsm[pacmap_key]

    # Transfer neighbor graph so sc.pl.umap can access connectivities
    for k in ("connectivities", "distances"):
        if k in result.obsp:
            adata.obsp[k] = result.obsp[k]
    if "neighbors" in result.uns:
        adata.uns["neighbors"] = result.uns["neighbors"]
