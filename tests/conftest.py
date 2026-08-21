import numpy as np
import pytest
import anndata as ad
import scanpy as sc
from scipy import sparse


# ---------------------------------------------------------------------------
# Tiny synthetic fixtures (fast, no I/O — used for non-GPU unit tests)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def small_adata_ref():
    """200-cell × 500-gene AnnData with class/subclass/source obs columns."""
    rng = np.random.default_rng(42)
    n_cells, n_genes = 200, 500
    X = rng.poisson(lam=1.5, size=(n_cells, n_genes)).astype(np.float32)

    classes = ["Neuron", "Glia", "Oligo"]
    subclasses = ["Ex_L23", "Ex_L5", "Inh_Pv", "Inh_Sst", "Astro", "Micro"]
    sources = ["dataset_A", "dataset_B"]

    adata = ad.AnnData(X=sparse.csr_matrix(X))
    rng2 = np.random.default_rng(42)
    adata.obs["class"] = rng2.choice(classes, size=n_cells)
    adata.obs["subclass"] = rng2.choice(subclasses, size=n_cells)
    adata.obs["source"] = rng2.choice(sources, size=n_cells)
    adata.obs["class"] = adata.obs["class"].astype("category")
    adata.obs["subclass"] = adata.obs["subclass"].astype("category")
    adata.obs["source"] = adata.obs["source"].astype("category")

    # Inject clear DE signal so rank_genes_groups finds significant genes:
    # first 30 genes are 10× higher in Neuron cells, next 30 in Glia cells.
    X = adata.X.toarray()
    neuron_mask = (adata.obs["class"] == "Neuron").values
    glia_mask   = (adata.obs["class"] == "Glia").values
    X[neuron_mask, :30]  *= 10
    X[glia_mask,  30:60] *= 10
    adata.X = sparse.csr_matrix(X.astype(np.float32))
    adata.var_names = [f"gene_{i}" for i in range(n_genes)]
    adata.obs_names = [f"ref_cell_{i}" for i in range(n_cells)]
    return adata


@pytest.fixture(scope="session")
def small_adata_query(small_adata_ref):
    """50-cell query AnnData with Unknown labels, same genes as ref."""
    rng = np.random.default_rng(99)
    n_cells = 50
    X = rng.poisson(lam=1.5, size=(n_cells, small_adata_ref.n_vars)).astype(
        np.float32
    )
    adata = ad.AnnData(X=sparse.csr_matrix(X))
    adata.obs["class"] = "Unknown"
    adata.obs["subclass"] = "Unknown"
    adata.obs["source"] = "dataset_C"
    adata.obs["class"] = adata.obs["class"].astype("category")
    adata.obs["subclass"] = adata.obs["subclass"].astype("category")
    adata.obs["source"] = adata.obs["source"].astype("category")
    adata.var_names = small_adata_ref.var_names.copy()
    adata.obs_names = [f"query_cell_{i}" for i in range(n_cells)]
    return adata


# ---------------------------------------------------------------------------
# Real-data fixtures — downloaded once per session (used for GPU smoke tests)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def paul15_ref():
    """Reference AnnData from the Paul et al. 2015 haematopoiesis dataset.

    Downloaded via ``scanpy.datasets.paul15()`` (~700 KB).  X contains raw
    counts; ``cell_type`` obs column is derived from ``paul15_clusters``.
    The last 20 % of cells are held out to form the query set.
    """
    adata = sc.datasets.paul15()  # 2730 cells × 3451 genes, raw counts

    # paul15_clusters is the cell-type column
    adata.obs["cell_type"] = adata.obs["paul15_clusters"].astype("category")
    adata.obs["batch"] = "paul15"
    adata.obs["batch"] = adata.obs["batch"].astype("category")

    # 80 % reference, 20 % query — deterministic split
    n_ref = int(adata.n_obs * 0.8)
    return adata[:n_ref].copy()


@pytest.fixture(scope="session")
def paul15_query(paul15_ref):
    """Query AnnData: last 20 % of paul15 cells, labels set to Unknown."""
    adata = sc.datasets.paul15()
    adata.obs["cell_type"] = adata.obs["paul15_clusters"].astype("category")
    adata.obs["batch"] = "paul15"
    adata.obs["batch"] = adata.obs["batch"].astype("category")

    n_ref = int(adata.n_obs * 0.8)
    query = adata[n_ref:].copy()
    query.obs["cell_type"] = "Unknown"
    query.obs["cell_type"] = query.obs["cell_type"].astype("category")
    return query


# ---------------------------------------------------------------------------
# scvi-tools synthetic IID fixtures — in-memory, no download, CPU-safe
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def synthetic_iid_adata():
    """scvi.data.synthetic_iid(): ~400 cells × 100 genes, 2 batches, 3 labels.

    Generated in-memory with a fixed internal seed (deterministic across runs).
    Returns raw ZINB integer counts; batch and labels obs columns follow the
    convention ``batch_{i}`` / ``label_{i}``.  No GPU or network access needed.
    """
    import scvi
    from scipy import sparse as sp

    adata = scvi.data.synthetic_iid()  # 400 cells × 100 genes by default
    # Default X is dense; convert to csr so validation code doesn't warn
    if not sp.issparse(adata.X):
        adata.X = sp.csr_matrix(adata.X)
    return adata


@pytest.fixture(scope="session")
def synthetic_iid_ref(synthetic_iid_adata):
    """First 80 % of synthetic_iid cells — reference with known labels."""
    n_ref = int(synthetic_iid_adata.n_obs * 0.8)
    return synthetic_iid_adata[:n_ref].copy()


@pytest.fixture(scope="session")
def synthetic_iid_query(synthetic_iid_adata):
    """Last 20 % of synthetic_iid cells — labels set to 'Unknown' (query role)."""
    n_ref = int(synthetic_iid_adata.n_obs * 0.8)
    query = synthetic_iid_adata[n_ref:].copy()
    query.obs["labels"] = "Unknown"
    query.obs["labels"] = query.obs["labels"].astype("category")
    return query
