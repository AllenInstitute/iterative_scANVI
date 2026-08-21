"""Public API for iterative_scANVI.mapping.

All names are imported from their dedicated implementation modules so that
``from iterative_scANVI import mapping; mapping.iteratively_map(...)`` and
``from iterative_scANVI.mapping import iteratively_map`` both work unchanged.

Implementation modules (all private, prefixed with ``_``):
  _orchestrator.py — iteratively_map, _run_one_level
  _genes.py        — get_model_genes
  _models.py       — run_scVI, run_scANVI, query_scANVI, get_model_names,
                     _extract_predictions, _DEFAULT_MODEL_KWARGS
  _io.py           — save_anndata
  _embed.py        — _brisc_neighbors_embed
"""

from ._orchestrator import iteratively_map
from ._genes import get_model_genes
from ._models import run_scVI, run_scANVI, query_scANVI, get_model_names
from ._io import save_anndata

__all__ = [
    "iteratively_map",
    "get_model_genes",
    "run_scVI",
    "run_scANVI",
    "query_scANVI",
    "save_anndata",
    "get_model_names",
]
