"""Smoke tests: package and brisc are importable, public API is intact."""
import iterative_scANVI
from iterative_scANVI import mapping


def test_package_imports():
    assert iterative_scANVI is not None
    assert mapping is not None


def test_brisc_import():
    import brisc
    from brisc import SingleCell  # noqa: F401

    assert brisc is not None


def test_mapping_api():
    public = [
        "iteratively_map",
        "get_model_genes",
        "run_scVI",
        "run_scANVI",
        "query_scANVI",
        "save_anndata",
        "get_model_names",
    ]
    for name in public:
        fn = getattr(mapping, name, None)
        assert callable(fn), f"mapping.{name} is not callable"
