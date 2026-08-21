"""Tests for get_model_names — does not require GPU."""
from iterative_scANVI.mapping import get_model_names


def _call(**overrides):
    """Call get_model_names with a consistent base set of kwargs."""
    kwargs = dict(batch_key="source", n_top_genes=500)
    kwargs.update(overrides)
    return get_model_names("class", "Neuron", "subclass", **kwargs)


def test_deterministic():
    """Same arguments always produce the same model name (MD5 is stable)."""
    name_a = _call()
    name_b = _call()
    assert name_a == name_b


def test_different_kwargs_differ():
    """Changing a kwarg changes at least one of the returned model names."""
    names_a = _call(batch_key="source")
    names_b = _call(batch_key="donor")
    # get_model_names returns a tuple/list; at least one entry must differ
    assert names_a != names_b


def test_returns_strings():
    """Return values are non-empty strings (directory names)."""
    result = _call()
    if isinstance(result, (list, tuple)):
        for r in result:
            assert isinstance(r, str) and len(r) > 0
    else:
        assert isinstance(result, str) and len(result) > 0


def test_get_model_names_top_level():
    """split_key=None (top-level, no parent split) returns two non-empty strings."""
    result = get_model_names(None, "All", "class", batch_key="source", n_top_genes=500)
    assert isinstance(result, (list, tuple)) and len(result) == 2
    model_name, label_model_name = result
    assert isinstance(model_name, str) and len(model_name) > 0
    assert isinstance(label_model_name, str) and len(label_model_name) > 0


def test_get_model_names_top_level_differs_from_split():
    """Top-level names differ from a split-key name (different MD5 inputs)."""
    top = get_model_names(None, "All", "class", batch_key="source", n_top_genes=500)
    split = get_model_names("class", "Neuron", "subclass", batch_key="source", n_top_genes=500)
    assert top != split
