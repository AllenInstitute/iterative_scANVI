# Configuration file for the Sphinx documentation builder.
# https://www.sphinx-doc.org/en/master/usage/configuration.html

project = "iterative_scANVI"
copyright = "2024, Allen Institute"
author = "Kyle J. Travaglini, Michael S. Cuoco"
release = "0.0.1"

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "myst_parser",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

# Prevent sphinx-build from importing heavy optional deps
autodoc_mock_imports = [
    "scvi",
    "torch",
    "anndata",
    "scanpy",
    "rapids_singlecell",
    "leidenalg",
    "louvain",
    "annoy",
    "brisc",
    "joblib",
    "scipy",
    "numpy",
    "pandas",
    "matplotlib",
    "seaborn",
]

autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
}

autosummary_generate = True

napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = False

# -- Cross-reference links ---------------------------------------------------

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "anndata": ("https://anndata.readthedocs.io/en/latest/", None),
    "scanpy": ("https://scanpy.readthedocs.io/en/latest/", None),
}

# -- HTML output -------------------------------------------------------------

html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]

html_theme_options = {
    "github_url": "https://github.com/AllenInstitute/iterative_scANVI",
    "icon_links": [
        {
            "name": "Allen Institute",
            "url": "https://alleninstitute.org",
            "icon": "fa-solid fa-flask",
        }
    ],
    "use_edit_page_button": True,
    "show_toc_level": 2,
    "navbar_end": ["navbar-icon-links"],
}

html_context = {
    "github_user": "AllenInstitute",
    "github_repo": "iterative_scANVI",
    "github_version": "main",
    "doc_path": "docs",
}

html_title = "iterative_scANVI"

# Suppress noisy RST warnings from existing docstrings that use **kwargs
# notation (parsed as RST bold by docutils).  Remove once docstrings are
# ported to NumPy/Google style.
suppress_warnings = ["docutils"]
