"""Sphinx configuration for dynagain documentation."""

import sys
from pathlib import Path

# Add src/ to sys.path so autodoc can find the package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

# -- Project information -----------------------------------------------------

project = "DynaGain"
html_title = "DynaGain"

# Read version and authors from pyproject.toml (single source of truth)
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib  # Python 3.10 fallback

_pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
with open(_pyproject, "rb") as f:
    _meta = tomllib.load(f)["project"]

release = _meta["version"]
_all_people = list({person["name"]: person for person in (_meta.get("authors", []) + _meta.get("maintainers", []))}.values())
author = " / ".join(a["name"] for a in _all_people)
copyright = f"2026, {author}"

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_autodoc_typehints",
    "sphinx_design",
    "myst_parser",
]

# Napoleon settings
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_include_init_with_doc = True
napoleon_include_private_with_doc = False
napoleon_include_special_with_doc = True
napoleon_use_admonition_for_notes = True
napoleon_use_param = True
napoleon_use_rtype = True
napoleon_attr_annotations = True

# Autodoc settings
autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_class_signature = "separated"

# Intersphinx mapping
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
}

# -- Options for HTML output -------------------------------------------------

html_theme = "pydata_sphinx_theme"

html_theme_options = {
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/goecidbn/dynagain",
            "icon": "fa-brands fa-github",
            "type": "fontawesome",
        },
    ],
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "header_links_before_dropdown": 6,
    "show_prev_next": True,
    "navigation_with_keys": True,
    "show_toc_level": 2,
}

html_static_path = []
templates_path = []

# Suppress warnings for missing references to external types
nitpicky = False
