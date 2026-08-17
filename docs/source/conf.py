"""Sphinx configuration for petrou.

Everything below every ``automodule`` directive in ``api/*.rst`` is pulled
straight from the library's own NumPy-style docstrings — adding a new
public function with a docstring is enough for it to appear in the built
docs on the next build. Nothing here needs to change when the API grows.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath("../.."))

import petrou  # noqa: E402

project = "petrou"
author = "Enzo Passos Silva Ribeiro"
copyright = "2026, Enzo Passos Silva Ribeiro"
version = petrou.__version__
release = petrou.__version__

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.autosummary",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_autodoc_typehints",
]

autosummary_generate = True
autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
    "member-order": "bysource",
}
autodoc_typehints = "description"
autodoc_typehints_format = "short"

napoleon_numpy_docstring = True
napoleon_google_docstring = False
napoleon_use_rtype = False
napoleon_use_ivar = True  # avoids duplicate-object warnings: dataclasses'
# fields are already picked up by autodoc, so render napoleon's "Attributes"
# section as inline :ivar: fields instead of separate attribute directives.

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
}

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
