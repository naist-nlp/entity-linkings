import os
import sys
import tomllib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
    release = tomllib.load(f)["project"]["version"]

project = "entity-linkings"
author = "Yuya Sawada"
copyright = "2024, Yuya Sawada"
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinxarg.ext",
]

napoleon_google_docstring = True
napoleon_numpy_docstring = False
# The fields of a Config are written in its docstring, as Attributes
napoleon_use_ivar = False

autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_class_signature = "mixed"
autodoc_default_options = {
    "members": True,
    "show-inheritance": True,
}

html_theme = "sphinx_rtd_theme"
html_title = f"entity-linkings {release}"
