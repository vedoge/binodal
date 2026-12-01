# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

from __future__ import annotations

import os
import sys

# docs/source/conf.py -> repository root, so `model` and `plotting` import
# the same way they do for pytest (see pythonpath in pyproject.toml).
sys.path.insert(0, os.path.abspath("../.."))

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'Binodal'
copyright = '2026, Vedant Ganesh'
author = 'Vedant Ganesh'

version = '0.1.0'
release = '0.1.0'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.intersphinx',
    'sphinx.ext.viewcode',
    'sphinx.ext.mathjax',
    'sphinx.ext.todo',
    'sphinx_autodoc_typehints',
]

templates_path = ['_templates']
exclude_patterns = []

# -- Options for autodoc / autosummary ----------------------------------------
# https://www.sphinx-doc.org/en/master/usage/extensions/autodoc.html

# Docstrings follow the PEP 287 / Sphinx reST field-list convention (see
# CLAUDE.md), so no Napoleon (Google/NumPy style) extension is needed.
autodoc_default_options = {
    'members': True,
    'undoc-members': True,
    'show-inheritance': True,
    'member-order': 'bysource',
}
# `eos.py` inside `thermo/eos/`, `phase.py` inside `thermo/phase/`, and so on
# repeat their package's name, so fully-qualified names disambiguate them.
add_module_names = True
autosummary_generate = True
autoclass_content = 'class'

# Docstrings already give explicit `:type:` fields per the project's reST
# convention; only fall back to the signature's type hints where a docstring
# leaves a parameter's type undocumented.
autodoc_typehints = 'description'
autodoc_typehints_description_target = 'documented_params'
always_document_param_types = True

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'furo'
html_static_path = ['_static']

# -- Options for intersphinx extension ---------------------------------------
# https://www.sphinx-doc.org/en/master/usage/extensions/intersphinx.html#configuration

intersphinx_mapping = {
    'python': ('https://docs.python.org/3', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
    'scipy': ('https://docs.scipy.org/doc/scipy/', None),
}

# -- Options for todo extension ----------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/extensions/todo.html#configuration

todo_include_todos = True
