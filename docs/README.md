# Building the docs

```bash
uv run --group dev sphinx-build -b html docs/source docs/build
```

or, equivalently, `cd docs && uv run --group dev make html`. Output lands in
`docs/build/` (gitignored). Open `docs/build/index.html`.

`docs/source/api/*.rst` are `sphinx-apidoc` stubs, one per module, committed
so the toctree stays stable. Regenerate them after adding, removing, or
renaming a module -- e.g. a new EOS in `model/thermo/eos/`:

```bash
uv run --group dev sphinx-apidoc -f -e -M -T -o docs/source/api model
uv run --group dev sphinx-apidoc -f -e -M -T -P -o docs/source/api plotting
```

(`-P` includes `plotting`'s private modules, such as `_optional.py`, which
carry real docstrings; `model` has none to include.)

Docstrings follow the PEP 287 / Sphinx reST field-list convention from
`CLAUDE.md`, so no Napoleon (Google/NumPy docstring style) extension is
configured -- writing one in Google or NumPy style will render as a plain
paragraph, not a parameter list.
