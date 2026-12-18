---
title: Installation
description: Install plasma-params from GitHub with uv.
---

In a project:

```bash
uv add "plasma-params @ git+https://github.com/max-models/plasma-params"
```

In an existing environment:

```bash
uv pip install "plasma-params @ git+https://github.com/max-models/plasma-params"
```

In a clone, for development:

```bash
uv sync --extra dev
```

## Optional extras

| Extra  | Installs                                                |
| ------ | ------------------------------------------------------- |
| `test` | `pytest`, coverage and cunumpy                          |
| `docs` | the notebook runner and griffe for the API reference    |
| `dev`  | formatters and linters, plus the `test` and `docs` extras |
