---
title: Installation
description: Create a Python environment and install template-python.
---

Install the package and its requirements with uv:

```bash
uv sync
```

Run the code with:

```bash
template-python
```

## Optional extras

| Extra  | Installs                                                |
| ------ | ------------------------------------------------------- |
| `test` | `pytest` and `coverage`                                 |
| `docs` | the notebook runner and griffe for the API reference    |
| `dev`  | formatters and linters, plus the `test` and `docs` extras |

```bash
uv sync --extra dev
```
