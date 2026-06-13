## AdaBoost

Project for [Statistical Methods for Machine Learning](https://cesa-bianchi.di.unimi.it/MSA/index_25-26.html) course at Università degli Studi di Milano - Master degree in Computer Science (a.y. 2025/26).

## Abstract

TODO

## Project Structure

```
├── notebook.ipynb       # results and graphs
├── src/
│   ├── __init__.py
│   ├── data.py          # dataset
│   └── adaboost.py      # adaboost from scratch
├── uv.lock              # project metadata
└── pyproject.toml       # project metadata
```

## Run

Dependencies and venv managed by uv _(which is better than pip)_.

```bash
uv sync
uv run jupyter lab
```
