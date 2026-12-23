# Pruning notebook

`pruning.ipynb` is a place to try pruning methods without training anything. It needs the trained ensembles of section 5 of
the [main README](../README.md).

Make your own copy first. Git ignores the `runs/` folder, so nothing you do there ends up in a commit.

```bash
mkdir -p runs/notebook
cp -n notebooks/pruning.ipynb runs/notebook/pruning.ipynb
```

Then open it. This adds Jupyter for this one command and leaves the packages of the project as they are.

```bash
uv run --no-project --python .venv/bin/python --with jupyterlab --with matplotlib --with numpy==1.26.4 jupyter lab runs/notebook/pruning.ipynb
```

Run the cells from top to bottom with Shift+Enter. To stop Jupyter, press Ctrl+C in the terminal.
