"""Build the self-contained Kaggle notebook from src/ (run after editing src/)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("# Forecasting daily NO2 with Prophet + LSTM\n"
       "Hybrid model: Prophet learns trend and weekly pattern, an LSTM learns what is left over. "
       "Settings are chosen on the validation set only.\n\n"
       "**Kaggle setup:** *Add Input* → upload `AirQualityUCI.csv`, then *Run All*. "
       "A GPU is not needed."),
    code("import os\nos.makedirs('src', exist_ok=True)"),
    md("## 1. Source code\nThese cells write the same modules as the GitHub repository."),
]
for name in ["__init__", "config", "data", "models", "train", "evaluate", "pipeline", "plots"]:
    cells.append(code(f"%%writefile src/{name}.py\n" + (ROOT / "src" / f"{name}.py").read_text().rstrip()))
cells += [
    md("## 2. Run the experiment"),
    code("import glob, sys\nfrom pathlib import Path\nsys.path.insert(0, os.getcwd())\n"
         "from src import pipeline, plots\n\n"
         "found = glob.glob('/kaggle/input/**/AirQualityUCI.csv', recursive=True) "
         "+ glob.glob('../data/AirQualityUCI.csv')\n"
         "assert found, 'Add AirQualityUCI.csv as a notebook input'\n"
         "results = pipeline.run(found[0])\n"
         "out = Path('results')\n"
         "pipeline.save_metrics(results, out / 'metrics')\n"
         "plots.make_all(results, out / 'figures')"),
    md("## 3. Results"),
    code("results['metrics'].round(3)"),
    code("results['metrics_observed'].round(3)  # filled days excluded"),
    code("results['horizons'].round(3)"),
    md("## 4. Figures"),
    code("from IPython.display import Image, display\n"
         "for f in sorted(glob.glob('results/figures/*.png')):\n    display(Image(f, width=900))"),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {
    "name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, ROOT / "notebooks" / "kaggle_notebook.ipynb")
