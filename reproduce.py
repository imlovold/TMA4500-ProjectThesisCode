"""Run every notebook, in order.

    python reproduce.py            run every notebook in notebooks/
    python reproduce.py --refit    first re-estimate every model (about 25 min), then as above

Run it with the conda env activated (see README.md). Figures go to results/figures/, LaTeX tables to
results/tables/ and the key numbers to results/numbers.json.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = ["3b_data", "4_1_model1_cir", "4_2_model2_mixture", "4_3_model3_priors", "4_4_model4_hamilton",
             "4_5_model5_three_regimes", "5a_model_comparison", "5b_regime_analysis"]


def run_notebooks():
    for name in NOTEBOOKS:
        print(f"running notebooks/{name}.ipynb ...", flush=True)
        subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                        "--ExecutePreprocessor.timeout=7200", f"{name}.ipynb"], cwd=ROOT / "notebooks", check=True)


if __name__ == "__main__":
    if "--refit" in sys.argv:
        subprocess.run([sys.executable, "-m", "mscir.fits", "--sample", "both", "--refit"], cwd=ROOT, check=True)
    run_notebooks()
