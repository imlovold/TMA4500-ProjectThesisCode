"""

Writing the figures, tables and key numbers to results/.

"""
import json

import numpy as np
import matplotlib.pyplot as plt

from .config import FIGURES, TABLES, RESULTS

NUMBERS = RESULTS / "numbers.json"

PLOT_STYLE = {"font.size": 10, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                "axes.spines.right": False, "savefig.bbox": "tight"}


def use_plot_style():
    plt.rcParams.update(PLOT_STYLE)


def save_fig(fig, name, dpi=300):
    """Save a figure as results/figures/<name>.png."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=dpi, bbox_inches="tight")
    print(f"saved results/figures/{name}.png")


def save_table(latex, name):
    """Save a table (the tabular environment) as results/tables/<name>.tex."""
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / f"{name}.tex").write_text(latex, encoding="utf-8")
    print(f"saved results/tables/{name}.tex")


def tabular(header, rows, align, midrules=()):
    """A booktabs tabular. header and each row are lists of cells (already formatted as LaTeX);
    midrules: indices of rows that get a \\midrule above them."""
    lines = [rf"\begin{{tabular}}{{{align}}}", r"    \toprule"]
    for h in ([header] if isinstance(header[0], str) else header):
        lines.append("    " + " & ".join(h) + r" \\")
    lines.append(r"    \midrule")
    for i, row in enumerate(rows):
        if i in midrules:
            lines.append(r"    \midrule")
        lines.append("    " + " & ".join(row) + r" \\")
    lines += [r"    \bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def fmt(x, digits=4, sign=False, missing="--"):
    """A number as LaTeX math, e.g. fmt(0.0325) -> $0.0325$; fmt(6e-13) -> $6 \\cdot 10^{-13}$."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return missing
    if x != 0 and (abs(x) < 10**-digits / 2 or abs(x) >= 1e6):
        mantissa, exponent = f"{x:.1e}".split("e")
        mantissa = mantissa.rstrip("0").rstrip(".")
        return rf"${mantissa} \cdot 10^{{{int(exponent)}}}$"
    return f"${x:{'+' if sign else ''}.{digits}f}$"


def record(key, value):
    """Store one key number in results/numbers.json."""
    numbers = json.loads(NUMBERS.read_text()) if NUMBERS.exists() else {}
    numbers[key] = float(value) if np.ndim(value) == 0 else [float(v) for v in np.ravel(value)]
    NUMBERS.parent.mkdir(parents=True, exist_ok=True)
    NUMBERS.write_text(json.dumps(numbers, indent=1, sort_keys=True))
    return value


def show_source(*functions):
    """Display the code of functions in a notebook, e.g. what get_fit runs to estimate a model."""
    import inspect
    from IPython.display import Markdown, display
    display(Markdown("```python\n" + "\n\n".join(inspect.getsource(f) for f in functions) + "```"))
