# Regime-switching CIR models for the Norwegian 3-month rate

Code for TMA4500 (NTNU, Department of Mathematical Sciences), by Ingrid Marie Bjerkenes Løvold.

The project asks how far a Markov-switching Cox–Ingersoll–Ross (MS-CIR) model with two or three regimes, following Zhou & Mamon (2012), captures changes in the dynamics of the Norwegian 3-month interest rate that a single-regime CIR model misses. This repository produces every estimate and numerical analysis.

## Layout

```
data/            2026IRdata.csv: daily Norwegian rates from 2000, in percent, dates day-first. (withheld in this repository)
mscir/           settings, output helpers, the fit cache and import_from
notebooks/       one notebook per step of the analysis, in order
results/
  fits/          the estimated models, one JSON file per model and sample
  figures/       every figure
  tables/        the LaTeX tables 
  numbers.json   the key numbers written by the notebooks
reproduce.py     runs every notebook in order
```

## Reproducing the results
To reproduce the results `data/2026IRdata.csv` needs to be replaced with the full file.

```
conda env create -f environment.yml
conda activate mscir
python reproduce.py            # a few minutes: uses the saved fits in results/fits/
python reproduce.py --refit    # re-estimates all models first, about 25 minutes more
```

The notebooks can also be opened and run one by one in order. A model is estimated the first time it is needed and stored in `results/fits/`. The stored fit is reused as long as the data, the settings in `mscir/config.py` and the priors are unchanged, and is re-estimated automatically when any of them change. To re-estimate a single model, use `ms.get_fit("M5", refit=True)` or `python -m mscir.fits --refit`.
