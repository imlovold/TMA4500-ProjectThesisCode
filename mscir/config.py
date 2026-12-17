"""Settings shared by every notebook: data, time step, optimiser, paths and colours."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # the repository folder
DATA_CSV = ROOT / "data" / "2026IRdata.csv"         # daily Norwegian rates in percent
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"                       
TABLES = RESULTS / "tables"                         
FITS = RESULTS / "fits"                             # cached estimates, one JSON file per model and sample
CIR_MONTHLY_CSV = RESULTS / "cir_monthly.csv"     # the baseline CIR on each calendar month

TENOR = "3M"            
DT = 1 / 252            
TICK = 1e-4             # the quotes are whole basis points (decimals)

N_STARTS = 100          # number of random starting values from Zhou & Mamon
SEED = 2012             # for the random starting values

TEST_START = "2020-01-01"   # out of sample

# Colours
REGIME_COLORS = {1: "#2a78d6", 2: "#eb6834", 3: "#3a9e5c"}
ROLES = {1: ["single"], 2: ["calm", "volatile"], 3: ["quiet", "calm", "volatile"]}   # regimes ordered by sigma
ROLE_COLORS = {"single": "#52514e", "quiet": "#3a9e5c", "calm": "#2a78d6", "volatile": "#eb6834"}
PRIOR_COLOR, MUTED = "#52514e", "#8a8984"
