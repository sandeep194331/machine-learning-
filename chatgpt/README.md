# Diabetes model experiment

Run from this directory with Python 3.12:

```sh
python3 -m pip install -r requirements.txt
python3 main.py
```

The script reads `../data/MLNN_assignment_data_2026A.xlsx`, parses the
messy values and removes exact duplicate rows before modelling. It saves
`results_summary.json` with recovery and missing-token counts, model
settings, split shapes, metrics, confusion counts and test error profiles.

Four EDA plots and model diagnostic plots are saved as 300 DPI PNG files
in `figures/`. Model preprocessing, including zero masking, IQR age
clipping and Bayesian Ridge iterative imputation, is fitted inside the
cross-validation pipeline to prevent test leakage.
