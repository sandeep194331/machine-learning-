# Diabetes screening: Random Forest vs XGBoost (F2-led)

Single-script study on the assignment spreadsheet. Missing a diabetic
patient costs more than a false alarm, so the headline metrics are the
**F2-score** (recall weighted twice as heavily as precision) and
**ROC-AUC**. The full suite is also reported: PR-AUC, recall, precision,
F1, balanced accuracy, MCC, accuracy and TN/FP/FN/TP counts.

## Run

```bash
pip install -r requirements.txt
python3 main.py
```

The data is read from `../data/MLNN_assignment_data_2026A.xlsx` (sheet
`Data`). A full run takes about 80 seconds on a laptop CPU and writes
`results_summary.json` plus 10 PNG figures (300 DPI, `cividis`) to
`figures/`. Two consecutive runs give byte-identical outputs.

## What the script does

1. **Parsing and recovery.** The sheet is read as raw objects with the
   blank first row skipped and the headers renamed. 722 text cells are
   recovered: 396 feature cells (quotes, units, comma decimals, the word
   "zero") and 326 outcome cells written in 10 different spellings,
   which are mapped to 0/1. 157 missing tokens (`?`, `N/A`, `null`,
   `-999` and similar) become NaN. Any value the parser does not
   recognise stops the run with an error.
2. **Deduplication.** 8 exact duplicate rows are dropped (776 to 768)
   before any split, and the script asserts none remain.
3. **EDA (descriptive copy only).** A separate copy with biological
   zeros and ages outside 0 to 120 shown as missing feeds four charts. It
   never reaches a model.
4. **Splits.** Stratified 85/15 and 70/30 splits, `random_state=2026`.
   The script counts test rows that also appear in the training part and
   asserts the count is 0.
5. **Leak-free pipeline.** Every learned step is fitted only on the
   training part (and on the training folds during CV):
   - `BiologicalZeroMasker`: zeros in Glucose, BloodPressure,
     SkinThickness, Insulin and BMI become NaN.
   - `AgeIQRClipper`: learns Q1, Q3 and the 1.5 x IQR fences of Age in
     `fit()` and clips in `transform()`. The lower fence is floored at 0
     because an age cannot be negative. On both splits the fences are
     0 and 66.5, so the impossible ages 500 and -25 become 66.5 and 0.
     Real ages above 66.5 are clipped too, which is a known cost of the
     IQR rule.
   - `IterativeImputer(BayesianRidge(), max_iter=15, random_state=2026)`.
   - `RandomForestClassifier` or `XGBClassifier`.
6. **Models and tuning.** Each model runs with library defaults (only the
   seed fixed) and tuned with `GridSearchCV` (16 candidates per model,
   `StratifiedKFold(10, shuffle=True, random_state=2026)`, `n_jobs=1`,
   refit on `make_scorer(fbeta_score, beta=2)`). CV also records
   ROC-AUC, PR-AUC and recall, so the JSON stores CV-minus-test gaps for
   F2 and ROC-AUC.
7. **Diagnostics.** Paired confusion matrices, XGBoost log-loss curves,
   Random Forest inner-validation F2 and out-of-bag error against tree
   count, built-in and test permutation importance (ROC-AUC drop), and
   per-cell (TN/FP/FN/TP) observed feature means. The means are taken
   before imputation and list their observed denominators.

Convergence curves use an inner 80/20 hold-out taken from the training
part only, so the test rows are never used for diagnostics.

## Hyperparameter grids

| Model | Grid |
|---|---|
| Random Forest | `n_estimators` 150/300, `max_depth` 5/10, `min_samples_leaf` 1/4, `class_weight` None/balanced_subsample |
| XGBoost | `n_estimators` 150/300, `max_depth` 2/4, `learning_rate` 0.03/0.1, `scale_pos_weight` 1.0/1.85 (about the negative:positive ratio) |

## Figures

| File | Content |
|---|---|
| `eda_1_class_split_stacked.png` | Stacked class counts: all rows, plus train and test for each split |
| `eda_2_histogram_rug_grid.png` | Histogram + rug per feature by outcome |
| `eda_3_pearson_lower_triangle.png` | Pearson lower-triangle heatmap |
| `eda_4_glucose_bmi_scatter.png` | Glucose vs BMI by outcome |
| `confusion_tuned_paired.png` | Tuned RF and XGBoost on 85/15 and 70/30 |
| `cv_vs_test_paired.png` | CV mean vs test for F2 and ROC-AUC |
| `convergence_xgboost_logloss.png` | Inner train/validation log-loss by round |
| `convergence_random_forest.png` | Inner-validation F2 and OOB error by tree count |
| `feature_importance_85_15.png`, `feature_importance_70_30.png` | Built-in and permutation importance |

## Note on warnings

On macOS with Accelerate BLAS, `BayesianRidge.predict` raises false
"divide by zero / overflow in matmul" RuntimeWarnings. The imputed values
were checked: they are all finite and match an `einsum` recomputation to
about 1e-13. The script mutes only that message from that module.
