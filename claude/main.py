"""Diabetes screening with Random Forest and XGBoost (F2-led evaluation).

Pipeline overview
-----------------
1. Parse the messy spreadsheet: rescue every numeric value stored as text
   (units, comma decimals, quotes, the word "zero"), turn the missing
   tokens into NaN and map the ten outcome spellings onto 0/1.
2. Drop the exact duplicate rows (776 -> 768) before any split.
3. Draw four descriptive EDA charts from a separate, read-only copy.
4. For each stratified split (85/15 and 70/30, seed 2026) fit a
   ``Pipeline`` whose every learned step only ever sees training rows:
   biological-zero masker -> train-only IQR Age clipper ->
   IterativeImputer(BayesianRidge) -> classifier.
5. Compare default and GridSearchCV-tuned models (10-fold stratified CV,
   F2 refit) on the held-out test rows and save diagnostics.

Run ``python3 main.py`` from this folder. Outputs: ``figures/*.png`` and
``results_summary.json``.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import BayesianRidge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    log_loss,
    make_scorer,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class ExperimentConfig:
    """Every fixed choice of the experiment in one typed place."""

    seed: int = 2026
    data_path: Path = HERE.parent / "data" / "MLNN_assignment_data_2026A.xlsx"
    sheet: str = "Data"
    splits: tuple[tuple[str, float], ...] = (("85/15", 0.15), ("70/30", 0.30))
    cv_folds: int = 10
    f_beta: float = 2.0
    imputer_max_iter: int = 15
    iqr_multiplier: float = 1.5
    age_floor: float = 0.0
    inner_holdout: float = 0.20
    perm_repeats: int = 20
    palette: str = "cividis"
    dpi: int = 300
    figures_dir: Path = HERE / "figures"
    results_path: Path = HERE / "results_summary.json"


CFG = ExperimentConfig()

COLUMN_MAP = {
    "Pregnancies ": "Pregnancies",
    "glucose_level (mg/dL)": "Glucose",
    "Blood Pressure": "BloodPressure",
    "SKIN_THICKNESS": "SkinThickness",
    "Insulin (mu U/ml)": "Insulin",
    "BMI": "BMI",
    "Diabetes_Pedigree_Func": "DiabetesPedigreeFunction",
    " Age ": "Age",
    "Outcome / Target": "Outcome",
}
FEATURES: list[str] = [c for c in COLUMN_MAP.values() if c != "Outcome"]
TARGET = "Outcome"
BIOLOGICAL_ZERO_COLS = (
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
)
MISSING_TOKENS = frozenset(
    {"?", "n/a", "na", "null", "none", "missing", "-999", ""}
)
OUTCOME_SPELLINGS = {
    "1": 1,
    "yes": 1,
    "pos": 1,
    "positive": 1,
    "true": 1,
    "0": 0,
    "no": 0,
    "neg": 0,
    "negative": 0,
    "false": 0,
}
UNIT_SUFFIX = r"\s*(mg/dl|mmhg|kg/m2)$"

F2_SCORER = make_scorer(fbeta_score, beta=CFG.f_beta)
CV_SCORING = {
    "f2": F2_SCORER,
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "recall": "recall",
}

# Independent compact grids: 16 candidates per model, 10 folds each.
PARAM_GRID: dict[str, dict[str, list[Any]]] = {
    "RandomForest": {
        "model__n_estimators": [150, 300],
        "model__max_depth": [5, 10],
        "model__min_samples_leaf": [1, 4],
        "model__class_weight": [None, "balanced_subsample"],
    },
    "XGBoost": {
        "model__n_estimators": [150, 300],
        "model__max_depth": [2, 4],
        "model__learning_rate": [0.03, 0.1],
        "model__scale_pos_weight": [1.0, 1.85],
    },
}


# ---------------------------------------------------------------------------
# 1. Parsing and recovery
# ---------------------------------------------------------------------------
@dataclass
class ColumnLog:
    """How one column's cells were resolved."""

    numeric_cells: int = 0
    recovered_text_cells: int = 0
    missing_tokens: int = 0
    missing_token_breakdown: dict[str, int] = field(default_factory=dict)
    text_variants: dict[str, int] = field(default_factory=dict)


def _is_real_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def load_sheet(cfg: ExperimentConfig = CFG) -> pd.DataFrame:
    """Read the raw sheet as objects; row 1 is blank, headers on row 2."""
    raw = pd.read_excel(
        cfg.data_path,
        sheet_name=cfg.sheet,
        header=1,
        dtype=object,
        keep_default_na=False,
    )
    unknown = set(raw.columns) - set(COLUMN_MAP)
    if unknown:
        raise KeyError(f"Unexpected columns: {sorted(unknown)}")
    return raw.rename(columns=COLUMN_MAP)[list(COLUMN_MAP.values())]


def parse_feature(column: pd.Series) -> tuple[pd.Series, ColumnLog]:
    """Convert one raw feature column to float, logging each cell type.

    Text cells are either missing tokens (NaN) or numbers wrapped in
    quotes, units, comma decimals or the word "zero". Anything else
    raises instead of being dropped quietly.
    """
    numeric = column.map(_is_real_number)
    text = column[~numeric].astype(str).str.strip()
    is_token = text.str.lower().isin(MISSING_TOKENS)
    cleaned = (
        text[~is_token]
        .str.strip("\"'")
        .str.replace(UNIT_SUFFIX, "", case=False, regex=True)
        .str.replace(",", ".", regex=False)
        .str.replace(r"^zero$", "0", case=False, regex=True)
    )
    recovered = pd.to_numeric(cleaned, errors="raise")

    values = pd.Series(np.nan, index=column.index, dtype=float)
    values[numeric] = column[numeric].astype(float)
    values[recovered.index] = recovered
    sentinel = values.eq(-999)
    values[sentinel] = np.nan

    breakdown = text[is_token].value_counts().to_dict()
    if sentinel.any():
        breakdown["-999 (numeric)"] = int(sentinel.sum())
    log = ColumnLog(
        numeric_cells=int(numeric.sum() - sentinel.sum()),
        recovered_text_cells=len(recovered),
        missing_tokens=int(is_token.sum() + sentinel.sum()),
        missing_token_breakdown={
            str(k): int(v) for k, v in sorted(breakdown.items())
        },
    )
    return values, log


def parse_outcome(column: pd.Series) -> tuple[pd.Series, ColumnLog]:
    """Map every outcome spelling onto an integer 0/1 label."""
    numeric = column.map(_is_real_number)
    words = column[~numeric].astype(str).str.strip().str.lower()
    unknown = sorted(set(words) - set(OUTCOME_SPELLINGS))
    if unknown:
        raise ValueError(f"Unmapped outcome spellings: {unknown}")
    labels = pd.Series(0, index=column.index, dtype=int)
    labels[numeric] = column[numeric].astype(int)
    labels[words.index] = words.map(OUTCOME_SPELLINGS).astype(int)
    variants = column[~numeric].map(repr).value_counts()
    log = ColumnLog(
        numeric_cells=int(numeric.sum()),
        recovered_text_cells=len(words),
        text_variants={k: int(v) for k, v in sorted(variants.items())},
    )
    return labels, log


def parse_frame(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Parse all columns and return the clean frame plus a recovery log."""
    clean = pd.DataFrame(index=raw.index)
    logs: dict[str, ColumnLog] = {}
    for col in FEATURES:
        clean[col], logs[col] = parse_feature(raw[col])
    clean[TARGET], logs[TARGET] = parse_outcome(raw[TARGET])

    feature_rec = sum(logs[c].recovered_text_cells for c in FEATURES)
    target_rec = logs[TARGET].recovered_text_cells
    report = {
        "per_column": {c: asdict(log) for c, log in logs.items()},
        "recovered_feature_cells": feature_rec,
        "recovered_target_cells": target_rec,
        "recovered_total_cells": feature_rec + target_rec,
        "missing_tokens_total": sum(
            log.missing_tokens for log in logs.values()
        ),
        "outcome_text_variants": len(logs[TARGET].text_variants),
    }
    return clean, report


def deduplicate(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop exact duplicate rows and prove none remain."""
    before = len(frame)
    unique = frame.drop_duplicates(keep="first").reset_index(drop=True)
    remaining = int(unique.duplicated().sum())
    assert remaining == 0, "duplicates survived deduplication"
    return unique, {
        "rows_before": before,
        "rows_after": len(unique),
        "duplicates_removed": before - len(unique),
        "duplicates_remaining": remaining,
    }


def data_quality(frame: pd.DataFrame) -> dict[str, Any]:
    """Count zeros and implausible ages on the deduplicated rows."""
    return {
        "missing_after_parsing": {
            c: int(frame[c].isna().sum()) for c in FEATURES
        },
        "biological_zeros": {
            c: int(frame[c].eq(0).sum()) for c in BIOLOGICAL_ZERO_COLS
        },
        "ages_outside_0_120": sorted(
            float(a) for a in frame["Age"][~frame["Age"].between(0, 120)]
        ),
        "class_counts": {
            str(k): int(v)
            for k, v in frame[TARGET].value_counts().sort_index().items()
        },
    }


# ---------------------------------------------------------------------------
# 2. Leak-free preprocessing transformers
# ---------------------------------------------------------------------------
class BiologicalZeroMasker(BaseEstimator, TransformerMixin):
    """Replace physiologically impossible zeros with NaN (stateless)."""

    def __init__(self, columns: tuple[str, ...] = BIOLOGICAL_ZERO_COLS):
        self.columns = columns

    def fit(self, X: pd.DataFrame, y: Any = None) -> BiologicalZeroMasker:
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        cols = list(self.columns)
        out[cols] = out[cols].mask(out[cols].eq(0))
        return out


class AgeIQRClipper(BaseEstimator, TransformerMixin):
    """Clip Age to Tukey fences learned from the training fold only.

    ``fit`` stores Q1, Q3, IQR and the ``multiplier * IQR`` fences from
    the rows it is given; ``transform`` clips any rows to those stored
    fences. The lower fence is floored at ``floor`` because an age can
    never be negative.
    """

    def __init__(
        self,
        column: str = "Age",
        multiplier: float = CFG.iqr_multiplier,
        floor: float = CFG.age_floor,
    ):
        self.column = column
        self.multiplier = multiplier
        self.floor = floor

    def fit(self, X: pd.DataFrame, y: Any = None) -> AgeIQRClipper:
        ages = X[self.column].dropna()
        self.q1_ = float(ages.quantile(0.25))
        self.q3_ = float(ages.quantile(0.75))
        self.iqr_ = self.q3_ - self.q1_
        self.raw_lower_ = self.q1_ - self.multiplier * self.iqr_
        self.lower_ = max(self.raw_lower_, self.floor)
        self.upper_ = self.q3_ + self.multiplier * self.iqr_
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        out[self.column] = out[self.column].clip(self.lower_, self.upper_)
        return out

    def fences(self) -> dict[str, float]:
        return {
            "q1": self.q1_,
            "q3": self.q3_,
            "iqr": self.iqr_,
            "raw_lower_fence": self.raw_lower_,
            "applied_lower_fence": self.lower_,
            "upper_fence": self.upper_,
        }


def make_pipeline(model: BaseEstimator, seed: int = CFG.seed) -> Pipeline:
    """Masker -> Age clipper -> Bayesian iterative imputer -> model."""
    imputer = IterativeImputer(
        estimator=BayesianRidge(),
        max_iter=CFG.imputer_max_iter,
        random_state=seed,
    )
    return Pipeline(
        [
            ("zero_mask", BiologicalZeroMasker()),
            ("age_clip", AgeIQRClipper()),
            ("impute", imputer),
            ("model", model),
        ]
    )


def default_models(seed: int = CFG.seed) -> dict[str, BaseEstimator]:
    """Library-default classifiers (only the seed and threads fixed)."""
    return {
        "RandomForest": RandomForestClassifier(random_state=seed, n_jobs=1),
        "XGBoost": XGBClassifier(
            random_state=seed, n_jobs=1, eval_metric="logloss"
        ),
    }


# ---------------------------------------------------------------------------
# 3. Metrics
# ---------------------------------------------------------------------------
METRIC_ORDER = (
    "f2",
    "roc_auc",
    "pr_auc",
    "recall",
    "precision",
    "f1",
    "balanced_accuracy",
    "mcc",
    "accuracy",
)


def score_predictions(y_true, y_pred, y_prob) -> dict[str, Any]:
    """Full metric suite (F2 and ROC-AUC lead) plus confusion counts."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    scores = {
        "f2": fbeta_score(y_true, y_pred, beta=CFG.f_beta, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
    }
    out: dict[str, Any] = {k: round(float(scores[k]), 4) for k in METRIC_ORDER}
    out["confusion"] = {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    return out


def score_fitted(pipe: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict:
    return score_predictions(y, pipe.predict(X), pipe.predict_proba(X)[:, 1])


def cv_means(cv_result: dict, prefix: str = "test_") -> dict[str, float]:
    return {
        k: round(float(np.mean(cv_result[f"{prefix}{k}"])), 4)
        for k in CV_SCORING
    }


def gaps(cv: dict[str, float], test: dict[str, Any]) -> dict[str, float]:
    """CV mean minus test score (positive = optimistic CV estimate)."""
    return {k: round(cv[k] - test[k], 4) for k in ("f2", "roc_auc")}


# ---------------------------------------------------------------------------
# 4. One split end to end
# ---------------------------------------------------------------------------
@dataclass
class SplitRun:
    """Everything one split produces, kept for figures and the summary."""

    label: str
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    tuned: dict[str, Pipeline] = field(default_factory=dict)
    record: dict[str, Any] = field(default_factory=dict)


def split_crossings(X_train, y_train, X_test, y_test) -> dict[str, int]:
    """Count test rows that also appear in train (full row / features)."""
    train_rows = set(map(tuple, pd.concat([X_train, y_train], axis=1).values))
    test_rows = list(map(tuple, pd.concat([X_test, y_test], axis=1).values))
    train_feats = set(map(tuple, X_train.values))
    return {
        "test_rows_in_train_exact": sum(r in train_rows for r in test_rows),
        "test_rows_in_train_features_only": sum(
            tuple(r) in train_feats for r in X_test.values
        ),
    }


def run_split(data: pd.DataFrame, label: str, test_size: float) -> SplitRun:
    """Split, then baseline and tune both models on training rows only."""
    X, y = data[FEATURES], data[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=CFG.seed
    )
    run = SplitRun(label, X_tr, X_te, y_tr, y_te)
    crossings = split_crossings(X_tr, y_tr, X_te, y_te)
    assert crossings["test_rows_in_train_exact"] == 0
    folds = StratifiedKFold(
        n_splits=CFG.cv_folds, shuffle=True, random_state=CFG.seed
    )

    run.record = {
        "test_size": test_size,
        "n_train": len(X_tr),
        "n_test": len(X_te),
        "train_class_counts": {
            str(k): int(v) for k, v in y_tr.value_counts().sort_index().items()
        },
        "test_class_counts": {
            str(k): int(v) for k, v in y_te.value_counts().sort_index().items()
        },
        "crossings": crossings,
        "models": {},
    }

    for name, model in default_models().items():
        print(f"  [{label}] {name}: baseline CV + grid search")
        base = make_pipeline(model)
        base_cv = cross_validate(
            base, X_tr, y_tr, cv=folds, scoring=CV_SCORING, n_jobs=1
        )
        base.fit(X_tr, y_tr)
        base_test = score_fitted(base, X_te, y_te)
        base_cv_mean = cv_means(base_cv)

        search = GridSearchCV(
            make_pipeline(clone(model)),
            PARAM_GRID[name],
            scoring=CV_SCORING,
            refit="f2",
            cv=folds,
            n_jobs=1,
            return_train_score=False,
        )
        search.fit(X_tr, y_tr)
        best = search.best_estimator_
        run.tuned[name] = best
        idx = search.best_index_
        tuned_cv = {
            k: round(float(search.cv_results_[f"mean_test_{k}"][idx]), 4)
            for k in CV_SCORING
        }
        tuned_test = score_fitted(best, X_te, y_te)

        run.record["models"][name] = {
            "baseline": {
                "cv_mean": base_cv_mean,
                "train_refit": score_fitted(base, X_tr, y_tr),
                "test": base_test,
                "cv_minus_test": gaps(base_cv_mean, base_test),
            },
            "tuned": {
                "grid_candidates": len(search.cv_results_["params"]),
                "best_params": {
                    k.replace("model__", ""): v
                    for k, v in search.best_params_.items()
                },
                "cv_mean": tuned_cv,
                "cv_f2_std": round(
                    float(search.cv_results_["std_test_f2"][idx]), 4
                ),
                "train_refit": score_fitted(best, X_tr, y_tr),
                "test": tuned_test,
                "cv_minus_test": gaps(tuned_cv, tuned_test),
                "age_fences": best.named_steps["age_clip"].fences(),
            },
        }
    return run


# ---------------------------------------------------------------------------
# 5. EDA figures (descriptive copy only, never fed to a model)
# ---------------------------------------------------------------------------
def palette(n: int) -> list:
    """n evenly spaced cividis colours, avoiding the faint extremes."""
    return list(plt.get_cmap(CFG.palette)(np.linspace(0.12, 0.85, n)))


def save(fig: plt.Figure, name: str) -> str:
    CFG.figures_dir.mkdir(parents=True, exist_ok=True)
    path = CFG.figures_dir / name
    fig.savefig(path, dpi=CFG.dpi, bbox_inches="tight", metadata={})
    plt.close(fig)
    return f"figures/{name}"


def descriptive_copy(data: pd.DataFrame) -> pd.DataFrame:
    """Readable EDA view: zeros and ages outside 0-120 shown as missing."""
    view = data.copy()
    cols = list(BIOLOGICAL_ZERO_COLS)
    view[cols] = view[cols].mask(view[cols].eq(0))
    view["Age"] = view["Age"].where(view["Age"].between(0, 120))
    return view


def eda_class_split(data: pd.DataFrame, runs: list[SplitRun]) -> str:
    rows = [("All rows (n=768)", data[TARGET])]
    for run in runs:
        rows.append((f"{run.label} train", run.y_train))
        rows.append((f"{run.label} test", run.y_test))
    labels = [r[0] for r in rows][::-1]
    counts = np.array(
        [[int((s == 0).sum()), int((s == 1).sum())] for _, s in rows]
    )[::-1]
    neg_c, pos_c = palette(2)

    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.barh(labels, counts[:, 0], color=neg_c, label="No diabetes (0)")
    ax.barh(
        labels,
        counts[:, 1],
        left=counts[:, 0],
        color=pos_c,
        label="Diabetes (1)",
    )
    for i, (neg, pos) in enumerate(counts):
        total = neg + pos
        ax.text(neg / 2, i, f"{neg}", va="center", ha="center", color="white")
        ax.text(
            neg + pos / 2, i, f"{pos}", va="center", ha="center", color="black"
        )
        ax.text(
            total + 8,
            i,
            f"{pos / total:.1%} positive",
            va="center",
            fontsize=9,
        )
    ax.set_xlim(0, counts.sum(axis=1).max() * 1.22)
    ax.set_xlabel("Patients")
    ax.set_title("Class split: full data and stratified train/test parts")
    ax.legend(loc="lower right", frameon=False)
    sns.despine(ax=ax)
    return save(fig, "eda_1_class_split_stacked.png")


def eda_hist_rug(view: pd.DataFrame) -> str:
    colours = dict(zip([0, 1], palette(2)))
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    for ax, col in zip(axes.ravel(), FEATURES):
        for cls, colour in colours.items():
            vals = view.loc[view[TARGET] == cls, col].dropna()
            ax.hist(
                vals,
                bins=22,
                color=colour,
                alpha=0.55,
                density=True,
                label=f"Outcome {cls}",
            )
            sns.rugplot(
                x=vals, ax=ax, color=colour, height=0.05, alpha=0.5, lw=0.6
            )
        observed = int(view[col].notna().sum())
        ax.set_title(f"{col} (observed n={observed})", fontsize=10)
        ax.set_ylabel("Density")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(
        "Feature distributions by outcome (histogram + rug, "
        "zeros and impossible ages excluded)",
        y=1.01,
    )
    fig.tight_layout()
    return save(fig, "eda_2_histogram_rug_grid.png")


def eda_pearson(view: pd.DataFrame) -> str:
    corr = view[FEATURES + [TARGET]].corr(method="pearson")
    upper = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(8.5, 7))
    sns.heatmap(
        corr,
        mask=upper,
        cmap=CFG.palette,
        vmin=-1,
        vmax=1,
        annot=True,
        fmt=".2f",
        square=True,
        linewidths=0.5,
        cbar_kws={"label": "Pearson r", "shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Pearson correlation, lower triangle (pairwise observed)")
    return save(fig, "eda_3_pearson_lower_triangle.png")


def eda_glucose_bmi(view: pd.DataFrame) -> str:
    sub = view.dropna(subset=["Glucose", "BMI"])
    colours = palette(2)
    fig, ax = plt.subplots(figsize=(8, 6))
    for cls, marker in ((0, "o"), (1, "^")):
        part = sub[sub[TARGET] == cls]
        ax.scatter(
            part["Glucose"],
            part["BMI"],
            s=26,
            marker=marker,
            color=colours[cls],
            alpha=0.7,
            edgecolor="white",
            linewidth=0.4,
            label=f"Outcome {cls} (n={len(part)})",
        )
    ax.set_xlabel("Glucose (mg/dL)")
    ax.set_ylabel("BMI (kg/m2)")
    ax.set_title("Glucose vs BMI by outcome (rows with both observed)")
    ax.legend(frameon=False)
    sns.despine(ax=ax)
    return save(fig, "eda_4_glucose_bmi_scatter.png")


# ---------------------------------------------------------------------------
# 6. Model diagnostics
# ---------------------------------------------------------------------------
def plot_paired_confusions(runs: list[SplitRun]) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for r, run in enumerate(runs):
        for c, name in enumerate(("RandomForest", "XGBoost")):
            ax = axes[r, c]
            pred = run.tuned[name].predict(run.X_test)
            cm = confusion_matrix(run.y_test, pred, labels=[0, 1])
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap=CFG.palette,
                cbar=False,
                square=True,
                xticklabels=["Pred 0", "Pred 1"],
                yticklabels=["True 0", "True 1"],
                annot_kws={"size": 14},
                ax=ax,
            )
            test = run.record["models"][name]["tuned"]["test"]
            ax.set_title(
                f"{run.label} | tuned {name}\n"
                f"F2={test['f2']:.3f}  ROC-AUC={test['roc_auc']:.3f}"
            )
    fig.suptitle("Tuned models on held-out test rows", y=1.0)
    fig.tight_layout()
    return save(fig, "confusion_tuned_paired.png")


def inner_split(run: SplitRun):
    """Hold out part of the training rows for convergence curves only."""
    return train_test_split(
        run.X_train,
        run.y_train,
        test_size=CFG.inner_holdout,
        stratify=run.y_train,
        random_state=CFG.seed,
    )


def xgb_logloss_curve(run: SplitRun, rounds: int = 600) -> dict[str, Any]:
    """Train/validation log-loss per boosting round on an inner split."""
    X_fit, X_val, y_fit, y_val = inner_split(run)
    prep = clone(run.tuned["XGBoost"][:-1]).fit(X_fit, y_fit)
    params = run.tuned["XGBoost"].named_steps["model"].get_params()
    params.update(n_estimators=rounds, eval_metric="logloss")
    model = XGBClassifier(**params)
    model.fit(
        prep.transform(X_fit),
        y_fit,
        eval_set=[
            (prep.transform(X_fit), y_fit),
            (prep.transform(X_val), y_val),
        ],
        verbose=False,
    )
    hist = model.evals_result()
    val = np.asarray(hist["validation_1"]["logloss"])
    best_round = int(np.argmin(val)) + 1
    return {
        "train": hist["validation_0"]["logloss"],
        "validation": val.tolist(),
        "best_round": best_round,
        "best_validation_logloss": round(float(val.min()), 4),
        "tuned_n_estimators": int(
            run.tuned["XGBoost"].named_steps["model"].n_estimators
        ),
    }


def rf_tree_curve(run: SplitRun) -> dict[str, Any]:
    """Inner-validation F2 and out-of-bag error as trees are added."""
    X_fit, X_val, y_fit, y_val = inner_split(run)
    prep = clone(run.tuned["RandomForest"][:-1]).fit(X_fit, y_fit)
    Xf, Xv = prep.transform(X_fit), prep.transform(X_val)
    params = run.tuned["RandomForest"].named_steps["model"].get_params()
    params.update(oob_score=True)
    trees, f2s, oob_err, val_loss = [], [], [], []
    for n in range(25, 501, 25):
        # A fresh forest per size: warm_start would reuse bootstrap
        # weights that "balanced_subsample" is not designed for.
        forest = RandomForestClassifier(**{**params, "n_estimators": n})
        forest.fit(Xf, y_fit)
        prob = forest.predict_proba(Xv)[:, 1]
        trees.append(n)
        f2s.append(
            round(float(fbeta_score(y_val, prob >= 0.5, beta=CFG.f_beta)), 4)
        )
        oob_err.append(round(1.0 - float(forest.oob_score_), 4))
        val_loss.append(round(float(log_loss(y_val, prob)), 4))
    return {
        "trees": trees,
        "validation_f2": f2s,
        "oob_error": oob_err,
        "validation_logloss": val_loss,
        "tuned_n_estimators": int(
            run.tuned["RandomForest"].named_steps["model"].n_estimators
        ),
    }


def plot_xgb_convergence(curves: dict[str, dict]) -> str:
    colours = palette(2)
    fig, axes = plt.subplots(1, len(curves), figsize=(13, 4.8), sharey=True)
    for ax, (label, cur) in zip(np.atleast_1d(axes), curves.items()):
        x = np.arange(1, len(cur["train"]) + 1)
        ax.plot(x, cur["train"], color=colours[0], label="Inner train")
        ax.plot(
            x, cur["validation"], color=colours[1], label="Inner validation"
        )
        ax.axvline(cur["best_round"], ls="--", color="grey", lw=1)
        ax.axvline(cur["tuned_n_estimators"], ls=":", color="black", lw=1)
        ax.set_title(
            f"{label}: best val round {cur['best_round']} "
            f"(tuned uses {cur['tuned_n_estimators']})"
        )
        ax.set_xlabel("Boosting round")
        ax.legend(frameon=False)
    np.atleast_1d(axes)[0].set_ylabel("Log-loss")
    fig.suptitle("XGBoost convergence with tuned settings", y=1.02)
    fig.tight_layout()
    return save(fig, "convergence_xgboost_logloss.png")


def plot_rf_convergence(curves: dict[str, dict]) -> str:
    colours = palette(2)
    fig, axes = plt.subplots(1, len(curves), figsize=(13, 4.8))
    for ax, (label, cur) in zip(np.atleast_1d(axes), curves.items()):
        ax.plot(
            cur["trees"],
            cur["validation_f2"],
            "o-",
            ms=3,
            color=colours[0],
            label="Inner-validation F2",
        )
        twin = ax.twinx()
        twin.plot(
            cur["trees"],
            cur["oob_error"],
            "s--",
            ms=3,
            color=colours[1],
            label="OOB error",
        )
        twin.grid(False)
        ax.axvline(cur["tuned_n_estimators"], ls=":", color="black", lw=1)
        ax.set_xlabel("Number of trees")
        ax.set_ylabel("F2 (inner validation)")
        twin.set_ylabel("Out-of-bag error")
        ax.set_title(f"{label}: Random Forest vs number of trees")
        handles = ax.get_legend_handles_labels()
        twin_h = twin.get_legend_handles_labels()
        ax.legend(
            handles[0] + twin_h[0],
            handles[1] + twin_h[1],
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.14),
            ncol=2,
        )
    fig.tight_layout()
    return save(fig, "convergence_random_forest.png")


def importances(run: SplitRun) -> dict[str, dict[str, Any]]:
    """Built-in and test-set permutation importance for tuned models."""
    out = {}
    for name, pipe in run.tuned.items():
        perm = permutation_importance(
            pipe,
            run.X_test,
            run.y_test,
            scoring="roc_auc",
            n_repeats=CFG.perm_repeats,
            random_state=CFG.seed,
            n_jobs=1,
        )
        builtin = pipe.named_steps["model"].feature_importances_
        out[name] = {
            "builtin": {
                f: round(float(v), 4) for f, v in zip(FEATURES, builtin)
            },
            "permutation_roc_auc_mean": {
                f: round(float(v), 4)
                for f, v in zip(FEATURES, perm.importances_mean)
            },
            "permutation_roc_auc_std": {
                f: round(float(v), 4)
                for f, v in zip(FEATURES, perm.importances_std)
            },
        }
    return out


def plot_importances(label: str, imp: dict[str, dict]) -> str:
    colours = palette(2)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for r, name in enumerate(("RandomForest", "XGBoost")):
        builtin = pd.Series(imp[name]["builtin"]).sort_values()
        perm = pd.Series(imp[name]["permutation_roc_auc_mean"])
        perm_sd = pd.Series(imp[name]["permutation_roc_auc_std"])
        order = perm.sort_values().index
        axes[r, 0].barh(builtin.index, builtin.values, color=colours[0])
        axes[r, 0].set_title(f"{name}: built-in importance")
        axes[r, 1].barh(
            order,
            perm[order].values,
            xerr=perm_sd[order].values,
            color=colours[1],
            ecolor="grey",
        )
        axes[r, 1].axvline(0, color="black", lw=0.8)
        axes[r, 1].set_title(
            f"{name}: test permutation importance (ROC-AUC drop)"
        )
    fig.suptitle(f"Feature importance, tuned models, {label} split", y=1.0)
    fig.tight_layout()
    tag = label.replace("/", "_")
    return save(fig, f"feature_importance_{tag}.png")


def plot_cv_vs_test(runs: list[SplitRun]) -> str:
    """Paired bars: CV mean vs test score for F2 and ROC-AUC."""
    rows = []
    for run in runs:
        for name, rec in run.record["models"].items():
            for stage in ("baseline", "tuned"):
                for metric in ("f2", "roc_auc"):
                    rows.append(
                        {
                            "model": f"{run.label}\n{name}\n{stage}",
                            "metric": metric,
                            "CV mean": rec[stage]["cv_mean"][metric],
                            "Test": rec[stage]["test"][metric],
                        }
                    )
    frame = pd.DataFrame(rows)
    colours = palette(2)
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.2), sharex=True)
    for ax, metric in zip(axes, ("f2", "roc_auc")):
        part = frame[frame["metric"] == metric].reset_index(drop=True)
        x = np.arange(len(part))
        ax.bar(
            x - 0.2, part["CV mean"], 0.4, color=colours[0], label="CV mean"
        )
        ax.bar(x + 0.2, part["Test"], 0.4, color=colours[1], label="Test")
        ax.set_xticks(x, part["model"], fontsize=7)
        ax.set_ylim(0, 1)
        ax.set_title(f"{metric.upper().replace('_', '-')}: CV vs test")
        ax.legend(frameon=False, loc="upper left", ncol=2)
    fig.tight_layout()
    return save(fig, "cv_vs_test_paired.png")


def error_profile(run: SplitRun, name: str) -> dict[str, Any]:
    """Observed feature means per confusion cell on the test rows.

    Means use the values after zero masking and Age clipping (both fitted
    on training rows) and before imputation, so imputed numbers never
    enter the averages. Each mean carries its observed denominator.
    """
    pipe = run.tuned[name]
    observed = pipe[:2].transform(run.X_test)
    pred = pipe.predict(run.X_test)
    truth = run.y_test.to_numpy()
    cells = {
        "TN": (truth == 0) & (pred == 0),
        "FP": (truth == 0) & (pred == 1),
        "FN": (truth == 1) & (pred == 0),
        "TP": (truth == 1) & (pred == 1),
    }
    profile = {}
    for cell, mask in cells.items():
        part = observed[mask]
        profile[cell] = {
            "patients": int(mask.sum()),
            "features": {
                f: {
                    "observed_n": int(part[f].notna().sum()),
                    "mean": (
                        round(float(part[f].mean()), 3)
                        if part[f].notna().any()
                        else None
                    ),
                }
                for f in FEATURES
            },
        }
    return profile


# ---------------------------------------------------------------------------
# 7. Console output and orchestration
# ---------------------------------------------------------------------------
def print_recovery(report: dict[str, Any]) -> None:
    print("Cell recovery per column (text -> value | missing tokens):")
    for col, log in report["per_column"].items():
        print(
            f"  {col:<26} recovered={log['recovered_text_cells']:>4}"
            f"  missing_tokens={log['missing_tokens']:>3}"
        )
    print(
        f"  total recovered={report['recovered_total_cells']} "
        f"(features {report['recovered_feature_cells']}, "
        f"target {report['recovered_target_cells']}), "
        f"missing tokens={report['missing_tokens_total']}, "
        f"outcome spellings={report['outcome_text_variants']}"
    )


def print_results(runs: list[SplitRun]) -> None:
    head = f"{'split':<6} {'model':<13} {'stage':<9}" + "".join(
        f"{m:>9}" for m in ("f2", "roc_auc", "pr_auc", "recall", "mcc")
    )
    print("\nTest-set results\n" + head)
    for run in runs:
        for name, rec in run.record["models"].items():
            for stage in ("baseline", "tuned"):
                t = rec[stage]["test"]
                print(
                    f"{run.label:<6} {name:<13} {stage:<9}"
                    + "".join(
                        f"{t[m]:>9.3f}"
                        for m in ("f2", "roc_auc", "pr_auc", "recall", "mcc")
                    )
                )


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return obj.name
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return round(float(obj), 6)
    return obj


def main() -> None:
    # macOS Accelerate BLAS raises false divide/overflow flags inside
    # BayesianRidge.predict; the imputed values were checked to be finite
    # and to match an einsum recomputation, so only that message is muted.
    warnings.filterwarnings(
        "ignore",
        message=r".*encountered in matmul",
        category=RuntimeWarning,
        module=r"sklearn\.linear_model\._base",
    )
    sns.set_theme(style="whitegrid", context="notebook")
    np.random.seed(CFG.seed)

    raw = load_sheet()
    parsed, recovery = parse_frame(raw)
    print_recovery(recovery)
    assert recovery["recovered_total_cells"] == 722
    assert recovery["missing_tokens_total"] == 157

    data, dedup = deduplicate(parsed)
    print(
        f"Deduplicated {dedup['rows_before']} -> {dedup['rows_after']} rows "
        f"({dedup['duplicates_removed']} exact duplicates removed)"
    )
    assert dedup["rows_after"] == 768
    quality = data_quality(data)

    runs = []
    for label, size in CFG.splits:
        print(f"\nSplit {label}")
        runs.append(run_split(data, label, size))

    view = descriptive_copy(data)
    figures = [
        eda_class_split(data, runs),
        eda_hist_rug(view),
        eda_pearson(view),
        eda_glucose_bmi(view),
        plot_paired_confusions(runs),
        plot_cv_vs_test(runs),
    ]
    xgb_curves = {r.label: xgb_logloss_curve(r) for r in runs}
    rf_curves = {r.label: rf_tree_curve(r) for r in runs}
    figures += [
        plot_xgb_convergence(xgb_curves),
        plot_rf_convergence(rf_curves),
    ]

    diagnostics: dict[str, Any] = {}
    for run in runs:
        imp = importances(run)
        figures.append(plot_importances(run.label, imp))
        diagnostics[run.label] = {
            "feature_importance": imp,
            "error_profile": {
                name: error_profile(run, name) for name in run.tuned
            },
            "xgboost_convergence": {
                k: v
                for k, v in xgb_curves[run.label].items()
                if k not in ("train", "validation")
            },
            "random_forest_convergence": rf_curves[run.label],
        }

    print_results(runs)
    summary = {
        "settings": {
            "seed": CFG.seed,
            "splits": {k: v for k, v in CFG.splits},
            "cv": f"StratifiedKFold(n_splits={CFG.cv_folds}, shuffle=True)",
            "search": "GridSearchCV, n_jobs=1, refit=F2",
            "primary_scorer": "make_scorer(fbeta_score, beta=2)",
            "pipeline": [
                (
                    "BiologicalZeroMasker(Glucose, BloodPressure, "
                    "SkinThickness, Insulin, BMI)"
                ),
                "AgeIQRClipper(1.5*IQR, train fold only, floor 0)",
                (
                    f"IterativeImputer(BayesianRidge(), max_iter="
                    f"{CFG.imputer_max_iter})"
                ),
                "RandomForestClassifier | XGBClassifier",
            ],
            "param_grid": {
                m: {k.replace("model__", ""): v for k, v in g.items()}
                for m, g in PARAM_GRID.items()
            },
            "palette": CFG.palette,
            "dpi": CFG.dpi,
        },
        "data": {
            "source": CFG.data_path.name,
            "rows_raw": dedup["rows_before"],
            "rows_unique": dedup["rows_after"],
            "deduplication": dedup,
            "recovery": recovery,
            "quality_after_dedup": quality,
        },
        "splits": {r.label: r.record for r in runs},
        "diagnostics": diagnostics,
        "figures": figures,
    }
    CFG.results_path.write_text(
        json.dumps(to_jsonable(summary), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved {len(figures)} figures and {CFG.results_path.name}")


if __name__ == "__main__":
    main()
