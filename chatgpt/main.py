"""Reproducible diabetes classification experiments for member2."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix,
                             f1_score, fbeta_score, make_scorer,
                             matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     train_test_split, cross_validate)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data" / "MLNN_assignment_data_2026A.xlsx"
FIG = ROOT / "figures"
SEED = 2026
FEATURES = ["pregnancies", "glucose", "blood_pressure", "skin_thickness",
            "insulin", "bmi", "diabetes_pedigree", "age"]
ZERO_COLS = ["glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"]
UNITS = (" mg/dl", " mmhg", " kg/m2")
MISSING = {"", "?", "n/a", "missing", "null", "none", "-999"}
TARGETS = dict.fromkeys(("1", "positive", "pos", "yes", "true"), 1)
TARGETS.update(dict.fromkeys(("0", "negative", "neg", "no", "false"), 0)
)
NAMES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
         "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
SCORERS = {
    "f2": make_scorer(fbeta_score, beta=2),
    "roc_auc": "roc_auc",
}


class ZeroMasker(BaseEstimator, TransformerMixin):
    """Mask biologically implausible zero values during pipeline transforms."""

    def fit(self, x, y=None):
        self.n_features_in_ = x.shape[1]
        return self

    def transform(self, x):
        values = np.asarray(x, dtype=float).copy()
        for name in ZERO_COLS:
            values[:, FEATURES.index(name)] = np.where(
                values[:, FEATURES.index(name)] == 0, np.nan,
                values[:, FEATURES.index(name)])
        return values


class AgeClipper(BaseEstimator, TransformerMixin):
    """Clip age using fences calculated on the current training fold."""

    def fit(self, x, y=None):
        ages = np.asarray(x, dtype=float)[:, FEATURES.index("age")]
        q1, q3 = np.nanpercentile(ages, [25, 75])
        spread = q3 - q1
        self.age_lower_ = max(0.0, q1 - 1.5 * spread)
        self.age_upper_ = q3 + 1.5 * spread
        return self

    def transform(self, x):
        values = np.asarray(x, dtype=float).copy()
        index = FEATURES.index("age")
        values[:, index] = np.clip(values[:, index],
                                   self.age_lower_, self.age_upper_)
        return values


def parse(value, column):
    """Parse cell tokens, units, quoted numbers, and target variants."""
    if column == "outcome":
        return TARGETS[str(value).strip().lower()]
    if not isinstance(value, str):
        return float(value) if value != -999 else np.nan
    token = value.strip().lower()
    if token in MISSING:
        return np.nan
    if token == "zero":
        return 0.0
    for unit in UNITS:
        token = token.removesuffix(unit)
    return float(token.strip('"').replace(",", "."))


def load_data():
    """Load, normalise and deduplicate the workbook with recovery counts."""
    raw = pd.read_excel(DATA, sheet_name="Data", header=1,
                        keep_default_na=False)
    raw.columns = raw.columns.str.strip()
    raw.columns = FEATURES + ["outcome"]
    parsed = pd.DataFrame(index=raw.index)
    audit = {}
    for column in raw.columns:
        parsed[column] = raw[column].map(lambda v: parse(v, column))
        text = raw[column].map(lambda v: isinstance(v, str))
        audit[column] = {
            "recovered": int((text & parsed[column].notna()).sum()),
            "missing_tokens": int(parsed[column].isna().sum()),
        }
    rows = len(parsed)
    duplicate_count = int(parsed.duplicated().sum())
    parsed = parsed.drop_duplicates().reset_index(drop=True)
    assert not parsed.duplicated().any()
    return parsed, {
        "raw_rows": rows, "rows_after_deduplication": len(parsed),
        "duplicates_removed": duplicate_count,
        "recovered_total": sum(v["recovered"] for v in audit.values()),
        "audit_by_column": audit,
        "class_counts": {str(k): int(v) for k, v in
                         parsed.outcome.value_counts().items()},
        "biological_zero_counts": {c: int(parsed[c].eq(0).sum())
                                   for c in ZERO_COLS},
        "impossible_age_count": int((parsed.age.lt(0) | parsed.age.gt(120)).sum()),
    }


def make_pipeline(estimator):
    """Place zero masking, age clipping and iterative imputation in pipeline."""
    return Pipeline([
        ("zero_masker", ZeroMasker()),
        ("age_clipper", AgeClipper()),
        ("imputer", IterativeImputer(estimator=BayesianRidge(), max_iter=15,
                                     random_state=SEED)),
        ("model", estimator),
    ])


def class_counts(y):
    return {str(k): int(v) for k, v in y.value_counts().items()}


def json_params(estimator):
    """Convert estimator parameters to strict JSON values."""
    params = estimator.get_params()
    for key, value in params.items():
        if isinstance(value, float) and not np.isfinite(value):
            params[key] = "NaN"
    return params


def metrics(y, pred, prob):
    return {
        "f2": fbeta_score(y, pred, beta=2, zero_division=0),
        "roc_auc": roc_auc_score(y, prob),
        "pr_auc": average_precision_score(y, prob),
        "recall": recall_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "mcc": matthews_corrcoef(y, pred),
        "accuracy": accuracy_score(y, pred),
    }


def profiles(x, y, pred):
    result = {}
    matrix = confusion_matrix(y, pred, labels=[0, 1])
    keys = ("tn", "fp", "fn", "tp")
    masks = ((y == 0) & (pred == 0), (y == 0) & (pred == 1),
             (y == 1) & (pred == 0), (y == 1) & (pred == 1))
    fields = ["glucose", "bmi", "age", "diabetes_pedigree"]
    descriptive = x.copy()
    for column in ZERO_COLS:
        descriptive[column] = descriptive[column].replace(0, np.nan)
    descriptive["age"] = descriptive["age"].where(
        descriptive["age"].between(0, 120))
    for key, mask in zip(keys, masks):
        part = descriptive.loc[mask, fields]
        result[key] = {
            "count": int(len(part)),
            "means": {c: (float(v) if pd.notna(v) else None)
                      for c, v in part.mean().items()},
            "observed_n": {c: int(v) for c, v in part.count().items()},
        }
    result["confusion_counts"] = dict(zip(keys, matrix.ravel().tolist()))
    return result


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def eda(data, split_data):
    sns.set_theme(style="whitegrid", palette="cividis", context="notebook")
    palette = sns.color_palette("cividis", 3)
    counts = data.outcome.value_counts().sort_index()
    breakdown = []
    for label, y_train, y_test in split_data:
        breakdown.append((label, class_counts(y_train), class_counts(y_test)))
    fig, ax = plt.subplots(figsize=(10, 5))
    rows = [
        ("Overall (n=768)", {str(k): int(v) for k, v in
         data.outcome.value_counts().items()}),
        ("85/15 Train (n=652)", breakdown[0][1]),
        ("85/15 Test (n=116)", breakdown[0][2]),
        ("70/30 Train (n=537)", breakdown[1][1]),
        ("70/30 Test (n=231)", breakdown[1][2]),
    ]
    y_positions = np.arange(len(rows))
    left = np.zeros(len(rows))
    chart_colors = sns.color_palette("cividis", 2)
    segment_values = []
    for label, key, color in (("Negative", "0", chart_colors[0]),
                              ("Positive", "1", chart_colors[1])):
        values = np.array([row[1].get(key, 0) for row in rows])
        ax.barh(y_positions, values, left=left, color=color, label=label,
                edgecolor="white", linewidth=0.7)
        segment_values.append(values)
        left += values
    negatives, positives = segment_values
    for index, (negative, positive, total) in enumerate(
            zip(negatives, positives, left)):
        rate = positive / total * 100
        summary = (f"Neg {negative} | Pos {positive} "
                   f"({rate:.1f}% pos)")
        ax.text(total + 10, y_positions[index], summary,
                ha="left", va="center", fontsize=9, clip_on=False)
    ax.set_yticks(y_positions, [row[0] for row in rows])
    ax.invert_yaxis()
    ax.set(title="Class balance by cohort and stratified split",
           xlabel="Records")
    ax.legend(loc="lower right")
    ax.set_xlim(0, max(left) * 1.65)
    save(fig, "eda_class_balance")

    desc = data.copy()
    for col in ZERO_COLS:
        desc[col] = desc[col].replace(0, np.nan)
    q1, q3 = desc.age.quantile([.25, .75])
    fence = 1.5 * (q3 - q1)
    desc.age = desc.age.clip(q1 - fence, q3 + fence)
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for col, ax in zip(FEATURES, axes.flat):
        sns.histplot(desc[col].dropna(), bins=25, color=palette[0],
                     ax=ax, stat="density")
        sns.rugplot(desc[col].dropna(), color=palette[2], ax=ax, height=.08)
        ax.set_title(col.replace("_", " ").title())
    fig.tight_layout()
    save(fig, "eda_hist_rug")

    corr = desc.corr(method="pearson")
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, mask=mask, cmap="cividis", annot=True, fmt=".2f",
                vmin=-1, vmax=1, ax=ax)
    ax.set_title("Pearson correlation (lower triangle)")
    save(fig, "eda_pearson")

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(data=desc, x="glucose", y="bmi", hue="outcome",
                    palette=palette[:2], alpha=.7, ax=ax)
    ax.set_title("Glucose and BMI by outcome")
    save(fig, "eda_glucose_bmi")


def plot_model(pipe, result, name, split, x_train, y_train):
    model = pipe.named_steps["model"]
    cm = result["test"]["confusion_counts"]
    matrix = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="cividis", cbar=False,
                xticklabels=["0", "1"], yticklabels=["0", "1"], ax=ax)
    ax.set(xlabel="Predicted", ylabel="Actual",
           title=f"{name} confusion matrix {split}")
    save(fig, f"cm_{name}_{split.replace('/', '_')}")
    importances = getattr(model, "feature_importances_", None)
    if importances is not None:
        result["feature_importances"] = dict(zip(FEATURES,
                                                 map(float, importances)))
        fig, ax = plt.subplots(figsize=(7, 4))
        pd.Series(importances, index=FEATURES).sort_values().plot.barh(
            ax=ax, color=sns.color_palette("cividis", 8))
        ax.set_title(f"{name} feature importance {split}")
        save(fig, f"importance_{name}_{split.replace('/', '_')}")
    # Inner validation diagnostics are drawn only from the outer training data.
    a, b, ya, yb = train_test_split(x_train, y_train, test_size=.2,
                                   stratify=y_train, random_state=SEED)
    xs = [25, 50, 100, 150, 200]
    vals = []
    for n in xs:
        candidate = clone(pipe).set_params(model__n_estimators=n)
        candidate.fit(a, ya)
        vals.append(fbeta_score(yb, candidate.predict(b), beta=2))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(xs, vals, marker="o", color=sns.color_palette("cividis", 3)[1])
    ax.set(xlabel="Trees", ylabel="Inner validation F2",
           title=f"{name} convergence {split}")
    save(fig, f"convergence_{name}_{split.replace('/', '_')}")


def run_split(data, label, test_size):
    x, y = data[FEATURES], data.outcome
    # Split raw parsed values first. Transformations occur within pipeline.
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, stratify=y, random_state=SEED)
    folds = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    grids = {
        "rf": (RandomForestClassifier(random_state=SEED, n_jobs=1),
               {"model__n_estimators": [100, 200],
                "model__max_depth": [None, 8],
                "model__min_samples_leaf": [1, 4]}),
        "xgb": (XGBClassifier(random_state=SEED, n_jobs=1,
                              eval_metric="logloss"),
                {"model__n_estimators": [75, 150],
                 "model__max_depth": [2, 4],
                 "model__learning_rate": [.05, .1]}),
    }
    result = {"train_shape": list(x_train.shape),
              "test_shape": list(x_test.shape),
              "train_class_counts": class_counts(y_train),
              "test_class_counts": class_counts(y_test), "models": {}}
    for name, (estimator, grid) in grids.items():
        pipe = make_pipeline(estimator)
        baseline = clone(pipe).fit(x_train, y_train)
        search = GridSearchCV(pipe, grid, cv=folds, n_jobs=1,
                              scoring=SCORERS, refit="f2")
        search.fit(x_train, y_train)
        models = {}
        for kind, fitted in (("baseline", baseline),
                             ("tuned", search.best_estimator_)):
            pred = fitted.predict(x_test)
            prob = fitted.predict_proba(x_test)[:, 1]
            test_metrics = metrics(y_test, pred, prob)
            cv_scores = cross_validate(fitted, x_train, y_train, cv=folds,
                                       scoring=SCORERS, n_jobs=1)
            cv = {m: {"mean": float(np.mean(cv_scores[f"test_{m}"])),
                      "std": float(np.std(cv_scores[f"test_{m}"]))}
                  for m in SCORERS}
            fitted.fit(x_train, y_train)
            train_metrics = metrics(y_train, fitted.predict(x_train),
                                    fitted.predict_proba(x_train)[:, 1])
            models[kind] = {
                "best_params": json_params(fitted.named_steps["model"]),
                "train_metrics": train_metrics, "cv_metrics": cv,
                "cv_to_test_gaps": {m: test_metrics[m] - cv[m]["mean"]
                                    for m in ("f2", "roc_auc")},
                "test_metrics": test_metrics,
                "test": profiles(x_test, y_test, pred),
            }
            if kind == "tuned":
                plot_model(fitted, models[kind], name, label, x_train, y_train)
        result["models"][name] = models
    return result


def main():
    FIG.mkdir(exist_ok=True)
    data, audit = load_data()
    ys = []
    for size in (.15, .30):
        _, _, train_y, test_y = train_test_split(
            data[FEATURES], data.outcome, test_size=size, stratify=data.outcome,
            random_state=SEED)
        ys.append((f"{int((1-size)*100)}/{int(size*100)}", train_y, test_y))
    eda(data, ys)
    splits = {label: run_split(data, label, size)
              for label, size in (("85/15", .15), ("70/30", .30))}
    summary = {"seed": SEED, "data": audit, "splits": splits}
    (ROOT / "results_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n")
    for label, result in splits.items():
        for name, models in result["models"].items():
            print(label, name, models["tuned"]["test_metrics"])


if __name__ == "__main__":
    main()
