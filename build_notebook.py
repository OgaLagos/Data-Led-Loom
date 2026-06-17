"""Generates loom_false_domain_classifier.ipynb"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(t): cells.append(nbf.v4.new_markdown_cell(t))
def code(t): cells.append(nbf.v4.new_code_cell(t))

md("""# Loom — False-Information Domain Classifier

**Early-warning prototype for the Trust & Safety team.**

This notebook builds a classifier that flags domains likely to be *false-information*
("fake news") sites, using only domain-registration / WHOIS metadata. It:

1. Runs a full, leakage-free machine-learning pipeline.
2. Trains and compares several different models.
3. Reports each model's performance in plain English.
4. Selects the best model and calibrates its probabilities.
5. Produces a confusion matrix and ROC + Precision-Recall curves.
6. Provides an **interactive slider** to move the decision threshold between 0 and 1,
   live-updating the confusion matrix and the operating point on both curves.

> **The asymmetry that matters here:** the data is *imbalanced* — only about 8% of
> domains are false-information sites. That single fact drives every modelling choice
> below (which metrics we trust, how we handle the class imbalance, and why the
> threshold is a business decision rather than a fixed 0.5).""")

# ---- 1. Setup
md("## 1. Setup & reproducibility")
code("""import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (confusion_matrix, roc_curve, auc,
                             precision_recall_curve, average_precision_score,
                             roc_auc_score, precision_score, recall_score,
                             f1_score, accuracy_score)
from xgboost import XGBClassifier
import joblib

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
print("Libraries loaded. Random state =", RANDOM_STATE)""")

# ---- 2. Load & inspect
md("""## 2. Load and inspect the data

Two columns are **not** predictive features and must be removed before modelling:

* `domain` — the literal domain name (e.g. `rt.com`). It is an identifier. Leaving it in
  would let the model memorise specific domains and would not generalise to new ones — a
  classic source of data leakage.
* `false_domain` — this is the **target** we are trying to predict (1 = false-information
  domain, 0 = general domain).

Everything else (registration date, name length, dashes/digits in the name, registrar
state flags, privacy/type indicators and their interactions) is a legitimate feature.""")
code("""df = pd.read_csv("domain_features_forglm.csv")

TARGET = "false_domain"
ID_COL = "domain"

print("Raw shape:", df.shape)
print("Missing values total:", int(df.isnull().sum().sum()))
print("Duplicate domains:", int(df[ID_COL].duplicated().sum()))

y = df[TARGET].astype(int)
X = df.drop(columns=[TARGET, ID_COL])

n_pos, n_neg = int(y.sum()), int((y == 0).sum())
print(f"\\nFeatures: {X.shape[1]}")
print(f"Samples : {X.shape[0]}")
print(f"Positive (false-info): {n_pos}  ({y.mean():.1%})")
print(f"Negative (general)   : {n_neg}  ({1-y.mean():.1%})")""")

md("""### Why accuracy is a trap here

If we simply predicted "every domain is legitimate", we would be right about
**92% of the time** — because only ~8% of domains are false-information sites. So a
92% accuracy score would mean the model is *useless* (it catches zero bad domains). For
this reason we judge models primarily on the **Precision-Recall curve (Average
Precision)**, which focuses on how well we find the rare positive class.""")
code("""baseline_acc = 1 - y.mean()
print(f"'Predict everything legitimate' baseline accuracy: {baseline_acc:.1%}")
print("=> Any useful model must beat this WITHOUT relying on accuracy alone.")""")

# ---- 3. Split
md("""## 3. Train / test split

We hold out **20%** of the data as a final test set, **stratified** so it keeps the same
~8% proportion of false-information domains. The test set is touched only once, at the very
end. All model selection happens via cross-validation on the training set only.""")
code("""X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)

print(f"Train: {X_train.shape[0]} rows ({y_train.mean():.1%} positive)")
print(f"Test : {X_test.shape[0]} rows ({y_test.mean():.1%} positive)")""")

# ---- 4. Models
md("""## 4. Candidate models

We compare four different model *families*, each told to account for the class imbalance
(via `class_weight="balanced"` or, for XGBoost, `scale_pos_weight`):

| Model | In plain English |
|---|---|
| **Logistic Regression** | A transparent, linear "weighted checklist". Fast and interpretable; our baseline. Features are standardised first because it is scale-sensitive. |
| **Random Forest** | Hundreds of decision trees voting together. Captures non-linear patterns and interactions. |
| **XGBoost** | Gradient-boosted trees built sequentially, each fixing the last one's mistakes. Usually a top performer on tabular data. |
| **HistGradientBoosting** | scikit-learn's fast boosting implementation — a strong, independent second opinion to XGBoost. |

Tree models don't need feature scaling, so only the logistic-regression pipeline includes a
scaler. Wrapping the scaler *inside* the pipeline guarantees it is fit on training folds
only — preventing leakage during cross-validation.""")
code("""scale_pos = n_neg / n_pos  # for XGBoost imbalance handling

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(solver="liblinear", class_weight="balanced",
                                   C=1.0, max_iter=2000, random_state=RANDOM_STATE)),
    ]),
    "Random Forest": Pipeline([
        ("clf", RandomForestClassifier(n_estimators=400, class_weight="balanced",
                                       n_jobs=-1, random_state=RANDOM_STATE)),
    ]),
    "XGBoost": Pipeline([
        ("clf", XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.1,
                              subsample=0.9, colsample_bytree=0.8,
                              scale_pos_weight=scale_pos, eval_metric="aucpr",
                              n_jobs=-1, random_state=RANDOM_STATE)),
    ]),
    "HistGradientBoosting": Pipeline([
        ("clf", HistGradientBoostingClassifier(max_iter=400, learning_rate=0.1,
                                               class_weight="balanced",
                                               random_state=RANDOM_STATE)),
    ]),
}
print("Defined models:", list(models.keys()))
print(f"XGBoost scale_pos_weight = {scale_pos:.2f}")""")

# ---- 5. Cross-validated comparison
md("""## 5. Compare all models (5-fold cross-validation)

We score every model with stratified 5-fold cross-validation. The headline metrics are:

* **PR-AUC (Average Precision)** — our primary selection metric (best for imbalanced data).
* **ROC-AUC** — overall ranking quality.

We also report precision, recall, F1 and accuracy *at the default 0.5 threshold* for
context (the threshold is tuned interactively later).""")
code("""cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
scoring = ["average_precision", "roc_auc", "precision", "recall", "f1", "accuracy"]

rows = []
for name, pipe in models.items():
    res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
    rows.append({
        "Model": name,
        "PR-AUC": res["test_average_precision"].mean(),
        "PR-AUC_std": res["test_average_precision"].std(),
        "ROC-AUC": res["test_roc_auc"].mean(),
        "Precision@0.5": res["test_precision"].mean(),
        "Recall@0.5": res["test_recall"].mean(),
        "F1@0.5": res["test_f1"].mean(),
        "Accuracy@0.5": res["test_accuracy"].mean(),
    })

results = pd.DataFrame(rows).sort_values("PR-AUC", ascending=False).reset_index(drop=True)
display(results.style.format({c: "{:.3f}" for c in results.columns if c != "Model"})
        .background_gradient(subset=["PR-AUC", "ROC-AUC"], cmap="Greens"))""")

md("""### What the table says (for a non-technical reader)

Read it top-to-bottom — models are ranked by PR-AUC (higher = better at finding the rare
false-information domains).

* **PR-AUC / ROC-AUC near 1.0** = excellent at separating bad domains from good ones.
* **Precision@0.5** = of the domains flagged at a neutral 0.5 cut-off, the share that are
  genuinely false-information.
* **Recall@0.5** = of all the false-information domains, the share the model catches at 0.5.

The boosted-tree models (XGBoost / HistGradientBoosting) typically lead because the signal
in registration metadata is non-linear; logistic regression is the interpretable yardstick.""")

# ---- 6. Select best + calibrate
md("""## 6. Select the best model and calibrate it

We pick the model with the highest cross-validated PR-AUC, then **calibrate its
probabilities** (isotonic, 5-fold). Calibration makes the predicted scores behave like
genuine probabilities — essential, because the whole point of the next section is to move a
*probability threshold* and have it mean what it says.""")
code("""best_name = results.iloc[0]["Model"]
print("Best model by PR-AUC:", best_name)

best_pipe = models[best_name]
calibrated = CalibratedClassifierCV(best_pipe, method="isotonic", cv=5)
calibrated.fit(X_train, y_train)

# Final, one-time evaluation on the held-out test set
y_proba = calibrated.predict_proba(X_test)[:, 1]

test_ap  = average_precision_score(y_test, y_proba)
test_roc = roc_auc_score(y_test, y_proba)
print(f"\\nHeld-out TEST  PR-AUC : {test_ap:.3f}")
print(f"Held-out TEST  ROC-AUC: {test_roc:.3f}")

joblib.dump(calibrated, "best_model.joblib")
print("\\nSaved calibrated model -> best_model.joblib")""")

# ---- 7. Curves
md("""## 7. ROC and Precision-Recall curves (held-out test set)

* **ROC curve** — trade-off between catching bad domains (true-positive rate) and false
  alarms (false-positive rate).
* **Precision-Recall curve** — the more informative view for imbalanced data: as we try to
  catch more bad domains (recall ↑), how clean do our flags stay (precision)?""")
code("""fpr, tpr, _ = roc_curve(y_test, y_proba)
prec, rec, _ = precision_recall_curve(y_test, y_proba)

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
ax[0].plot(fpr, tpr, lw=2, label=f"ROC (AUC = {test_roc:.3f})")
ax[0].plot([0, 1], [0, 1], "k--", lw=1)
ax[0].set(xlabel="False Positive Rate", ylabel="True Positive Rate",
          title=f"ROC Curve — {best_name}")
ax[0].legend(loc="lower right")

ax[1].plot(rec, prec, lw=2, color="darkgreen", label=f"PR (AP = {test_ap:.3f})")
ax[1].axhline(y_test.mean(), color="k", ls="--", lw=1,
              label=f"Baseline ({y_test.mean():.2f})")
ax[1].set(xlabel="Recall", ylabel="Precision",
          title=f"Precision-Recall Curve — {best_name}")
ax[1].legend(loc="lower left")
plt.tight_layout(); plt.show()""")

# ---- 8. Confusion matrix helper
md("""## 8. Confusion matrix at a chosen threshold

The confusion matrix counts the four outcomes. Here "Positive" = flagged as
false-information:

* **TP** (true positive) — bad domain correctly flagged.
* **TN** (true negative) — good domain correctly left alone.
* **FP** (false positive) — good domain wrongly flagged (annoys legitimate publishers).
* **FN** (false negative) — bad domain missed (false info slips through).""")
code("""def confusion_at(threshold):
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    return tn, fp, fn, tp, y_pred

def metrics_at(threshold):
    tn, fp, fn, tp, y_pred = confusion_at(threshold)
    return {
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall":    recall_score(y_test, y_pred, zero_division=0),
        "F1":        f1_score(y_test, y_pred, zero_division=0),
        "Accuracy":  accuracy_score(y_test, y_pred),
    }

print("Example @ threshold 0.50:", metrics_at(0.50))""")

# ---- 9. Interactive tool
md("""## 9. Interactive threshold explorer

Drag the **slider** to set the decision threshold between 0 and 1. Everything updates live:

* the confusion-matrix counts (TP / TN / FP / FN),
* precision, recall, F1 and accuracy at that threshold,
* a moving **operating-point marker** on both the ROC and the PR curves.

*(The slider is interactive when the notebook is run with a live Jupyter kernel.)*""")
code("""import ipywidgets as widgets
from IPython.display import display

# Precompute curves with their thresholds so we can place the operating-point marker.
roc_fpr, roc_tpr, roc_thr = roc_curve(y_test, y_proba)
pr_prec, pr_rec, pr_thr = precision_recall_curve(y_test, y_proba)

def render(threshold=0.50):
    tn, fp, fn, tp, _ = confusion_at(threshold)
    m = metrics_at(threshold)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    # (a) confusion matrix
    cm = np.array([[tn, fp], [fn, tp]])
    axes[0].imshow(cm, cmap="Blues")
    axes[0].set_xticks([0, 1]); axes[0].set_xticklabels(["Pred: Good", "Pred: Bad"])
    axes[0].set_yticks([0, 1]); axes[0].set_yticklabels(["True: Good", "True: Bad"])
    labels = [[f"TN\\n{tn}", f"FP\\n{fp}"], [f"FN\\n{fn}", f"TP\\n{tp}"]]
    for i in range(2):
        for j in range(2):
            axes[0].text(j, i, labels[i][j], ha="center", va="center",
                         fontsize=14, color="black",
                         fontweight="bold")
    axes[0].set_title(f"Confusion Matrix @ threshold = {threshold:.2f}")

    # operating point on ROC
    cur_fpr = fp / (fp + tn) if (fp + tn) else 0
    cur_tpr = tp / (tp + fn) if (tp + fn) else 0
    axes[1].plot(roc_fpr, roc_tpr, lw=2, label=f"AUC = {test_roc:.3f}")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1)
    axes[1].scatter([cur_fpr], [cur_tpr], color="red", s=120, zorder=5,
                    label="current threshold")
    axes[1].set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC")
    axes[1].legend(loc="lower right")

    # operating point on PR
    axes[2].plot(pr_rec, pr_prec, lw=2, color="darkgreen", label=f"AP = {test_ap:.3f}")
    axes[2].axhline(y_test.mean(), color="k", ls="--", lw=1)
    axes[2].scatter([m["Recall"]], [m["Precision"]], color="red", s=120, zorder=5,
                    label="current threshold")
    axes[2].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall")
    axes[2].legend(loc="lower left")

    plt.tight_layout(); plt.show()

    print(f"Threshold = {threshold:.2f}")
    print(f"  TP={m['TP']}  TN={m['TN']}  FP={m['FP']}  FN={m['FN']}")
    print(f"  Precision={m['Precision']:.3f}  Recall={m['Recall']:.3f}  "
          f"F1={m['F1']:.3f}  Accuracy={m['Accuracy']:.3f}")

slider = widgets.FloatSlider(value=0.50, min=0.0, max=1.0, step=0.01,
                             description="Threshold", continuous_update=False,
                             readout_format=".2f", layout=widgets.Layout(width="60%"))
widgets.interact(render, threshold=slider);""")

md("""### How to use this tool

* **Lower the threshold** → the model flags more domains → TP and FP rise, FN falls
  (catch more bad domains, but more false alarms).
* **Raise the threshold** → the model flags fewer domains → FP falls, FN rises
  (fewer false alarms, but more bad domains slip through).

The right setting is a *business* decision about how Loom weighs missing a fake-news domain
against wrongly flagging a legitimate one — which is exactly the question the threshold
slider is built to explore.""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
with open("loom_false_domain_classifier.ipynb", "w") as f:
    nbf.write(nb, f)
print("Notebook written.")
