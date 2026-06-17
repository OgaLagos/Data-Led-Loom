"""
train.py — offline training step for the Loom false-information domain platform.

Runs the full leakage-free ML pipeline ONCE, compares four models, selects and
calibrates the best, and saves a small artifact the Streamlit app loads instantly:

    model_artifacts.joblib   # test labels/probabilities + comparison table + metadata
    best_model.joblib        # full calibrated pipeline (for scoring new domains)

Run:  python train.py
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

RANDOM_STATE = 42
DATA = "domain_features_forglm.csv"
TARGET, ID_COL = "false_domain", "domain"


def main():
    np.random.seed(RANDOM_STATE)
    print("[1/5] Loading data ...")
    df = pd.read_csv(DATA)
    y = df[TARGET].astype(int)
    X = df.drop(columns=[TARGET, ID_COL])
    n_pos, n_neg = int(y.sum()), int((y == 0).sum())
    print(f"      {X.shape[0]} rows, {X.shape[1]} features, "
          f"{n_pos} positive ({y.mean():.1%})")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)

    scale_pos = n_neg / n_pos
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

    print("[2/5] Cross-validating 4 models (5-fold) ...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = ["average_precision", "roc_auc", "precision", "recall", "f1", "accuracy"]
    rows = []
    for name, pipe in models.items():
        res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        rows.append({
            "Model": name,
            "PR-AUC": res["test_average_precision"].mean(),
            "ROC-AUC": res["test_roc_auc"].mean(),
            "Precision@0.5": res["test_precision"].mean(),
            "Recall@0.5": res["test_recall"].mean(),
            "F1@0.5": res["test_f1"].mean(),
            "Accuracy@0.5": res["test_accuracy"].mean(),
        })
        print(f"      {name:22s} PR-AUC={rows[-1]['PR-AUC']:.3f} "
              f"ROC-AUC={rows[-1]['ROC-AUC']:.3f}")

    comparison = (pd.DataFrame(rows)
                  .sort_values("PR-AUC", ascending=False)
                  .reset_index(drop=True))
    best_name = comparison.iloc[0]["Model"]
    print(f"[3/5] Best model: {best_name} -> calibrating (isotonic, 5-fold) ...")

    calibrated = CalibratedClassifierCV(models[best_name], method="isotonic", cv=5)
    calibrated.fit(X_train, y_train)

    print("[4/5] Evaluating on held-out test set ...")
    y_proba = calibrated.predict_proba(X_test)[:, 1]
    test_ap = float(average_precision_score(y_test, y_proba))
    test_roc = float(roc_auc_score(y_test, y_proba))
    print(f"      TEST PR-AUC={test_ap:.3f}  ROC-AUC={test_roc:.3f}")

    print("[5/5] Saving artifacts ...")
    artifacts = {
        "best_name": best_name,
        "comparison": comparison,
        "y_test": np.asarray(y_test),
        "y_proba": np.asarray(y_proba),
        "test_ap": test_ap,
        "test_roc": test_roc,
        "baseline_acc": float(1 - y.mean()),
        "prevalence": float(y.mean()),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_features": int(X.shape[1]),
        "n_test": int(len(y_test)),
        "feature_names": list(X.columns),
        "random_state": RANDOM_STATE,
    }
    joblib.dump(artifacts, "model_artifacts.joblib")
    joblib.dump(calibrated, "best_model.joblib")
    print("      Wrote model_artifacts.joblib and best_model.joblib")
    print("Done.")


if __name__ == "__main__":
    main()
