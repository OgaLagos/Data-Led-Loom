"""
app.py — Loom False-Information Domain Early-Warning Platform (Streamlit).

An interactive web tool for the Trust & Safety team. Move the decision threshold
and watch the confusion matrix, precision/recall, and the operating point on the
ROC and Precision-Recall curves update live.

Run:
    pip install -r requirements.txt
    python train.py          # one-time: builds model_artifacts.joblib
    streamlit run app.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import joblib
from sklearn.metrics import (confusion_matrix, roc_curve, precision_recall_curve,
                             precision_score, recall_score, f1_score, accuracy_score)

st.set_page_config(page_title="Loom · False-Info Domain Early Warning",
                   page_icon="🔎", layout="wide")

ARTIFACTS = "model_artifacts.joblib"
MODEL = "best_model.joblib"


@st.cache_resource
def load_artifacts():
    if not os.path.exists(ARTIFACTS):
        return None
    return joblib.load(ARTIFACTS)


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL):
        return None
    return joblib.load(MODEL)


A = load_artifacts()
if A is None:
    st.error("`model_artifacts.joblib` not found. Run `python train.py` first.")
    st.stop()

y_test = A["y_test"]
y_proba = A["y_proba"]

# Curves are threshold-independent; compute once.
fpr, tpr, _ = roc_curve(y_test, y_proba)
prec, rec, _ = precision_recall_curve(y_test, y_proba)


def metrics_at(t):
    y_pred = (y_proba >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    return dict(
        TP=int(tp), TN=int(tn), FP=int(fp), FN=int(fn),
        precision=precision_score(y_test, y_pred, zero_division=0),
        recall=recall_score(y_test, y_pred, zero_division=0),
        f1=f1_score(y_test, y_pred, zero_division=0),
        accuracy=accuracy_score(y_test, y_pred),
    )


# ------------------------------------------------------------------ Header
st.title("🔎 Loom — False-Information Domain Early Warning")
st.caption(
    "Prototype platform for the Trust & Safety team. The model scores each domain "
    "0–1 on how likely it is to be a false-information site. **You** choose the cut-off "
    "(threshold) at which a domain gets flagged — this app shows the consequences live."
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Best model", A["best_name"])
c2.metric("PR-AUC (test)", f"{A['test_ap']:.3f}",
          help="Area under the Precision-Recall curve — the key score for imbalanced data.")
c3.metric("ROC-AUC (test)", f"{A['test_roc']:.3f}")
c4.metric("Naive baseline acc.", f"{A['baseline_acc']:.1%}",
          help="Accuracy if you flagged nothing. Any useful model must add value beyond this.")

st.divider()

# ------------------------------------------------------------------ Sidebar
st.sidebar.header("⚙️ Decision threshold")
threshold = st.sidebar.slider("Flag a domain when its score ≥", 0.0, 1.0, 0.50, 0.01)

st.sidebar.markdown(
    "- **Lower** → catch more bad domains, but more false alarms.\n"
    "- **Higher** → fewer false alarms, but more bad domains slip through."
)

# Operational threshold guidance (maps to the case's threshold questions).
with st.sidebar.expander("📌 Threshold guidance"):
    order = np.argsort(-y_proba)
    sorted_proba = y_proba[order]
    sorted_true = y_test[order]
    # lowest threshold with zero false positives
    no_fp_t = None
    for t in np.unique(np.round(y_proba, 4))[::-1]:
        m = metrics_at(t)
        if m["FP"] == 0 and m["TP"] > 0:
            no_fp_t = t
            break
    # highest threshold with fewer than 10 false negatives
    lt10_fn_t = None
    for t in np.unique(np.round(y_proba, 4))[::-1]:
        if metrics_at(t)["FN"] < 10:
            lt10_fn_t = t
    st.markdown(
        f"- Lowest threshold with **zero false alarms**: "
        f"`{no_fp_t:.2f}`" if no_fp_t is not None else "- No FP-free threshold found")
    st.markdown(
        f"- Highest threshold with **< 10 missed** bad domains: "
        f"`{lt10_fn_t:.2f}`" if lt10_fn_t is not None else "- None found")

m = metrics_at(threshold)

# ------------------------------------------------------------------ Live metrics
st.subheader(f"Outcomes at threshold = {threshold:.2f}")
k1, k2, k3, k4 = st.columns(4)
k1.metric("✅ Caught (True Positives)", m["TP"])
k2.metric("🚫 Missed (False Negatives)", m["FN"])
k3.metric("⚠️ False alarms (False Positives)", m["FP"])
k4.metric("🟢 Correctly cleared (True Negatives)", m["TN"])

p1, p2, p3, p4 = st.columns(4)
p1.metric("Precision", f"{m['precision']:.3f}",
          help="Of domains we flag, the share that are truly false-info.")
p2.metric("Recall", f"{m['recall']:.3f}",
          help="Of all false-info domains, the share we catch.")
p3.metric("F1", f"{m['f1']:.3f}")
p4.metric("Accuracy", f"{m['accuracy']:.3f}")

st.divider()

# ------------------------------------------------------------------ Plots
left, right = st.columns([1, 1.4])

with left:
    st.markdown("##### Confusion matrix")
    fig_cm, ax = plt.subplots(figsize=(4.5, 4))
    cm = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred: Good", "Pred: Bad"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["True: Good", "True: Bad"])
    labels = [[f"TN\n{m['TN']}", f"FP\n{m['FP']}"],
              [f"FN\n{m['FN']}", f"TP\n{m['TP']}"]]
    thresh_col = cm.max() / 2
    for i in range(2):
        for j in range(2):
            ax.text(j, i, labels[i][j], ha="center", va="center", fontsize=13,
                    fontweight="bold",
                    color="white" if cm[i, j] > thresh_col else "black")
    ax.set_title(f"@ threshold {threshold:.2f}")
    st.pyplot(fig_cm)

with right:
    st.markdown("##### ROC & Precision-Recall curves (red dot = current threshold)")
    cur_fpr = m["FP"] / (m["FP"] + m["TN"]) if (m["FP"] + m["TN"]) else 0
    cur_tpr = m["TP"] / (m["TP"] + m["FN"]) if (m["TP"] + m["FN"]) else 0

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    axes[0].plot(fpr, tpr, lw=2, label=f"AUC = {A['test_roc']:.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].scatter([cur_fpr], [cur_tpr], color="red", s=110, zorder=5)
    axes[0].set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC")
    axes[0].legend(loc="lower right")

    axes[1].plot(rec, prec, lw=2, color="darkgreen", label=f"AP = {A['test_ap']:.3f}")
    axes[1].axhline(A["prevalence"], color="k", ls="--", lw=1)
    axes[1].scatter([m["recall"]], [m["precision"]], color="red", s=110, zorder=5)
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall")
    axes[1].legend(loc="lower left")
    plt.tight_layout()
    st.pyplot(fig)

st.divider()

# ------------------------------------------------------------------ Model comparison
with st.expander("📊 How the four candidate models compared (and why this one won)"):
    st.markdown(
        "All models were compared with 5-fold cross-validation and ranked by **PR-AUC** "
        "(the right metric when only ~8% of domains are false-information). The winner was "
        "calibrated so its scores behave like real probabilities — which is what makes the "
        "threshold slider meaningful."
    )
    comp = A["comparison"].copy()
    st.dataframe(
        comp.style.format({c: "{:.3f}" for c in comp.columns if c != "Model"})
            .background_gradient(subset=["PR-AUC", "ROC-AUC"], cmap="Greens"),
        width="stretch",
    )
    st.caption(
        f"Dataset: {A['n_pos']+A['n_neg']:,} domains · {A['n_features']:,} features · "
        f"{A['prevalence']:.1%} false-information. Evaluated on a held-out "
        f"{A['n_test']:,}-domain test set."
    )

# ------------------------------------------------------------------ Score new domains
with st.expander("🧪 Score new domains (upload feature CSV)"):
    st.markdown(
        "Upload a CSV with the **same feature columns** used in training "
        f"({A['n_features']:,} columns; the `domain` and `false_domain` columns are "
        "optional and ignored for scoring). Each row gets a risk score and a flag at the "
        "current threshold."
    )
    up = st.file_uploader("Feature CSV", type="csv")
    if up is not None:
        model = load_model()
        if model is None:
            st.error("`best_model.joblib` not found — run `python train.py`.")
        else:
            new = pd.read_csv(up)
            feats = A["feature_names"]
            missing = [c for c in feats if c not in new.columns]
            if missing:
                st.error(f"Missing {len(missing)} required feature columns "
                         f"(e.g. {missing[:5]}).")
            else:
                scores = model.predict_proba(new[feats])[:, 1]
                out = pd.DataFrame({"risk_score": scores})
                if "domain" in new.columns:
                    out.insert(0, "domain", new["domain"].values)
                out["flagged"] = out["risk_score"] >= threshold
                st.dataframe(out.sort_values("risk_score", ascending=False),
                             width="stretch")
                st.success(f"{int(out['flagged'].sum())} of {len(out)} domains flagged "
                           f"at threshold {threshold:.2f}.")
