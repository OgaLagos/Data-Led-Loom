# Loom — False-Information Domain Early Warning

A prototype for the Loom case (UCL): an "early warning system" that scores domains
0–1 on how likely they are to be **false-information** ("fake news") sites, using only
domain-registration / WHOIS metadata.

The repo ships two deliverables built on the same model:

| File | What it is |
|---|---|
| `app.py` | An interactive **Streamlit web platform** — move a decision-threshold slider and watch the confusion matrix, precision/recall, and the operating point on the ROC and PR curves update live. |
| `loom_false_domain_classifier.ipynb` | A **Jupyter notebook** with the full analysis: pipeline, 4-model comparison, calibration, and the same threshold tool via `ipywidgets`. |

## Run the platform

```bash
git clone https://github.com/OgaLagos/Data-Led-Loom.git
cd Data-Led-Loom
git checkout claude/keen-bell-9k167d

python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py        # opens http://localhost:8501
```

The pre-trained artifacts (`model_artifacts.joblib`, `best_model.joblib`) are committed,
so the app — including the **"Score new domains"** uploader — works immediately with no
training step.

## Retrain from scratch (optional)

```bash
python train.py             # ~10 min: rebuilds both .joblib artifacts
```

`train.py` runs the full leakage-free pipeline, compares four models by cross-validated
PR-AUC, calibrates the winner, and saves the artifacts the app loads.

## What the model does

- **Data:** 4,344 domains (354 false-information, 3,990 general — ~8% prevalence), 1,140
  registration features. The `domain` identifier is dropped to prevent leakage.
- **Models compared:** Logistic Regression, Random Forest, XGBoost, HistGradientBoosting
  (all imbalance-aware), ranked by **PR-AUC** (the right metric for imbalanced data).
- **Winner:** calibrated **XGBoost** — held-out test **PR-AUC 0.754, ROC-AUC 0.958**.
- **The threshold is a business decision:** lower it to catch more bad domains (more false
  alarms); raise it to reduce false alarms (more bad domains slip through). The slider
  exists to explore exactly that trade-off.

## Files

```
app.py                              Streamlit platform
train.py                            Offline trainer -> artifacts
loom_false_domain_classifier.ipynb  Full analysis notebook
requirements.txt                    Dependencies
model_artifacts.joblib              Test predictions + comparison table (app loads this)
best_model.joblib                   Calibrated model (for scoring new domains)
domain_features_forglm.csv          Dataset (on the main branch)
loom_mini-case.pdf                  The case
```
