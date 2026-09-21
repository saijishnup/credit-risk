# Credit Risk Predictor

A machine learning notebook that predicts the probability of a borrower defaulting on a loan, built on the [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit/data) Kaggle dataset.

---

## Overview

| | |
|---|---|
| **Dataset** | Give Me Some Credit (Kaggle) |
| **Target** | `SeriousDlqin2yrs` — 90-day delinquency within 2 years |
| **Metric** | ROC-AUC |
| **Imbalance handling** | SMOTE (training set only) |
| **Validation** | Stratified 80/20 train-test split |

---

## Models

- Logistic Regression
- Random Forest
- Extra Trees
- XGBoost
- LightGBM
- Neural Network (MLP)
- **Ensemble** — Simple Average · AUC-Weighted Average (the weighted average is what the demo serves)

---

## Key Steps

1. **EDA** — class distribution, missing values, feature distributions, correlation heatmap
2. **Feature Engineering + Imputation** — outlier capping, median imputation, derived features (total past-due, income per dependent, debt-to-income, etc.) — all in `src/preprocessing.py`, one code path for both the notebook and the app
3. **Scaling** — standard scaling inside the pipelines that need it (LR, MLP)
4. **SMOTE** — applied only to the training set to prevent data leakage
5. **Model Training & Evaluation** — held-out test AUC per model (single stratified split, not k-fold), ROC curves, feature importances, confusion matrices
6. **Ensemble** — simple vs AUC-weighted average compared on the test set
7. **Persist artifacts** — trained models + feature list + AUC weights saved to `models/` via `joblib`
8. **Gradio demo** — standalone `app.py` loads `models/` directly; no retraining, no notebook required. Model outputs are mapped back from the SMOTE-balanced scale to the real ~6.7% default rate (`calibrate()`), so the shown probabilities are realistic

---

## Project Structure

```
Credit-Risk-Predictor.ipynb   # training notebook (data → models/ artifacts)
app.py                        # standalone Gradio demo — loads models/, no retraining
src/
  preprocessing.py            # preprocess() + engineer_features() — single source of truth
  models.py                   # pipeline/model definitions
tests/
  test_preprocess.py          # known-row check, train/serve parity, calibration
figures/                      # plots saved by the notebook
requirements.txt              # runtime deps (what app.py needs)
requirements-train.txt        # + notebook/test deps (seaborn, imbalanced-learn, pytest)
```

Run the tests: `pytest`

---

## How to Run

### 1. Train (Kaggle / Colab / Local)

1. Download `cs-training.csv` from [Kaggle](https://www.kaggle.com/c/GiveMeSomeCredit/data).
   Place it at `data/cs-training.csv`, or on Kaggle it's auto-detected, or point
   `CS_TRAINING_PATH` at it.
2. `pip install -r requirements-train.txt`
3. Run `Credit-Risk-Predictor.ipynb` top to bottom.
4. This saves trained models + feature list + AUC weights to `models/` and plots to `figures/`.

### 2. Run the demo (after training — no Kaggle/Colab needed)

```bash
pip install -r requirements.txt
python app.py
```

Opens at `http://localhost:7860`. Set `SHARE=true` for a public 72h `gradio.live` link too.

### 3. Deploy the demo (Hugging Face Spaces — persistent URL, no 72h expiry)

Push `app.py`, `src/`, `requirements.txt`, and `models/` to a new Gradio Space.

---

## Results

![Model comparison](figures/model_comparison.png)
![ROC curves](figures/roc_curves.png)

---

## Dataset

**Give Me Some Credit** — 150,000 borrower records with 10 financial features.  
Source: [https://www.kaggle.com/c/GiveMeSomeCredit](https://www.kaggle.com/c/GiveMeSomeCredit)
