# 💳 Credit Card Fraud Detection — End-to-End Data Science Project

![Python](https://img.shields.io/badge/Python-3.12-blue) ![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange) ![Streamlit](https://img.shields.io/badge/App-Streamlit-red)

A fraud detection pipeline that goes beyond model accuracy: it evaluates on **future transactions**, chooses the alert threshold by **financial cost**, explains every alert, and ships with an interactive dashboard.

---

## 🏆 Key Results

Measured on the last 20% of transactions in time order.

| 🎯 Recall | 🔎 Precision | 📈 AUPRC | 💰 Estimated cost reduction |
|:---:|:---:|:---:|:---:|
| **79.7%** | **67.0%** | **0.793** | **63%** |

**59 of 74 frauds caught with 88 alerts**, out of 56,746 transactions. Cost compares using the model with using no model, assuming 5 per alert review.

---

## 📌 Business Problem

A missed fraud loses money. A false alarm costs investigation time and annoys a customer. The goal is to balance the two, not to maximise accuracy: with 0.17% fraud, predicting "all normal" is already 99.8% accurate.

## 📂 Dataset

[Credit Card Fraud Detection (ULB Machine Learning Group)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): 284,807 transactions over two days, 492 frauds. `V1`–`V28` are anonymised PCA components, plus `Time`, `Amount` and `Class`.

---

## 🔎 STEP 1 — Data Understanding
* No missing values.
* 1,081 exact duplicate rows removed, leaving 283,726 transactions (473 frauds).

## 📊 STEP 2 — Exploratory Analysis
![Amount and time behaviour](reports/eda.png)

* The **median** fraud (9.82) is smaller than the median normal transaction (22.00), while the mean is higher (123.87 vs 88.41).
* `V17`, `V14`, `V12` and `V10` have the strongest correlation with fraud.

## ⚙️ STEP 3 — Feature Engineering & Leakage Prevention
* `log_amount` and `hour` (position in a 24h cycle).
* Chronological train/test split.
* Scaling and resampling happen inside pipelines, on training folds only.

## 🤖 STEP 4 — Model & Imbalance Strategy Comparison
3-fold time series cross-validation:

| Model | AUPRC (mean ± std) |
|---|---|
| **XGBoost** ✅ | **0.775 ± 0.011** |
| LightGBM | 0.773 ± 0.004 |
| Random Forest | 0.772 ± 0.022 |
| XGBoost + scale_pos_weight | 0.771 ± 0.007 |
| LightGBM + scale_pos_weight | 0.758 ± 0.006 |
| LogReg + class weight | 0.746 ± 0.041 |
| LogReg + SMOTE | 0.735 ± 0.044 |
| LogReg | 0.570 ± 0.100 |
| LogReg + undersampling | 0.445 ± 0.224 |

💡 **Insights:** the top tree models are effectively tied. Imbalance handling helps logistic regression a lot, but `scale_pos_weight` did not help boosting here.

## 💰 STEP 5 — Cost-Based Threshold Optimization
A missed fraud costs its **actual amount**; each alert costs a review. The threshold (**0.064**) was chosen on out-of-fold predictions, never on the test set.

![Cost by threshold](reports/cost_curve.png)

I also tried an amount-aware rule (`score × amount > review cost`):

| Rule | CV cost | Test cost | Test recall | Test precision |
|---|---|---|---|---|
| Fixed threshold ✅ | 11,362 | 2,838 | 79.7% | 67.0% |
| Amount-aware | 11,293 | 2,387 | 32.4% | 21.1% |

CV costs are practically equal, so I kept the fixed threshold, which catches far more fraud cases. This experiment came after the first test evaluation, so its test numbers are exploratory.

## ✅ STEP 6 — Final Evaluation
| Precision-Recall | Confusion Matrix |
|---|---|
| ![PR curve](reports/pr_curve.png) | ![Confusion matrix](reports/confusion_matrix.png) |

## 🔍 STEP 7 — Explainability (SHAP)
**What drives the model overall**

![SHAP summary](reports/shap_summary.png)

**Why the highest-risk transaction was flagged**

![SHAP transaction](reports/shap_transaction.png)

---

## 🖥️ Interactive Dashboard
Upload transactions, tune the threshold and review cost, see alerts ranked by risk, and explain any of them.

```bash
streamlit run app.py
```
The bundled demo sample over-represents fraud, so its precision is not the real-world figure.

## 📁 Project Structure
```
├── app.py                 # Streamlit dashboard
├── src/                   # features, models, prediction script
├── notebooks/             # full analysis
├── tests/                 # unit tests
├── reports/               # figures
├── data/sample.csv        # demo data
├── model.joblib           # trained model + threshold
└── requirements.txt
```

## 🚀 How to Run
```bash
git clone https://github.com/Mohamedehabbb/Credit-Card-Fraud-Detection-.git
cd Credit-Card-Fraud-Detection-
pip install -r requirements.txt
streamlit run app.py
python -m pytest
```
To retrain, put `creditcard.csv` in `data/` and run `notebooks/fraud_detection.ipynb`.
To score a file: `python -m src.predict data/sample.csv`

## ⚠️ Limitations & Next Steps
* Only two days of data and 74 test frauds, so results carry wide uncertainty.
* PCA features limit business interpretation; production would also need the fitted PCA step.
* Next: drift monitoring, scheduled retraining and handling delayed fraud labels.

## 🛠 Tech Stack
Python · Pandas · NumPy · Scikit-learn · imbalanced-learn · XGBoost · LightGBM · SHAP · Matplotlib · Streamlit · Pytest
