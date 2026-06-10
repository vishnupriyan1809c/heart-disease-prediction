# Heart Disease Risk Prediction

**Live Demo:** [Click Here](https://chd-heart-risk-predictor.streamlit.app)

Predicting a patient's 10-year risk of developing Coronary Heart Disease (CHD) using **Logistic Regression**, **Random Forest**, and **XGBoost** on 4,238 clinical records.

---

## Project Overview

Cardiovascular disease is a leading cause of death worldwide, making early prediction critically important in modern healthcare. This project explores clinical, demographic, and lifestyle indicators from the historic Framingham Heart Study to build a binary classification pipeline that accurately flags patients at risk of developing heart disease within 10 years.

**Dataset:** Framingham Heart Study Dataset — 4,238 records, 15 features  
**Target:** `TenYearCHD` (Binary Classification: 1 = At Risk, 0 = Healthy)

---

## What I Did

- Performed Exploratory Data Analysis (EDA) to uncover patterns and clinical correlations
- Preprocessed data — managed 645 missing values via localized Median Imputation post train-test split
- Addressed extreme class imbalance (85/15 split) using SMOTE (Synthetic Minority Over-sampling Technique)
- Standardized continuous features using `StandardScaler` to ensure stable convergence
- Built, calibrated, and compared Logistic Regression against complex tree ensembles

---

## Model Results

| Model | Testing Accuracy | CHD Recall (True Positive Rate) | ROC-AUC Score |
|---|---|---|---|
| **Logistic Regression (Production)** | **~70.0%** | **0.60** | **0.70** |
| Random Forest | Higher Baseline | Severely Underpredicted | Lower Recall |
| XGBoost | Lower Baseline | ~0.00 (Failed Minority) | Poor Recall |

Logistic Regression won — while ensemble models achieved higher raw accuracy on dominant data, they failed to recognize actual sick patients. In a clinical environment, **missing an at-risk patient (False Negative) carries an immense human cost.** Calibrated Logistic Regression delivered the optimal ROC-AUC and Recall trade-off.

---

## Key Findings

| Factor | Impact |
|---|---|
| Age & Blood Pressure | Showed the strongest positive associations with 10-year CHD risk |
| Glucose & Cholesterol | Contributed steady positive weight vectors to the overall risk mapping |
| Imbalance Vulnerability | Baseline tree models completely ignore minority class data unless optimized |

> Key Takeaway: When processing high-risk data like healthcare records, optimizing for the True Positive Rate (Recall) is significantly more vital than maintaining a high overall raw accuracy.

---

## Tech Stack

- Python, Pandas, NumPy
- Scikit-learn, XGBoost
- Imbalanced-learn (`SMOTE`)
- Matplotlib, Seaborn
- Jupyter Notebook / VS Code

---

## Files

| File | Description |
|---|---|
| `Framingham.ipynb` | Full project notebook (EDA, training, resampling, evaluation) |
| `Framingham.csv` | Original raw clinical dataset |
| `framingham_imputer.pkl` | Serialized SimpleImputer preprocessing module |
| `framingham_scaler.pkl` | Serialized StandardScaler normalization weights |
| `framingham_lr_model.pkl` | Production-ready serialized Logistic Regression weights |

---

## Author

## Live App
Try the deployed web application here: [CHD Heart Risk Predictor](https://chd-heart-risk-predictor.streamlit.app)

Built with Streamlit — enter patient clinical data and get an instant 10-year CHD risk prediction.

**Vishnupriyan** — Data Science Student  
[GitHub](https://github.com/vishnupriyan1809c)
