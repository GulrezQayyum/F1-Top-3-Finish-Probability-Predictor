# 🏎️ F1 Top-3 Finish Probability Predictor

A machine learning project that predicts the probability of a Formula 1 driver finishing in the top 3 (podium) based on historical race data, qualifying performance, and rolling driver/team statistics.

---

## 📌 Overview

This project uses XGBoost classification trained on F1 race data from 2010 onwards to estimate each driver's podium probability before a race. It achieves **84% accuracy** and a **ROC-AUC of ~0.87** on held-out test data.

---

## 📁 Dataset

The dataset is sourced from the [Ergast F1 Dataset](https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2020) available on Kaggle. Download and place `archive.zip` in the project root before running.

The following CSV files are used:

| File | Description |
|------|-------------|
| `results.csv` | Race results including finishing position and status |
| `races.csv` | Race metadata (year, circuit, etc.) |
| `drivers.csv` | Driver information |
| `qualifying.csv` | Qualifying grid positions |
| `constructors.csv` | Constructor/team information |

---

## 🧠 Features

| Feature | Description |
|---------|-------------|
| `grid` | Qualifying grid position |
| `avg_finish_last5` | Driver's average finishing position over last 5 races |
| `avg_quali_last5` | Driver's average qualifying position over last 5 races |
| `team_avg_finish` | Constructor's average finishing position over last 5 races |
| `driverRef` | Encoded driver identifier |
| `constructorId` | Encoded constructor identifier |
| `circuitId` | Encoded circuit identifier |
| `year` | Season year |

**Target:** `top3` — binary label, 1 if the driver finished in positions 1–3, 0 otherwise.

---

## ⚙️ Pipeline

```
Raw CSVs
   │
   ▼
Merge (results + races + drivers + qualifying + constructors)
   │
   ▼
Filter: statusId == 1 (finished races only) & year >= 2010
   │
   ▼
Feature Engineering (rolling averages over last 5 races per driver/team)
   │
   ▼
Drop NaN rows → Build model_data → Label Encode categoricals
   │
   ▼
Create binary target: top3 = (positionOrder <= 3)
   │
   ▼
Train/Test Split (80/20)
   │
   ▼
XGBClassifier → predict_proba → Evaluate
```

---

## 📊 Results

| Metric | Value |
|--------|-------|
| Accuracy | 84% |
| ROC-AUC (test) | ~0.87 |
| ROC-AUC (5-fold CV) | 0.747 |
| Precision (top-3) | 0.65 |
| Recall (top-3) | 0.80 |

---


## 🗂️ Project Structure

```
f1-podium-predictor/
│
├── F1_Top_3_Finish_Probability_Predictor.ipynb       # Main notebook
├── archive.zip           # Dataset
└── README.md
```

---

## 🛠️ Model Details

- **Algorithm:** XGBoost Classifier
- **n_estimators:** 500
- **max_depth:** 6
- **learning_rate:** 0.05
- **subsample:** 0.8
- **colsample_bytree:** 0.8
- **scale_pos_weight:** 6 (to handle class imbalance — ~15% of rows are podium finishes)

---

## 📦 Dependencies

- Python 3.8+
- pandas
- numpy
- scikit-learn
- xgboost
- matplotlib

---
