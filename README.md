# Credit Scoring Model — Task 1
## Predict individual creditworthiness using financial history data

---

## Project Structure

```
credit_scoring_project/
├── main.py                        ← Run this to execute full pipeline
├── README.md
├── requirements.txt
├── data/
│   ├── generate_dataset.py        ← Synthetic dataset generator (2000 samples)
│   └── credit_data.csv            ← Generated dataset
├── models/
│   ├── feature_engineering.py     ← Feature engineering & preprocessing
│   └── train_evaluate.py          ← Model training, metrics, plots
├── plots/                         ← All generated charts (PNG)
│   ├── data_exploration.png
│   ├── roc_curves.png
│   ├── metrics_comparison.png
│   ├── cross_validation.png
│   ├── confusion_lr/dt/rf/gb.png
│   └── feature_importance_lr/dt/rf/gb.png
└── reports/
    └── model_results.csv          ← Summary metrics for all models
```

---

## Dataset Features (20 raw + 7 engineered = 27 total)

| Feature                  | Description                                    |
|--------------------------|------------------------------------------------|
| age                      | Applicant age (21–70)                          |
| employment_type          | Salaried / Self-Employed / Business / Unemployed|
| monthly_income           | Monthly income (INR/USD)                       |
| total_debt               | Total outstanding debt                         |
| debt_to_income_ratio     | Total debt / Annual income                     |
| credit_history_months    | Length of credit history (months)              |
| num_credit_lines         | Total credit lines                             |
| num_open_accounts        | Open accounts count                            |
| credit_utilization       | Credit used / Credit limit (0–1)               |
| payment_history_score    | Payment reliability score (0–100)              |
| missed_payments_12m      | Missed payments in last 12 months              |
| recent_inquiries         | Hard inquiries in last 6 months                |
| num_bankruptcies         | Number of past bankruptcies                    |
| has_mortgage             | Mortgage account exists (0/1)                  |
| has_auto_loan            | Auto loan exists (0/1)                         |
| savings_balance          | Savings account balance                        |

### Engineered Features
| Feature                  | Formula / Description                          |
|--------------------------|------------------------------------------------|
| income_to_debt_ratio     | Annual income / Total debt                     |
| savings_coverage_months  | Savings balance / Monthly income               |
| credit_risk_composite    | Weighted: utilization + missed + bankruptcies  |
| account_stability_ratio  | Open accounts / Total accounts                 |
| inquiry_pressure         | Recent inquiries / Years of credit history     |
| loan_diversity           | Count of loan types (0–3)                      |
| age_group                | Binned: 20s / 30s / 40s / 50s / 60+           |

---

## Models Used

| Model                | Key Hyperparameters                              |
|----------------------|--------------------------------------------------|
| Logistic Regression  | C=1.0, max_iter=1000                            |
| Decision Tree        | max_depth=8, min_samples_split=20               |
| Random Forest        | n_estimators=200, max_depth=12                  |
| Gradient Boosting    | n_estimators=150, lr=0.1, max_depth=5           |

---

## Results Summary

| Model               | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---------------------|----------|-----------|--------|----------|---------|
| Logistic Regression | 0.9875   | 0.9922    | 0.9948 | 0.9935   | 0.9930  |
| Random Forest       | 0.9750   | 0.9922    | 0.9948 | 0.9871   | 0.9746  |
| Gradient Boosting   | 0.9750   | 0.9922    | 0.9948 | 0.9871   | 0.9761  |
| Decision Tree       | 0.9725   | 0.9922    | 0.9793 | 0.9858   | 0.8822  |

**Best Model: Logistic Regression (ROC-AUC = 0.9930)**

---

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run full pipeline
```bash
python main.py
```

This will:
- Generate synthetic dataset (2000 samples)
- Apply feature engineering (27 features)
- Train 4 classifiers with 5-fold cross-validation
- Generate 13 plots (ROC, confusion matrices, feature importance, etc.)
- Save results to `reports/model_results.csv`

---

## Metrics Explained

- **Accuracy** — Overall correct predictions / total predictions
- **Precision** — Of predicted creditworthy, how many actually are
- **Recall** — Of actually creditworthy, how many were correctly identified
- **F1-Score** — Harmonic mean of Precision and Recall
- **ROC-AUC** — Area under ROC curve; measures discrimination ability (1.0 = perfect)

---

## Key Findings

1. **Payment history** is the most influential feature across all models
2. **Credit utilization** and **debt-to-income ratio** are the next strongest predictors
3. **Logistic Regression** achieved the highest ROC-AUC (0.993) — the relationship is well-captured by linear boundaries in feature space
4. **Decision Tree** shows high training accuracy but lower AUC — slight overfitting
5. **Engineered features** (composite risk, savings coverage) improved model stability

---

## Requirements

```
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
matplotlib>=3.7
seaborn>=0.12
```
