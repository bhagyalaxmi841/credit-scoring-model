"""
Credit Scoring Dataset Generator
Generates a synthetic but realistic credit scoring dataset
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

np.random.seed(42)

def generate_credit_dataset(n_samples=2000):
    """
    Generate a realistic synthetic credit scoring dataset.
    Features mimic real-world credit bureau data.
    """

    # --- Demographics ---
    age = np.random.randint(21, 70, n_samples)
    employment_type = np.random.choice(
        ['Salaried', 'Self-Employed', 'Business Owner', 'Unemployed'],
        p=[0.55, 0.25, 0.12, 0.08], size=n_samples
    )

    # --- Income & Debts ---
    base_income = np.where(
        employment_type == 'Salaried', np.random.normal(55000, 20000, n_samples),
        np.where(employment_type == 'Self-Employed', np.random.normal(65000, 30000, n_samples),
        np.where(employment_type == 'Business Owner', np.random.normal(90000, 40000, n_samples),
                 np.random.normal(20000, 8000, n_samples)))
    )
    monthly_income = np.clip(base_income / 12, 1000, 50000).round(2)

    total_debt = np.random.exponential(15000, n_samples).round(2)
    debt_to_income_ratio = np.clip(total_debt / (monthly_income * 12), 0.01, 2.5).round(4)

    # --- Credit History ---
    credit_history_months = np.random.randint(6, 360, n_samples)
    num_credit_lines = np.random.randint(1, 15, n_samples)
    num_open_accounts = np.clip(np.random.randint(1, num_credit_lines + 1, n_samples), 1, 15)
    num_closed_accounts = num_credit_lines - num_open_accounts

    # Credit utilization (0 to 1)
    credit_utilization = np.clip(np.random.beta(2, 5, n_samples), 0.01, 1.0).round(4)

    # Payment history score (0 to 100) — higher is better
    payment_history_score = np.clip(
        np.random.normal(75, 20, n_samples) - (debt_to_income_ratio * 10), 0, 100
    ).round(1)

    # Missed payments in last 12 months
    missed_payments_12m = np.random.choice([0, 1, 2, 3, 4, 5], p=[0.55, 0.20, 0.12, 0.07, 0.04, 0.02], size=n_samples)

    # Recent hard inquiries (last 6 months)
    recent_inquiries = np.random.choice([0, 1, 2, 3, 4], p=[0.40, 0.30, 0.18, 0.08, 0.04], size=n_samples)

    # Bankruptcies
    num_bankruptcies = np.random.choice([0, 1, 2], p=[0.87, 0.11, 0.02], size=n_samples)

    # Loan types
    has_mortgage = np.random.choice([0, 1], p=[0.45, 0.55], size=n_samples)
    has_auto_loan = np.random.choice([0, 1], p=[0.40, 0.60], size=n_samples)
    has_personal_loan = np.random.choice([0, 1], p=[0.50, 0.50], size=n_samples)

    # Savings account balance
    savings_balance = np.clip(np.random.exponential(8000, n_samples), 0, 200000).round(2)

    # --- Derived Credit Score (FICO-like: 300–850) ---
    raw_score = (
        payment_history_score * 3.5
        + (1 - credit_utilization) * 100
        + np.log1p(credit_history_months) * 8
        + (1 - debt_to_income_ratio) * 50
        - missed_payments_12m * 25
        - recent_inquiries * 10
        - num_bankruptcies * 60
        + np.log1p(savings_balance) * 2
        + np.where(employment_type == 'Business Owner', 10,
          np.where(employment_type == 'Salaried', 5, 0))
    )
    credit_score = np.clip(raw_score + 300, 300, 850).round(0).astype(int)

    # --- Target Variable: Creditworthy (1) or Not (0) ---
    # Probability of being creditworthy based on credit score and key factors
    prob_creditworthy = (
        0.0012 * credit_score
        - 0.3 * debt_to_income_ratio
        - 0.08 * missed_payments_12m
        - 0.05 * recent_inquiries
        - 0.2 * num_bankruptcies
        + np.random.normal(0, 0.05, n_samples)
    )
    prob_creditworthy = 1 / (1 + np.exp(-prob_creditworthy))
    creditworthy = (prob_creditworthy > 0.5).astype(int)

    df = pd.DataFrame({
        'age': age,
        'employment_type': employment_type,
        'monthly_income': monthly_income,
        'total_debt': total_debt,
        'debt_to_income_ratio': debt_to_income_ratio,
        'credit_history_months': credit_history_months,
        'num_credit_lines': num_credit_lines,
        'num_open_accounts': num_open_accounts,
        'num_closed_accounts': num_closed_accounts,
        'credit_utilization': credit_utilization,
        'payment_history_score': payment_history_score,
        'missed_payments_12m': missed_payments_12m,
        'recent_inquiries': recent_inquiries,
        'num_bankruptcies': num_bankruptcies,
        'has_mortgage': has_mortgage,
        'has_auto_loan': has_auto_loan,
        'has_personal_loan': has_personal_loan,
        'savings_balance': savings_balance,
        'credit_score': credit_score,
        'creditworthy': creditworthy
    })

    return df


if __name__ == "__main__":
    df = generate_credit_dataset(2000)
    df.to_csv("credit_data.csv", index=False)
    print(f"Dataset shape: {df.shape}")
    print(f"\nClass distribution:\n{df['creditworthy'].value_counts()}")
    print(f"\nSample:\n{df.head()}")
