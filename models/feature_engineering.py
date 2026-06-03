"""
Feature Engineering Module for Credit Scoring
Handles preprocessing, encoding, and feature creation
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split


class CreditFeatureEngineer:
    """
    Transforms raw credit data into model-ready features.
    Handles: encoding, scaling, derived features, and train/test splits.
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_columns = None
        self.is_fitted = False

    def create_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create new meaningful features from existing ones."""
        df = df.copy()

        # Income-to-debt ratio (inverse of DTI)
        df['income_to_debt_ratio'] = np.where(
            df['total_debt'] > 0,
            df['monthly_income'] * 12 / df['total_debt'],
            10.0
        )

        # Savings coverage: months of expenses covered by savings
        df['savings_coverage_months'] = np.where(
            df['monthly_income'] > 0,
            df['savings_balance'] / df['monthly_income'],
            0.0
        )

        # Credit line utilization risk: combination of utilization + missed payments
        df['credit_risk_composite'] = (
            df['credit_utilization'] * 0.5
            + df['missed_payments_12m'] / 5 * 0.3
            + df['num_bankruptcies'] / 2 * 0.2
        )

        # Account stability ratio: open accounts / total accounts
        df['account_stability_ratio'] = np.where(
            df['num_credit_lines'] > 0,
            df['num_open_accounts'] / df['num_credit_lines'],
            0.0
        )

        # Inquiry pressure: recent inquiries relative to credit history
        df['inquiry_pressure'] = np.where(
            df['credit_history_months'] > 0,
            df['recent_inquiries'] / (df['credit_history_months'] / 12),
            df['recent_inquiries']
        )

        # Loan diversity score: how many loan types the customer has
        df['loan_diversity'] = df['has_mortgage'] + df['has_auto_loan'] + df['has_personal_loan']

        # Age group bins
        df['age_group'] = pd.cut(
            df['age'],
            bins=[0, 30, 40, 50, 60, 100],
            labels=['20s', '30s', '40s', '50s', '60+']
        ).astype(str)

        # Income tier
        df['income_tier'] = pd.cut(
            df['monthly_income'],
            bins=[0, 3000, 6000, 12000, 25000, 99999],
            labels=['Low', 'Lower-Mid', 'Mid', 'Upper-Mid', 'High']
        ).astype(str)

        return df

    def encode_categoricals(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Label-encode categorical columns."""
        df = df.copy()
        cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

        for col in cat_cols:
            if fit:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
            else:
                if col in self.label_encoders:
                    le = self.label_encoders[col]
                    df[col] = df[col].astype(str).map(
                        lambda x: le.transform([x])[0] if x in le.classes_ else -1
                    )
        return df

    def prepare(self, df: pd.DataFrame, target_col: str = 'creditworthy',
                test_size: float = 0.2) -> dict:
        """
        Full pipeline: engineer features, encode, scale, split.
        Returns dict with X_train, X_test, y_train, y_test, feature_names.
        """

        # Drop raw credit score (too directly correlated — would leak target)
        drop_cols = [target_col, 'credit_score']
        df_fe = self.create_derived_features(df)
        df_enc = self.encode_categoricals(df_fe, fit=True)

        y = df_enc[target_col]
        X = df_enc.drop(columns=drop_cols, errors='ignore')

        self.feature_columns = X.columns.tolist()

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )

        X_train_scaled = pd.DataFrame(
            self.scaler.fit_transform(X_train),
            columns=self.feature_columns
        )
        X_test_scaled = pd.DataFrame(
            self.scaler.transform(X_test),
            columns=self.feature_columns
        )

        self.is_fitted = True

        return {
            'X_train': X_train_scaled,
            'X_test': X_test_scaled,
            'y_train': y_train.values,
            'y_test': y_test.values,
            'feature_names': self.feature_columns,
            'X_train_raw': X_train,
            'X_test_raw': X_test,
        }
