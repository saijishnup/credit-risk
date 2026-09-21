"""Feature engineering + probability calibration shared by the training
notebook and app.py. One code path: engineer_features() calls preprocess(),
so training and serving cannot drift apart."""
import numpy as np
import pandas as pd

# Column order the models were trained on (preprocess() output minus target).
FEATURE_ORDER = [
    'RevolvingUtilizationOfUnsecuredLines', 'age',
    'NumberOfTime30-59DaysPastDueNotWorse', 'DebtRatio', 'MonthlyIncome',
    'NumberOfOpenCreditLinesAndLoans', 'NumberOfTimes90DaysLate',
    'NumberRealEstateLoansOrLines', 'NumberOfTime60-89DaysPastDueNotWorse',
    'NumberOfDependents', 'TotalPastDue', 'IncomePerDependent',
    'DebtToIncome', 'AgeGroup', 'HighUtilization', 'HasLatePayments',
]


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Clean + engineer features for the full training dataframe."""
    df = df.copy()

    # ── Cap extreme outliers ──────────────────────────────────
    df['age'] = df['age'].clip(18, 100)
    df['NumberOfTime30-59DaysPastDueNotWorse'] = df['NumberOfTime30-59DaysPastDueNotWorse'].clip(0, 20)
    df['NumberOfTime60-89DaysPastDueNotWorse'] = df['NumberOfTime60-89DaysPastDueNotWorse'].clip(0, 20)
    df['NumberOfTimes90DaysLate']              = df['NumberOfTimes90DaysLate'].clip(0, 20)
    df['RevolvingUtilizationOfUnsecuredLines'] = df['RevolvingUtilizationOfUnsecuredLines'].clip(0, 1.5)
    df['DebtRatio'] = df['DebtRatio'].clip(0, 5)

    # ── Impute missing values ────────────────────────────────
    df['MonthlyIncome'] = df['MonthlyIncome'].fillna(df['MonthlyIncome'].median())
    df['NumberOfDependents'] = df['NumberOfDependents'].fillna(df['NumberOfDependents'].median())

    # ── Engineered features ───────────────────────────────────
    df['TotalPastDue'] = (df['NumberOfTime30-59DaysPastDueNotWorse'] +
                           df['NumberOfTime60-89DaysPastDueNotWorse'] +
                           df['NumberOfTimes90DaysLate'])
    df['IncomePerDependent'] = df['MonthlyIncome'] / (df['NumberOfDependents'] + 1)
    df['DebtToIncome']       = df['DebtRatio'] * df['MonthlyIncome']
    df['AgeGroup']           = pd.cut(df['age'], bins=[0, 30, 45, 60, 100],
                                       labels=[0, 1, 2, 3]).astype(int)
    df['HighUtilization']    = (df['RevolvingUtilizationOfUnsecuredLines'] > 0.75).astype(int)
    df['HasLatePayments']    = (df['TotalPastDue'] > 0).astype(int)

    return df


def engineer_features(util, age, late3059, debt, income,
                       opencredit, late90, realestate, late6089, dependents):
    """Single borrower -> (1, 16) feature array, via preprocess()."""
    row = pd.DataFrame([{
        'RevolvingUtilizationOfUnsecuredLines': util,
        'age': age,
        'NumberOfTime30-59DaysPastDueNotWorse': late3059,
        'DebtRatio': debt,
        'MonthlyIncome': income,
        'NumberOfOpenCreditLinesAndLoans': opencredit,
        'NumberOfTimes90DaysLate': late90,
        'NumberRealEstateLoansOrLines': realestate,
        'NumberOfTime60-89DaysPastDueNotWorse': late6089,
        'NumberOfDependents': dependents,
    }]).astype(float)
    return preprocess(row)[FEATURE_ORDER].to_numpy(dtype=float)


# Real default rate of Give Me Some Credit (10,026 / 150,000).
BASE_RATE = 0.0668


def calibrate(p, base_rate=BASE_RATE):
    """Map a probability from a model trained on SMOTE-balanced data (50/50
    prior) back to the real-world prior. Prior-shift correction: odds are
    scaled by base_rate/(1-base_rate). Monotonic, so AUC is unchanged."""
    return p * base_rate / (p * base_rate + (1 - p) * (1 - base_rate))
