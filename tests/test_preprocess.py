"""Sanity checks for src/preprocessing.py. Run: pytest"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocessing import BASE_RATE, FEATURE_ORDER, calibrate, engineer_features, preprocess

RAW_COLS = [
    'SeriousDlqin2yrs', 'RevolvingUtilizationOfUnsecuredLines', 'age',
    'NumberOfTime30-59DaysPastDueNotWorse', 'DebtRatio', 'MonthlyIncome',
    'NumberOfOpenCreditLinesAndLoans', 'NumberOfTimes90DaysLate',
    'NumberRealEstateLoansOrLines', 'NumberOfTime60-89DaysPastDueNotWorse',
    'NumberOfDependents',
]  # column order of cs-training.csv


def _df(*rows):
    return pd.DataFrame([dict(zip(RAW_COLS, r)) for r in rows])


def test_preprocess_known_row():
    out = preprocess(_df(
        (0, 2.0, 200, 2, 10.0, np.nan, 5, 0, 1, 0, 2),   # clipped / imputed row
        (0, 0.1, 40, 0, 0.1, 4000.0, 3, 0, 0, 0, 0),
    ))
    row = out.iloc[0]
    assert row['RevolvingUtilizationOfUnsecuredLines'] == 1.5
    assert row['age'] == 100
    assert row['DebtRatio'] == 5.0
    assert row['MonthlyIncome'] == 4000.0            # median of the one known value
    assert row['TotalPastDue'] == 2
    assert row['HasLatePayments'] == 1
    assert row['HighUtilization'] == 1
    assert row['IncomePerDependent'] == 4000.0 / 3
    assert not out.isna().any().any()


def test_feature_order_matches_training_columns():
    cols = [c for c in preprocess(_df((0, .3, 45, 0, .3, 5000, 5, 0, 1, 0, 1))).columns
            if c != 'SeriousDlqin2yrs']
    assert cols == FEATURE_ORDER


def test_engineer_features_matches_preprocess():
    # serving path (one borrower) must equal training path (dataframe) exactly
    args = dict(util=0.9, age=29, late3059=1, debt=0.4, income=3200,
                opencredit=7, late90=2, realestate=1, late6089=0, dependents=3)
    vec = engineer_features(**args)
    ref = preprocess(_df((0, 0.9, 29, 1, 0.4, 3200, 7, 2, 1, 0, 3)))[FEATURE_ORDER].to_numpy(float)
    assert vec.shape == (1, len(FEATURE_ORDER))
    np.testing.assert_array_equal(vec, ref)


def test_calibrate():
    assert abs(calibrate(0.5) - BASE_RATE) < 1e-12   # balanced 50% -> real base rate
    assert calibrate(0.0) == 0.0 and calibrate(1.0) == 1.0
    ps = np.linspace(0, 1, 101)
    assert (np.diff(calibrate(ps)) > 0).all()        # monotonic
