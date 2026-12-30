import numpy as np
import pandas as pd

V_COLS = [f"V{i}" for i in range(1, 29)]
FEATURES = V_COLS + ["log_amount", "hour"]


def load_data(path):
    """Load the raw CSV, drop exact duplicates and keep chronological order."""
    df = pd.read_csv(path).drop_duplicates()
    return df.sort_values("Time", kind="stable").reset_index(drop=True)


def make_features(df):
    """Stateless features, so training and inference cannot diverge."""
    X = df[V_COLS].copy()
    X["log_amount"] = np.log1p(df["Amount"])
    # Time is seconds since the first transaction, so this is a 24h cycle, not clock time
    X["hour"] = (df["Time"] // 3600) % 24
    return X[FEATURES]


def time_split(df, test_size=0.2):
    cut = int(len(df) * (1 - test_size))
    return df.iloc[:cut], df.iloc[cut:]
