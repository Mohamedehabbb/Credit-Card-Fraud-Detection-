"""Score transactions: python -m src.predict transactions.csv

Input needs the columns Time, V1..V28 and Amount. Time must be measured from the
same origin as the training data.
"""
import sys

import joblib
import pandas as pd

from src.features import make_features


def main(path, model_path="model.joblib"):
    bundle = joblib.load(model_path)
    df = pd.read_csv(path)
    df["fraud_score"] = bundle["model"].predict_proba(make_features(df))[:, 1]
    df["flagged"] = df["fraud_score"] >= bundle["threshold"]
    df[["fraud_score", "flagged"]].to_csv(sys.stdout, index_label="row")


if __name__ == "__main__":
    main(sys.argv[1])
