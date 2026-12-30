import numpy as np
import pandas as pd

from src.features import FEATURES, make_features, time_split
from src.modeling import business_cost


def sample():
    df = pd.DataFrame({f"V{i}": [0.0, 0.0] for i in range(1, 29)})
    return df.assign(Time=[0, 90000], Amount=[0.0, 100.0], Class=[0, 1])


def test_features():
    X = make_features(sample())
    assert list(X.columns) == FEATURES
    assert X.hour.tolist() == [0, 1]
    assert "Class" not in X


def test_split_is_chronological():
    train, test = time_split(sample(), test_size=0.5)
    assert train.Time.max() < test.Time.min()


def test_cost():
    y, scores, amount = np.array([0, 1]), np.array([0.9, 0.1]), np.array([10.0, 100.0])
    assert business_cost(y, scores, amount, 0.5) == 105.0
