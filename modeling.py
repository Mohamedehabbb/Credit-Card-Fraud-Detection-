import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEED = 42


def build_model(name, pos_ratio):
    """pos_ratio = negatives / positives in the training fold."""
    def logreg(sampler=None, **kw):
        steps = [StandardScaler()] + ([sampler] if sampler else [])
        return make_pipeline(*steps, LogisticRegression(max_iter=2000, **kw))

    def xgb(weight):
        return XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=4,
                             subsample=0.8, colsample_bytree=0.8, scale_pos_weight=weight,
                             eval_metric="aucpr", random_state=SEED, n_jobs=-1)

    def lgbm(weight):
        return LGBMClassifier(n_estimators=200, learning_rate=0.02, num_leaves=15,
                              min_child_samples=100, reg_lambda=1.0, scale_pos_weight=weight,
                              random_state=SEED, n_jobs=-1, verbose=-1)

    models = {
        "LogReg": lambda: logreg(),
        "LogReg + class weight": lambda: logreg(class_weight="balanced"),
        "LogReg + SMOTE": lambda: logreg(SMOTE(random_state=SEED)),
        "LogReg + undersampling": lambda: logreg(RandomUnderSampler(random_state=SEED)),
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=60, max_samples=0.3, min_samples_leaf=2,
            random_state=SEED, n_jobs=-1),
        "XGBoost": lambda: xgb(1.0),
        "XGBoost + scale_pos_weight": lambda: xgb(pos_ratio),
        "LightGBM": lambda: lgbm(1.0),
        "LightGBM + scale_pos_weight": lambda: lgbm(pos_ratio),
    }
    return models[name]()


MODEL_NAMES = [
    "LogReg", "LogReg + class weight", "LogReg + SMOTE", "LogReg + undersampling",
    "Random Forest", "XGBoost", "XGBoost + scale_pos_weight",
    "LightGBM", "LightGBM + scale_pos_weight",
]


def fit(name, X, y):
    return build_model(name, (y == 0).sum() / (y == 1).sum()).fit(X, y)


def fit_predict_fold(name, fold, X, y, n_splits=3):
    """Train on the past, predict the next block. Returns (validation index, scores)."""
    train_idx, val_idx = list(TimeSeriesSplit(n_splits=n_splits).split(X))[fold]
    model = fit(name, X.iloc[train_idx], y.iloc[train_idx])
    return val_idx, model.predict_proba(X.iloc[val_idx])[:, 1]


def business_cost(y, scores, amount, threshold, review_cost=5.0):
    """Missed fraud loses the transaction amount; every alert costs a manual review."""
    flagged = scores >= threshold
    return amount[(y == 1) & ~flagged].sum() + review_cost * flagged.sum()
