"""Four ways to rank customers by their chance of owning a caravan policy."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import CategoricalNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.core.crvan_config import RULE_COLUMNS, TARGET, ModelConfig

SCORER_NAMES: tuple[str, ...] = ("two_variable_rule", "naive_bayes", "logistic", "lightgbm")


def _rule_scores(frame: pd.DataFrame) -> np.ndarray:
    """Car-policy contribution first, purchasing power to break ties (a marketer's rule, no fitting)."""
    first, second = RULE_COLUMNS
    return frame[first].to_numpy() * 100 + frame[second].to_numpy()


def score_customers(name: str, data: tuple[pd.DataFrame, pd.DataFrame], config: ModelConfig) -> np.ndarray:
    """Fit on data[0] (with target) and return a score for every row of data[1]; higher means more likely."""
    train, test = data
    if name == "two_variable_rule":
        return _rule_scores(test)
    x, y = train.drop(columns=[TARGET]).to_numpy(), train[TARGET].to_numpy()
    x_test = test.drop(columns=[TARGET], errors="ignore").to_numpy()
    if name == "naive_bayes":
        model = CategoricalNB(alpha=config.nb_alpha, min_categories=x.max(axis=0).astype(int) + 2).fit(x, y)
        return model.predict_log_proba(np.minimum(x_test, x.max(axis=0) + 1))[:, 1]
    if name == "logistic":
        model = make_pipeline(StandardScaler(), LogisticRegression(C=config.logistic_c, max_iter=3000)).fit(x, y)
        return model.predict_proba(x_test)[:, 1]
    model = lgb.LGBMClassifier(n_estimators=config.n_estimators, learning_rate=config.learning_rate,
                               num_leaves=config.num_leaves, min_child_samples=config.min_child_samples,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                               random_state=config.random_state, verbose=-1).fit(x, y)
    return model.predict_proba(x_test)[:, 1]


def hits_in_top(scores: np.ndarray, target: np.ndarray, share: float) -> int:
    """Number of policy owners among the top `share` of customers (ties broken by position)."""
    k = int(round(len(scores) * share))
    order = np.argsort(-scores, kind="stable")[:k]
    return int(target[order].sum())
