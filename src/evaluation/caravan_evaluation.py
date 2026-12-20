"""Official test hits, bootstrap uncertainty, cross-validated spread and a lift table."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

from src.core.crvan_config import (CV_REPEATS, MAILING_SIZE, N_BOOTSTRAP, N_FOLDS, RULE_COLUMNS, TARGET,
                                   WINNING_ENTRY_HITS, ModelConfig)
from src.core.crvan_contracts import CompetitionData, CrvanEvaluationReport
from src.modeling.caravan_scorers import SCORER_NAMES, hits_in_top, score_customers


def _bootstrap_hits(scores: np.ndarray, target: np.ndarray, seed: int) -> np.ndarray:
    """Hits in the top 20 % of N_BOOTSTRAP resamples of the 4,000 test customers."""
    rng = np.random.default_rng(seed)
    share = MAILING_SIZE / len(target)
    out = np.empty(N_BOOTSTRAP)
    for b in range(N_BOOTSTRAP):
        idx = rng.integers(0, len(target), len(target))
        out[b] = hits_in_top(scores[idx], target[idx], share)
    return out


def official_test(data: CompetitionData, config: ModelConfig) -> tuple[pd.DataFrame, dict]:
    """Hits among the 800 best-ranked test customers, with 90 % bootstrap intervals and pairwise win rates."""
    target = data.eval_target.to_numpy()
    rows, boots = [], {}
    for name in SCORER_NAMES:
        scores = score_customers(name, (data.train, data.evaluation), config)
        boots[name] = _bootstrap_hits(scores, target, config.random_state)   # mêmes tirages pour tous
        rows.append({"model": name, "hits_top_800": hits_in_top(scores, target, MAILING_SIZE / len(target)),
                     "boot_p05": float(np.percentile(boots[name], 5)), "boot_p95": float(np.percentile(boots[name], 95))})
    table = pd.DataFrame(rows)
    best = table.loc[table["hits_top_800"].idxmax(), "model"]
    pairwise = {"best_model": best, "share_of_resamples_best_beats": {
        other: float((boots[best] > boots[other]).mean()) for other in SCORER_NAMES if other != best}}
    pairwise["random_expectation"] = MAILING_SIZE * target.mean()
    pairwise["winning_entry_hits"] = WINNING_ENTRY_HITS
    pairwise["policy_owners_in_test"] = int(target.sum())
    return table, pairwise


def cross_validated_hits(train: pd.DataFrame, config: ModelConfig) -> pd.DataFrame:
    """Repeated 5-fold on the training customers, hits rescaled to an 800-of-4,000 mailing."""
    splitter = RepeatedStratifiedKFold(n_splits=N_FOLDS, n_repeats=CV_REPEATS, random_state=config.random_state)
    records = []
    for fold, (fit_idx, test_idx) in enumerate(splitter.split(train, train[TARGET])):
        fit, test = train.iloc[fit_idx], train.iloc[test_idx]
        for name in SCORER_NAMES:
            scores = score_customers(name, (fit, test), config)
            precision = hits_in_top(scores, test[TARGET].to_numpy(), 0.2) / round(len(test) * 0.2)
            records.append({"fold": fold, "model": name, "hits_per_800": precision * MAILING_SIZE})
    frame = pd.DataFrame(records)
    return frame.groupby("model")["hits_per_800"].agg(["mean", "std", "min", "max"]).reindex(list(SCORER_NAMES)).reset_index()


def car_policy_lift(train: pd.DataFrame) -> pd.DataFrame:
    """Caravan ownership rate by car-policy contribution level."""
    column = RULE_COLUMNS[0]
    table = train.groupby(column)[TARGET].agg(customers="size", owners="sum").reset_index()
    table["owner_rate"] = table["owners"] / table["customers"]
    table["lift"] = table["owner_rate"] / train[TARGET].mean()
    return table.rename(columns={column: "car_policy_level"})


def build_crvan_evaluation_report(data: CompetitionData, config: ModelConfig) -> CrvanEvaluationReport:
    """Run every evaluation."""
    official, pairwise = official_test(data, config)
    return CrvanEvaluationReport(official_df=official, cv_df=cross_validated_hits(data.train, config),
                                 lift_df=car_policy_lift(data.train), pairwise=pairwise)
