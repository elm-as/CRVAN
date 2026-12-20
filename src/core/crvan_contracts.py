"""Contracts and exceptions for CRVAN."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


class CrvanDataError(ValueError):
    """Raised when a competition file is missing or malformed."""


@dataclass(frozen=True)
class CompetitionData:
    """Training customers (with target) and evaluation customers with their revealed targets."""

    train: pd.DataFrame
    evaluation: pd.DataFrame
    eval_target: pd.Series


@dataclass(frozen=True)
class CrvanEvaluationReport:
    """Hits per model on the official test, bootstrap intervals, cross-validation spread and lift table."""

    official_df: pd.DataFrame
    cv_df: pd.DataFrame
    lift_df: pd.DataFrame
    pairwise: dict
