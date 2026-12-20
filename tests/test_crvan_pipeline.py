"""Tests for CRVAN: file loading, the hit counter and the scorers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.core.crvan_config import TARGET, ModelConfig
from src.ingestion.coil_loader import load_competition_data
from src.modeling.caravan_scorers import SCORER_NAMES, hits_in_top, score_customers

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


@pytest.fixture(scope="module")
def data():
    return load_competition_data(RAW_DIR)


def test_competition_shapes_and_owner_counts(data) -> None:
    assert data.train.shape == (5822, 86) and data.evaluation.shape == (4000, 85)
    assert int(data.train[TARGET].sum()) == 348 and int(data.eval_target.sum()) == 238


def test_hits_counts_owners_in_top_share() -> None:
    scores = np.array([0.9, 0.1, 0.8, 0.2, 0.7])
    target = np.array([1, 1, 0, 0, 1])
    assert hits_in_top(scores, target, 0.4) == 1   # les 2 meilleurs : 0,9 (oui) et 0,8 (non)


@pytest.mark.parametrize("name", SCORER_NAMES)
def test_every_scorer_beats_random_on_the_official_test(data, name) -> None:
    scores = score_customers(name, (data.train, data.evaluation), ModelConfig())
    assert hits_in_top(scores, data.eval_target.to_numpy(), 0.2) > 800 * 238 / 4000
