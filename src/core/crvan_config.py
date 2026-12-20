"""Frozen configuration for CRVAN: files, competition rules, models and paths."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

SOURCE_ZIP: str = "https://archive.ics.uci.edu/static/public/125/insurance+company+benchmark+coil+2000.zip"
TRAIN_FILE: str = "ticdata2000.txt"
EVAL_FILE: str = "ticeval2000.txt"
TARGETS_FILE: str = "tictgts2000.txt"
DICTIONARY_FILE: str = "dictionary.txt"
TARGET: str = "CARAVAN"
MAILING_SIZE: int = 800              # règle du concours : 800 clients sur 4 000
WINNING_ENTRY_HITS: int = 121        # meilleure soumission (C. Elkan, bayésien naïf)
N_BOOTSTRAP: int = 2000
CV_REPEATS: int = 5
N_FOLDS: int = 5
RULE_COLUMNS: tuple[str, str] = ("PPERSAUT", "MKOOPKLA")   # cotisation auto, classe de pouvoir d'achat


@dataclass(frozen=True)
class ModelConfig:
    """Settings for the four scorers."""

    logistic_c: float = 0.05
    n_estimators: int = 300
    learning_rate: float = 0.02
    num_leaves: int = 7
    min_child_samples: int = 40
    nb_alpha: float = 1.0
    random_state: int = 0


@dataclass(frozen=True)
class CrvanPathConfig:
    """Raw files and outputs."""

    project_root: Path
    raw_dir: Path
    artifacts_dir: Path
    results_json_path: Path
    images_dir: Path


@dataclass(frozen=True)
class CrvanPipelineConfig:
    """Master immutable configuration."""

    paths: CrvanPathConfig
    model: ModelConfig = field(default_factory=ModelConfig)

    @classmethod
    def create_default(cls, root_dir: Path) -> CrvanPipelineConfig:
        """Default paths anchored at the project root."""
        root = root_dir.resolve()
        paths = CrvanPathConfig(project_root=root, raw_dir=root / "data" / "raw", artifacts_dir=root / "artifacts",
                                results_json_path=root / "artifacts" / "results.json", images_dir=root / "images")
        return cls(paths=paths)
