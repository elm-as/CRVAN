"""Download (if needed) and load the CoIL 2000 files with the column names from the dictionary."""

from __future__ import annotations

import io
import re
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from src.core.crvan_config import DICTIONARY_FILE, EVAL_FILE, SOURCE_ZIP, TARGET, TARGETS_FILE, TRAIN_FILE
from src.core.crvan_contracts import CompetitionData, CrvanDataError

EXPECTED = {"train": (5822, 86), "evaluation": (4000, 85)}


def download_competition_files(raw_dir: Path) -> None:
    """Fetch the UCI archive once; the licence allows non-commercial research use, so files are not versioned."""
    if (raw_dir / TRAIN_FILE).is_file():
        return
    raw_dir.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(SOURCE_ZIP, timeout=120) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    for name in (TRAIN_FILE, EVAL_FILE, TARGETS_FILE, DICTIONARY_FILE):
        (raw_dir / name).write_bytes(archive.read(name))


def read_column_names(raw_dir: Path) -> list[str]:
    """The 86 variable codes, in order, from lines such as '47 PPERSAUT Contribution car policies'."""
    text = (raw_dir / DICTIONARY_FILE).read_text(encoding="latin-1")
    names = [m.group(2) for m in re.finditer(r"^(\d{1,2}) ([A-Z0-9]+) ", text, flags=re.M)]
    if len(names) < 86 or names[85] != TARGET:
        raise CrvanDataError("Unexpected dictionary layout")
    return names[:86]


def load_competition_data(raw_dir: Path) -> CompetitionData:
    """Training set, evaluation set and evaluation targets, with shape checks."""
    download_competition_files(raw_dir)
    names = read_column_names(raw_dir)
    train = pd.read_csv(raw_dir / TRAIN_FILE, sep="\t", header=None, names=names)
    evaluation = pd.read_csv(raw_dir / EVAL_FILE, sep="\t", header=None, names=names[:85])
    target = pd.read_csv(raw_dir / TARGETS_FILE, header=None).iloc[:, 0].rename(TARGET)
    if train.shape != EXPECTED["train"] or evaluation.shape != EXPECTED["evaluation"] or len(target) != 4000:
        raise CrvanDataError("Unexpected file shapes")
    return CompetitionData(train=train, evaluation=evaluation, eval_target=target)
