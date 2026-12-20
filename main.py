"""End-to-end CLI for CRVAN: replay the CoIL 2000 caravan challenge and measure how much of the ranking is luck."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

from src.core.crvan_config import CrvanPipelineConfig
from src.evaluation.caravan_evaluation import build_crvan_evaluation_report
from src.ingestion.coil_loader import load_competition_data
from src.visualization.crvan_static_figures import FIGURE_FILES, render_crvan_figures


def _records(table: pd.DataFrame) -> list[dict]:
    """JSON-ready rows."""
    return json.loads(table.to_json(orient="records"))


def execute_crvan_pipeline(root_dir: Path) -> dict:
    """Run the full pipeline, write results.json and figures, and return the results dictionary."""
    config = CrvanPipelineConfig.create_default(root_dir)
    data = load_competition_data(config.paths.raw_dir)
    report = build_crvan_evaluation_report(data, config.model)
    official = report.official_df.set_index("model")
    lift = report.lift_df.set_index("car_policy_level")
    results = {
        "dataset": {"train_customers": len(data.train), "train_owners": int(data.train["CARAVAN"].sum()),
                    "test_customers": len(data.evaluation), "test_owners": int(data.eval_target.sum())},
        "kpis": {"lightgbm_hits": int(official.loc["lightgbm", "hits_top_800"]),
                 "logistic_hits": int(official.loc["logistic", "hits_top_800"]),
                 "rule_hits": int(official.loc["two_variable_rule", "hits_top_800"]),
                 "winning_entry_hits": report.pairwise["winning_entry_hits"],
                 "random_expectation": report.pairwise["random_expectation"],
                 "share_owners_with_car_level_6": float(lift.loc[6, "owners"] / data.train["CARAVAN"].sum())},
        "official_test": _records(report.official_df),
        "pairwise": report.pairwise,
        "cross_validation": _records(report.cv_df),
        "car_policy_lift": _records(report.lift_df),
    }
    config.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    config.paths.results_json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    render_crvan_figures(report, config.paths.images_dir)
    return results


if __name__ == "__main__":
    output = execute_crvan_pipeline(Path(__file__).parent)
    print(json.dumps(output["kpis"], indent=2))
    print("Figures:", ", ".join(FIGURE_FILES))
