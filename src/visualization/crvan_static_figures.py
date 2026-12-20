"""Static figures for CRVAN."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.core.crvan_contracts import CrvanEvaluationReport

FIGURE_FILES: tuple[str, ...] = ("crvan_official_hits.png", "crvan_cv_spread.png", "crvan_car_policy_lift.png")
LABELS = {"two_variable_rule": "Two-variable rule\n(no fitting)", "naive_bayes": "Naive Bayes",
          "logistic": "Logistic", "lightgbm": "LightGBM"}
INK, TEAL, GREY, ROSE, AMBER = "#111827", "#0F766E", "#94A3B8", "#BE123C", "#D97706"


def _finish(axis, title: str) -> None:
    """Shared styling."""
    axis.set_title(title, loc="left", fontweight="bold", color=INK, fontsize=10)
    axis.grid(axis="y", color="#E2E8F0", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)


def plot_official_hits(report: CrvanEvaluationReport) -> plt.Figure:
    """Hits among 800 mailed customers with 90 % bootstrap intervals, the winning entry and random mailing."""
    table, pw = report.official_df, report.pairwise
    fig, axis = plt.subplots(figsize=(9, 4.4), facecolor="#F8FAFC")
    x = np.arange(len(table))
    axis.bar(x, table["hits_top_800"], color=[GREY, GREY, TEAL, TEAL], width=0.55)
    axis.errorbar(x, table["hits_top_800"], yerr=[table["hits_top_800"] - table["boot_p05"], table["boot_p95"] - table["hits_top_800"]],
                  fmt="none", ecolor=INK, capsize=4, linewidth=1)
    for xi, v in zip(x, table["hits_top_800"]):
        axis.text(xi + 0.08, v + 2, str(v), fontsize=9, color=INK)
    axis.axhline(pw["winning_entry_hits"], color=AMBER, linestyle="--", linewidth=1)
    axis.text(-0.3, pw["winning_entry_hits"] + 2, f"winning entry in 2000: {pw['winning_entry_hits']}", color=AMBER, fontsize=8)
    axis.axhline(pw["random_expectation"], color=ROSE, linestyle=":", linewidth=1)
    axis.text(-0.3, pw["random_expectation"] + 2, f"random mailing: {pw['random_expectation']:.1f}", color=ROSE, fontsize=8)
    axis.set_xticks(x, [LABELS[m] for m in table["model"]], fontsize=8)
    axis.set_ylabel(f"Policy owners among 800 mailed (of {pw['policy_owners_in_test']})")
    _finish(axis, "Official test: four scorers, 90 % bootstrap intervals")
    fig.tight_layout()
    return fig


def plot_cv_spread(report: CrvanEvaluationReport) -> plt.Figure:
    """Range of cross-validated hits (rescaled to 800 of 4,000) next to the official result."""
    cv, official = report.cv_df, report.official_df.set_index("model")
    fig, axis = plt.subplots(figsize=(9, 4.2), facecolor="#F8FAFC")
    for i, row in cv.iterrows():
        axis.plot([i, i], [row["min"], row["max"]], color=GREY, linewidth=6, solid_capstyle="round")
        axis.plot([i - 0.18, i + 0.18], [row["mean"]] * 2, color=INK, linewidth=2)
        axis.scatter(i, official.loc[row["model"], "hits_top_800"], color=AMBER, zorder=3, s=40)
    axis.scatter([], [], color=AMBER, label="Official test")
    axis.plot([], [], color=GREY, linewidth=6, label="25 CV folds, min to max")
    axis.plot([], [], color=INK, linewidth=2, label="CV mean")
    axis.legend(frameon=False, fontsize=8, loc="lower right")
    axis.set_xticks(range(len(cv)), [LABELS[m] for m in cv["model"]], fontsize=8)
    axis.set_ylabel("Hits per 800 mailed")
    _finish(axis, "Fold-to-fold spread is wider than the gaps between models")
    fig.tight_layout()
    return fig


def plot_car_policy_lift(report: CrvanEvaluationReport) -> plt.Figure:
    """Caravan ownership rate by car-policy contribution level (training customers)."""
    lift = report.lift_df[report.lift_df["customers"] >= 30]
    fig, axis = plt.subplots(figsize=(7.5, 4), facecolor="#F8FAFC")
    bars = axis.bar(lift["car_policy_level"].astype(str), lift["owner_rate"] * 100, color=TEAL, width=0.55)
    for bar, (_, row) in zip(bars, lift.iterrows()):
        axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                  f"{row['owner_rate']:.1%}\n{int(row['customers'])} customers", ha="center", fontsize=8)
    axis.set_xlabel("Car policy contribution level (PPERSAUT, levels with 30+ customers)")
    axis.set_ylabel("Caravan owners (%)")
    _finish(axis, "One variable carries most of the signal")
    fig.tight_layout()
    return fig


def render_crvan_figures(report: CrvanEvaluationReport, images_dir: Path) -> None:
    """Write the three figures."""
    images_dir.mkdir(parents=True, exist_ok=True)
    for fig, name in zip((plot_official_hits(report), plot_cv_spread(report), plot_car_policy_lift(report)), FIGURE_FILES):
        fig.savefig(images_dir / name, dpi=150, bbox_inches="tight")
        plt.close(fig)
