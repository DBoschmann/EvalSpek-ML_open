from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
import numpy as np

from regression.utils.paths import FIGURES_DIR, ensure_dir
from regression.visualization.studies import ALGORITHM_LABELS, ALGORITHM_ORDER, SCENARIO_LABELS, SCENARIO_ORDER


matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.patches import Patch


SIGMA_COLORS = {
    "1.0": "#1f77b4",
    "2.0": "#ff7f0e",
    "3.0": "#2ca02c",
}

ALGORITHM_FAMILY_COLORS = {
    "baseline": "#495057",
    "dl": "#1c7ed6",
    "dual_head": "#d9480f",
}


@dataclass(frozen=True)
class CoverageBarRow:
    algorithm: str
    scenario: str
    sigma_to_fraction: dict[str, float]

    @property
    def x_label(self) -> str:
        algorithm_label = ALGORITHM_LABELS.get(self.algorithm, self.algorithm)
        scenario_label = SCENARIO_LABELS.get(self.scenario, self.scenario.replace("_", " "))
        return f"{algorithm_label}\n{scenario_label}"


def algorithm_family(algorithm: str) -> str:
    if algorithm in {"ridge", "svm", "random_forest", "xgboost"}:
        return "baseline"
    if algorithm.startswith("dual_head_"):
        return "dual_head"
    return "dl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot overlapping 1σ/2σ/3σ uncertainty-coverage bars from a summary CSV.")
    parser.add_argument(
        "--summary-csv",
        type=Path,
        required=True,
        help="CSV produced by regression/evaluation/uncertainty_coverage.py.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=FIGURES_DIR / "uncertainty_coverage" / "all_algorithms_uncertainty_coverage_1_2_3sigma.png",
        help="Destination figure path.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="All-Algorithm Uncertainty Coverage on Test Set\nOverlapping bars show fraction of samples with all components inside k·sigma",
        help="Plot title.",
    )
    return parser.parse_args()


def load_summary_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def build_bar_rows(rows: list[dict[str, str]]) -> list[CoverageBarRow]:
    grouped: dict[tuple[str, str], dict[str, float]] = {}
    for row in rows:
        key = (row["algorithm"], row["scenario"])
        sigma = row["sigma_multiplier"]
        grouped.setdefault(key, {})
        grouped[key][sigma] = float(row["all_components_within_fraction"])

    ordered_rows: list[CoverageBarRow] = []
    for scenario in SCENARIO_ORDER:
        for algorithm in ALGORITHM_ORDER:
            sigma_map = grouped.get((algorithm, scenario))
            if sigma_map is None:
                continue
            ordered_rows.append(CoverageBarRow(algorithm=algorithm, scenario=scenario, sigma_to_fraction=dict(sigma_map)))
    return sorted(
        ordered_rows,
        key=lambda row: (
            -row.sigma_to_fraction.get("3.0", float("-inf")),
            -row.sigma_to_fraction.get("2.0", float("-inf")),
            -row.sigma_to_fraction.get("1.0", float("-inf")),
            SCENARIO_ORDER.index(row.scenario) if row.scenario in SCENARIO_ORDER else len(SCENARIO_ORDER),
            ALGORITHM_ORDER.index(row.algorithm) if row.algorithm in ALGORITHM_ORDER else len(ALGORITHM_ORDER),
        ),
    )


def plot_overlapping_sigma_bars(bar_rows: list[CoverageBarRow], *, title: str, output_path: Path) -> Path:
    if not bar_rows:
        raise ValueError("No rows available to plot.")

    sigma_order = ["3.0", "2.0", "1.0"]
    x = np.arange(len(bar_rows), dtype=np.float64)
    width = 0.78

    fig_width = max(18.0, len(bar_rows) * 0.42)
    fig, axis = plt.subplots(figsize=(fig_width, 8.0))

    for draw_index, sigma in enumerate(sigma_order):
        heights = np.asarray([row.sigma_to_fraction.get(sigma, np.nan) for row in bar_rows], dtype=np.float64)
        axis.bar(
            x,
            heights,
            width=width,
            color=SIGMA_COLORS[sigma],
            alpha=0.30 + draw_index * 0.12,
            edgecolor=SIGMA_COLORS[sigma],
            linewidth=1.0,
            label=f"{sigma.rstrip('.0')}$\\sigma$",
        )

    axis.set_title(title)
    axis.set_ylabel("Coverage Fraction")
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    max_height = max(
        row.sigma_to_fraction.get(sigma, 0.0)
        for row in bar_rows
        for sigma in sigma_order
    )
    axis.set_ylim(0.0, min(1.0, max_height * 1.05 if max_height > 0.0 else 0.05))
    axis.set_xticks(x, [row.x_label for row in bar_rows], rotation=70, ha="right")
    for tick_label, row in zip(axis.get_xticklabels(), bar_rows):
        family = algorithm_family(row.algorithm)
        tick_label.set_color(ALGORITHM_FAMILY_COLORS[family])
        tick_label.set_fontweight("semibold")
    axis.grid(axis="y", color="#ced4da", linewidth=0.8, alpha=0.65)
    axis.set_axisbelow(True)
    sigma_handles = [
        Patch(facecolor=SIGMA_COLORS[sigma], edgecolor=SIGMA_COLORS[sigma], alpha=0.30 + index * 0.12, label=f"{sigma.rstrip('.0')}$\\sigma$")
        for index, sigma in enumerate(sigma_order)
    ]
    family_handles = [
        Patch(facecolor=ALGORITHM_FAMILY_COLORS["baseline"], edgecolor=ALGORITHM_FAMILY_COLORS["baseline"], label="Baseline"),
        Patch(facecolor=ALGORITHM_FAMILY_COLORS["dl"], edgecolor=ALGORITHM_FAMILY_COLORS["dl"], label="DL"),
        Patch(facecolor=ALGORITHM_FAMILY_COLORS["dual_head"], edgecolor=ALGORITHM_FAMILY_COLORS["dual_head"], label="Dual-Head"),
    ]
    legend_sigma = axis.legend(handles=sigma_handles, frameon=False, ncol=3, loc="upper left")
    axis.add_artist(legend_sigma)
    axis.legend(handles=family_handles, frameon=False, ncol=3, loc="upper center")

    fig.tight_layout()
    ensure_dir(output_path.parent)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> None:
    args = parse_args()
    rows = load_summary_rows(args.summary_csv)
    bar_rows = build_bar_rows(rows)
    output_path = plot_overlapping_sigma_bars(bar_rows, title=args.title, output_path=args.output_path)
    print(output_path)


if __name__ == "__main__":
    main()
