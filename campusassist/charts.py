"""Charts for the report, saved as PNG files."""

from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from . import config

# These two colours stay different for colour-blind readers.
TEAL = "#009197"
ORANGE = "#de6b26"
INK = "#1f2d30"
QUIET = "#5c6b6e"
GRID = "#dfe6e6"
LIGHT_TO_DARK = LinearSegmentedColormap.from_list("teal", ["#ffffff", "#8cc5c7", TEAL, "#0b474d"])

matplotlib.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": GRID,
        "ytick.color": GRID,
        "xtick.labelcolor": QUIET,
        "ytick.labelcolor": QUIET,
        "legend.frameon": False,
        "savefig.dpi": 200,
    }
)


def _new_chart(height: float):
    figure = Figure(figsize=(6.3, height), layout="constrained")  # as wide as the text on an A4 page
    return figure, figure.add_subplot()


def compare_models(scores: dict[str, dict[str, float]], path: Path) -> None:
    """Bars with the cross-validation accuracy and macro-F1 of both models."""
    figure, axes = _new_chart(3.2)
    groups = {"accuracy": "Accuracy", "macro_f1": "Macro-F1"}
    width = 0.3
    for index, ((name, score), colour) in enumerate(zip(scores.items(), (TEAL, ORANGE))):
        places = np.arange(len(groups)) + (index - 0.5) * (width + 0.02)
        heights = [score[key] for key in groups]
        spreads = [score[f"{key}_spread"] for key in groups]
        axes.bar(places, heights, width, color=colour, label=name)
        axes.errorbar(places, heights, spreads, fmt="none", ecolor=INK, elinewidth=1, capsize=3)
        for place, height, spread in zip(places, heights, spreads):
            axes.text(place, height + spread + 0.02, f"{height:.0%}", ha="center", va="bottom")
    axes.axhline(config.TARGET_ACCURACY, color=INK, linewidth=1, linestyle=(0, (4, 3)))
    axes.text(1.52, config.TARGET_ACCURACY, f"Target\n{config.TARGET_ACCURACY:.0%}", va="center", color=QUIET)
    axes.set_xticks(range(len(groups)), groups.values())
    axes.set_xlim(-0.5, 1.5)
    axes.set_ylim(0, 1.12)
    axes.set_yticks(np.linspace(0, 1, 6))
    axes.yaxis.set_major_formatter(PercentFormatter(1))
    axes.yaxis.grid(True)
    axes.tick_params(length=0)
    axes.set_ylabel("Average of 5 folds")
    figure.legend(loc="outside upper left", ncols=2)
    figure.savefig(path)


def threshold_curve(
    thresholds: np.ndarray, answered_correctly: np.ndarray, turned_away: np.ndarray, chosen: float, path: Path
) -> None:
    """Two lines that show what we gain and lose when the threshold goes up."""
    figure, axes = _new_chart(3.2)
    axes.plot(thresholds, answered_correctly, color=TEAL, linewidth=2, label="Topic questions answered correctly")
    axes.plot(thresholds, turned_away, color=ORANGE, linewidth=2, label="Off-topic questions turned away")
    axes.axvline(chosen, color=INK, linewidth=1, linestyle=(0, (4, 3)))
    axes.text(chosen + 0.012, 1.06, f"Our threshold: {chosen:.2f}", va="center", color=QUIET)
    axes.set_xlim(0, 1)
    axes.set_ylim(0, 1.12)
    axes.set_yticks(np.linspace(0, 1, 6))
    axes.yaxis.set_major_formatter(PercentFormatter(1))
    axes.yaxis.grid(True)
    axes.tick_params(length=0)
    axes.set_xlabel("Confidence threshold")
    figure.legend(loc="outside upper left", ncols=2)
    figure.savefig(path)


def topic_scores(shares: dict[str, float], path: Path) -> None:
    """One bar for each topic: how many of its student questions got the right topic."""
    figure, axes = _new_chart(4.4)
    ranked = sorted(shares.items(), key=lambda item: item[1])
    names = [name for name, _ in ranked]
    values = [share for _, share in ranked]
    axes.barh(names, values, height=0.62, color=TEAL)
    for name, share in ranked:
        # The white box keeps the number readable where it crosses the target line.
        box = {"facecolor": "white", "edgecolor": "none", "pad": 1}
        axes.text(share + 0.012, name, f"{share:.0%}", va="center", bbox=box)
    top = len(names) - 0.5
    axes.vlines(config.TARGET_ACCURACY, -0.5, top, color=INK, linewidth=1, linestyle=(0, (4, 3)))
    target = f"Target {config.TARGET_ACCURACY:.0%}"
    axes.text(config.TARGET_ACCURACY, top, target, ha="center", va="bottom", color=QUIET)
    axes.set_xlim(0, 1.09)
    axes.set_ylim(-0.5, top + 0.6)
    axes.set_xticks(np.linspace(0, 1, 6))
    axes.xaxis.set_major_formatter(PercentFormatter(1))
    axes.xaxis.grid(True)
    axes.tick_params(length=0)
    axes.tick_params(axis="y", labelcolor=INK)
    axes.spines["bottom"].set_visible(False)
    axes.set_xlabel("Student questions with the correct topic")
    figure.savefig(path)


def confusion(counts: np.ndarray, names: list[str], path: Path) -> None:
    """A grid that shows which topics the model mixes up. Correct answers are on the diagonal."""
    figure, axes = _new_chart(5.6)
    axes.imshow(counts, cmap=LIGHT_TO_DARK, vmin=0)
    for row, column in np.argwhere(counts):
        dark = counts[row, column] > counts.max() * 0.45
        axes.text(column, row, counts[row, column], ha="center", va="center", color="white" if dark else INK)
    axes.set_xticks(range(len(names)), names, rotation=45, ha="right", rotation_mode="anchor")
    axes.set_yticks(range(len(names)), names)
    axes.set_xticks(np.arange(len(names) + 1) - 0.5, minor=True)
    axes.set_yticks(np.arange(len(names) + 1) - 0.5, minor=True)
    axes.grid(which="minor")
    axes.tick_params(which="both", length=0, labelcolor=INK)
    axes.set_xlabel("Topic the model chose")
    axes.set_ylabel("Correct topic")
    figure.savefig(path)
