"""Shared figure style for every step of the project.

* One fixed colour per sector (:data:`SECTOR_COLORS`), used in all figures.
  Colours follow the sector, never its rank.
* Single-series charts that do not represent a sector use the neutral
  :data:`NEUTRAL` ink, so that no colour is mistaken for a sector.
* Magnitudes use a single-hue sequential ramp (:data:`SEQUENTIAL_CMAP`).

The sector palette is the first six slots of a categorical palette validated
for colour-vision deficiency on adjacent pairs, in its validated order.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from bc4 import config

# ---------------------------------------------------------------------------
# Colours
# ---------------------------------------------------------------------------

_CATEGORICAL: tuple[str, ...] = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")

#: Fixed colour per sector, in canonical sector order.
SECTOR_COLORS: dict[str, str] = dict(zip(config.SECTOR_ORDER, _CATEGORICAL, strict=True))

#: Ink for text, axes and non-sector single series.
TEXT_PRIMARY: str = "#191919"
TEXT_SECONDARY: str = "#666666"
NEUTRAL: str = "#4d4d4d"
NEUTRAL_LIGHT: str = "#b3b3b3"
GRID: str = "#e6e6e6"

#: Fill for the EAD-share reference bars in paired-bar charts.
EAD_REFERENCE_COLOR: str = "#d4d4d4"

#: Single-hue (blue) sequential ramp for magnitudes (heatmaps).
SEQUENTIAL_CMAP: LinearSegmentedColormap = LinearSegmentedColormap.from_list(
    "bc4_blue",
    ["#f5f9fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
)

FIGSIZE_WIDE: tuple[float, float] = (9.0, 5.0)
FIGSIZE_SQUARE: tuple[float, float] = (7.0, 6.0)
SAVE_DPI: int = 200

_RC: dict[str, object] = {
    "figure.figsize": FIGSIZE_WIDE,
    "figure.dpi": 110,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": TEXT_SECONDARY,
    "axes.labelcolor": TEXT_PRIMARY,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 12,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.frameon": False,
    "legend.fontsize": 10,
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "lines.linewidth": 2.0,
    "lines.markersize": 7,
    "savefig.dpi": SAVE_DPI,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
}


def sector_color(sector: str) -> str:
    """Colour of a sector; raises ``KeyError`` for unknown sectors."""
    return SECTOR_COLORS[sector]


def apply_style() -> None:
    """Apply the project style globally (e.g. at the top of a notebook)."""
    mpl.rcParams.update(_RC)


@contextmanager
def project_style() -> Iterator[None]:
    """Context manager applying the project style temporarily."""
    with mpl.rc_context(_RC):
        yield


# ---------------------------------------------------------------------------
# Axis helpers
# ---------------------------------------------------------------------------


def eur_m_formatter(max_decimals: int = 2) -> FuncFormatter:
    """Tick formatter for axes whose data are in EUR: shows EUR millions.

    Uses up to ``max_decimals`` decimals and drops trailing zeros, so ticks
    at 2.5 M read "2.5" rather than a misleading rounded "2".
    """

    def _fmt(v: float, _pos: int) -> str:
        text = f"{v / config.EUR_PER_MILLION:,.{max_decimals}f}"
        return text.rstrip("0").rstrip(".") if "." in text else text

    return FuncFormatter(_fmt)


def percent_formatter(max_decimals: int = 1) -> FuncFormatter:
    """Tick formatter for axes whose data are already in percent (0-100).

    Uses up to ``max_decimals`` decimals and drops trailing zeros, so a tick
    at 2.5 reads "2.5%" rather than a misleading rounded "2%".
    """

    def _fmt(v: float, _pos: int) -> str:
        text = f"{v:,.{max_decimals}f}"
        text = text.rstrip("0").rstrip(".") if "." in text else text
        return f"{text}%"

    return FuncFormatter(_fmt)


def add_source_note(fig: Figure, text: str = "Source: Banco Meridian loan book (portfolio_data.csv); own calculations.") -> None:
    """Small source line at the bottom-left of the figure."""
    fig.text(0.01, -0.02, text, fontsize=8, color=TEXT_SECONDARY, ha="left", va="top")


def label_bars(ax: Axes, labels: list[str], horizontal: bool = True, pad: float = 3.0) -> None:
    """Write a text label at the end of each bar of the first bar container.

    Labels sit on a white box so reference lines never cross the text.
    """
    container = ax.containers[0]
    texts = ax.bar_label(container, labels=labels, padding=pad, fontsize=9, color=TEXT_PRIMARY)
    for t in texts:
        t.set_bbox({"facecolor": "white", "edgecolor": "none", "pad": 1.0})
        t.set_zorder(5)
    if horizontal:
        ax.margins(x=0.18)
    else:
        ax.margins(y=0.15)


def paired_share_bars(
    ax: Axes,
    labels: list[str],
    ead_share: np.ndarray,
    other_share: np.ndarray,
    other_colors: list[str],
    ratio: np.ndarray,
) -> None:
    """Grouped horizontal bars: share of EAD (grey reference) vs share of another total.

    Used for "share of EL vs share of EAD" (Step 2) and "share of capital vs
    share of EAD" (Step 3). Each coloured bar is labelled with its share and
    the ratio ``other_share / ead_share`` (bold when above 1).

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    labels : list[str]
        Row labels (top row = last element, as in ``barh``).
    ead_share, other_share : numpy.ndarray
        Shares in percent (0-100).
    other_colors : list[str]
        Fill of each coloured bar (e.g. sector colours).
    ratio : numpy.ndarray
        ``other_share / ead_share``.
    """
    y = np.arange(len(labels))
    h = 0.38
    ref = ax.barh(y + h / 2, ead_share, height=h, color=EAD_REFERENCE_COLOR, label="Share of total EAD")
    bars = ax.barh(y - h / 2, other_share, height=h, color=other_colors)
    for rect_ead, rect_other, s_ead, s_other, r in zip(ref, bars, ead_share, other_share, ratio):
        ax.annotate(f"{s_ead:.1f}%", xy=(rect_ead.get_width(), rect_ead.get_y() + h / 2), xytext=(3, 0),
                    textcoords="offset points", va="center", fontsize=8, color=TEXT_SECONDARY)
        ax.annotate(f"{s_other:.1f}%  (x{r:.2f})", xy=(rect_other.get_width(), rect_other.get_y() + h / 2),
                    xytext=(3, 0), textcoords="offset points", va="center", fontsize=9, color=TEXT_PRIMARY,
                    fontweight="bold" if r > 1 else "normal")
    ax.set_yticks(y, labels)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(percent_formatter())
    ax.margins(x=0.22)


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------


def save_figure(fig: Figure, name: str, figures_dir: Path = config.FIGURES_DIR) -> Path:
    """Save ``fig`` as ``<figures_dir>/<name>.png`` with the project settings."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / f"{name}.png"
    fig.savefig(path, dpi=SAVE_DPI, bbox_inches="tight", facecolor="white")
    return path


def close(fig: Figure) -> None:
    """Close a figure to free memory (pipeline mode)."""
    plt.close(fig)
