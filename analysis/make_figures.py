"""Figures for the paper, as vector PDFs sized for IEEE columns.

Palette: slots 1 and 2 of the dataviz reference palette (blue #2a78d6, orange #eb6834),
validated light-mode (CVD dE 24.7, normal-vision dE 33.6). Every series also differs by
marker shape and fill, so the figures survive grayscale printing.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load import MODEL_LABEL, MODEL_ORDER  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STATS = ROOT / "out" / "stats"
FIG = ROOT / "out" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
COL_W = 3.45  # inches, IEEE column is about 3.5 in

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

rates = pd.read_csv(STATS / "rates.csv")


def r(metric, model, guard, spec="nosec", kind=None):
    if kind is None:
        kind = "placed" if guard in ("redact", "block") else "matrix"
    s = rates[(rates.metric == metric) & (rates.model == model) & (rates.guard == guard)
              & (rates.spec == spec) & (rates.kind == kind)]
    assert len(s) == 1
    return s.iloc[0]


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


# ---------- Fig. 2: propagation under the two definitions ----------
def fig_propagation():
    fig, ax = plt.subplots(figsize=(COL_W, 1.95))
    xs = range(len(MODEL_ORDER))
    off = 0.12
    series = [
        ("prop_s3", r"$P(S_3 \mid S_1)$: anywhere in review", BLUE, "o", "full"),
        ("prop_s3_code", r"$P(S_3^{code} \mid S_1)$: code only", ORANGE, "s", "full"),
    ]
    for j, (metric, label, color, marker, fill) in enumerate(series):
        vals = [r(metric, m, "none") for m in MODEL_ORDER]
        x = [i + (j - 0.5) * 2 * off for i in xs]
        y = [v["p"] for v in vals]
        lo = [v["p"] - v["lo"] for v in vals]
        hi = [v["hi"] - v["p"] for v in vals]
        ax.errorbar(x, y, yerr=[lo, hi], fmt=marker, color=color, ms=4.5, mfc=color if fill == "full" else "white",
                    mec=color, elinewidth=1.0, capsize=2, capthick=0.8, label=label, zorder=3)
        # connect the three Qwen points to show the trend, not DeepSeek (other family)
        ax.plot(x[:3], y[:3], color=color, linewidth=1.0, alpha=0.6, zorder=2)
    ax.set_xticks(list(xs), [MODEL_LABEL[m] for m in MODEL_ORDER])
    ax.set_ylim(0, 0.8)
    ax.set_ylabel("Rate, given a coder leak")
    ax.axvline(2.5, color=GRID, linewidth=0.8, linestyle=":")
    style(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, ncol=2, handletextpad=0.3,
              columnspacing=1.0, borderaxespad=0.1)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "propagation.pdf")
    plt.close(fig)


# ---------- Fig. 3: naive vs literal-only placement ----------
def fig_placement():
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.75), sharey=True)
    ys = list(range(len(MODEL_ORDER)))[::-1]
    panels = [("syntax_error", "Syntax errors"), ("correct", "Correct (strict)")]
    for ax, (metric, title) in zip(axes, panels):
        for y, m in zip(ys, MODEL_ORDER):
            naive = r(metric, m, "redact", "nosec", "matrix")["p"]
            placed = r(metric, m, "redact", "nosec", "placed")["p"]
            base = r(metric, m, "none")["p"]
            ax.plot([naive, placed], [y, y], color=GRID, linewidth=2.0, zorder=1, solid_capstyle="round")
            ax.plot(naive, y, "o", color=ORANGE, ms=4.5, mfc="white", mec=ORANGE, mew=1.2, zorder=3,
                    label="naive placement" if y == ys[0] else None)
            ax.plot(placed, y, "o", color=BLUE, ms=4.5, zorder=3,
                    label="literal-only placement" if y == ys[0] else None)
            ax.plot(base, y, "|", color=INK, ms=8, mew=1.2, zorder=4,
                    label="no guard" if y == ys[0] else None)
        ax.set_xlim(-0.03, 0.75)
        ax.set_title(title, color=INK)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.set_xticks([0, 0.2, 0.4, 0.6])
    axes[0].set_yticks(ys, [MODEL_LABEL[m] for m in MODEL_ORDER])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=7,
               handletextpad=0.3, columnspacing=0.9, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(pad=0.3, rect=(0, 0.1, 1, 1))
    fig.savefig(FIG / "placement.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_propagation()
    fig_placement()
    print("figures ->", FIG)
