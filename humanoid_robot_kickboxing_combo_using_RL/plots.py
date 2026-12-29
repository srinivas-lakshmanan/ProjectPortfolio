"""Final charts from the saved robustness results.

    .venv\\Scripts\\python plots.py --before combo2 --after robust --first strikes4
-> outputs/plot_robustness.png and outputs/plot_progress.png
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


from g1_combo.checks import OUT

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
PANELS = {
    "bag_x": ("Bag closer or farther", "shift [cm]", 100), "bag_y": ("Bag shifted sideways", "shift [cm]", 100),
    "push": ("Three pushes during the combo", "push [m/s]", 1), "friction": ("Floor friction", "coefficient, normal 0.8", 1),
    "robot_mass": ("Robot mass", "% of normal", 100), "bag_mass": ("Bag mass", "% of normal", 100),
    "motor": ("Motor strength", "% of normal", 100),
}
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID})


def load(run):
    return [json.loads((OUT / f"robustness_{run}_{t}.json").read_text()) for t in ("combo_head", "combo_leg")]


def tidy(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.set_axisbelow(True)


def robustness(before, after):
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.4), sharey=True)
    for ax, (key, (title, unit, scale)) in zip(axes.flat, PANELS.items()):
        for runs, colour in ((before, BLUE), (after, ORANGE)):
            x = [float(v) * scale for v in runs[0][key]]
            y = [50 * (a["success"] + b["success"]) for a, b in zip(runs[0][key].values(), runs[1][key].values())]
            ax.plot(x, y, color=colour, lw=2, marker="o", ms=7, mec="white", mew=1.5, clip_on=False, zorder=3)
        ax.set_title(title, loc="left", fontsize=11, fontweight="semibold")
        ax.set_xlabel(unit)
        ax.set_ylim(0, 104)
        ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        ax.grid(axis="y", color=GRID, lw=1)
        tidy(ax)
    key = axes.flat[-1]
    key.axis("off")
    for y, colour, text in ((0.75, BLUE, "Before varied training"), (0.6, ORANGE, "After varied training")):
        key.plot([0.02, 0.16], [y, y], color=colour, lw=2, marker="o", ms=7, mec="white", mew=1.5, transform=key.transAxes)
        key.text(0.22, y, text, transform=key.transAxes, va="center")
    n = before[0]["trials_each"] * 2
    key.text(0.02, 0.4, f"Each dot: {n} simulated combos,\nhalf with each ending. One\ncondition changed at a time.\nWhere only orange shows, the\ntwo policies score the same.",
             transform=key.transAxes, va="top", color=MUTED, linespacing=1.5)
    fig.suptitle("Full combos completed as conditions change", x=0.012, ha="left", fontsize=15, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.97), w_pad=2, h_pad=2)
    fig.savefig(OUT / "plot_robustness.png", dpi=150)


def progress(stages):
    """Share of combos completed when everything varies at once, after each stage of training."""
    fig, ax = plt.subplots(figsize=(8, 3.0))
    for i, (name, runs) in enumerate(stages):
        v = 50 * (runs[0]["mixed"]["success"] + runs[1]["mixed"]["success"])
        ax.barh(i, v, height=0.42, color=BLUE)
        ax.text(v + 1.2, i, f"{v:.1f}%", va="center", fontweight="semibold")
    ax.set_yticks(range(len(stages)), [n for n, _ in stages], color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    tidy(ax)
    r, n = stages[0][1][0]["mixed_ranges"], 2 * stages[0][1][0]["trials_mixed"]
    fig.suptitle("Combos completed when everything varies at once", x=0.012, ha="left", fontsize=14, fontweight="semibold")
    fig.text(0.012, 0.03, f"{n:,} simulated combos per bar. Random friction, masses, motor strength, bag shifts up to "
             f"{r['bag_x'][1] * 100:.0f} cm and pushes up to {r['push'][1]} m/s.", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))
    fig.savefig(OUT / "plot_progress.png", dpi=150)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("first", "before", "after"):
        p.add_argument(f"--{k}", required=True)
    a = p.parse_args()
    first, before, after = load(a.first), load(a.before), load(a.after)
    robustness(before, after)
    progress([("Single strikes only", first), ("+ combo practice", before), ("+ varied conditions", after)])
    print("wrote", OUT / "plot_robustness.png", OUT / "plot_progress.png")


if __name__ == "__main__":
    main()
