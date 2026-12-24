"""python make_chart.py test   ->   docs/chart_test.png, drawn from results/summary_test.json"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, SOFT, GRID, OURS, OTHER = "#191919", "#666666", "#e6e6e6", "#257de0", "#8c8c8c"
# Where each name sits relative to its point: (dx, dy in points, alignment)
PLACES = {"Patram alone": (10, 0, "left"), "Two readings agree only": (10, 6, "left"), "Arithmetic checks only": (10, 4, "left"),
          "Confidence cut-off only": (0, 14, "center"), "Our system": (0, -20, "center")}


def main(split):
    data = json.loads(Path(f"results/summary_{split}.json").read_text())
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11})
    fig, ax = plt.subplots(figsize=(8.4, 4.8), dpi=200)
    curve = [(100 * (1 - share), 100 * wrong) for share, wrong in data["risk_coverage"]]
    ax.plot(*zip(*curve), color="#bdbdbd", lw=2, zorder=1)
    top = 0
    places = PLACES if split != "cord_val" else {**PLACES, "Two readings agree only": (4, 18, "left"), "Arithmetic checks only": (10, -8, "left"),
                                                 "Confidence cut-off only": (10, 12, "left")}
    for name, (dx, dy, side) in places.items():
        s = data["systems"][name]
        x, y = 100 * s["to_person"], 100 * (1 - s["accuracy_accepted"])
        top, ours = max(top, y), name == "Our system"
        ax.scatter(x, y, s=130 if ours else 80, color=OURS if ours else OTHER, edgecolor="white", linewidth=2, zorder=3, clip_on=False)
        ax.annotate(f"{name}: {s['silent_errors']} wrong of {s['accepted']:,}", (x, y), (dx, dy), textcoords="offset points", ha=side, va="center",
                    color=INK if ours else SOFT, fontweight="bold" if ours else "normal", zorder=2,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set(xlim=(0, 60), ylim=(-top * .17, top * 1.12), xlabel="Fields sent to a person (%)", ylabel="Accepted fields that are wrong (%)")
    ax.set_yticks([t for t in ax.get_yticks() if 0 <= t <= top * 1.12])
    ax.axhline(0, color="#bdbdbd", lw=1, zorder=0)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(colors=SOFT, length=0)
    ax.xaxis.label.set_color(SOFT), ax.yaxis.label.set_color(SOFT)
    fig.text(.01, .005, "Grey line: Patram's own token confidence at every possible cut-off.", color=SOFT, fontsize=9)
    fig.tight_layout(rect=(0, .03, 1, 1))
    Path("docs").mkdir(exist_ok=True)
    fig.savefig(f"docs/chart_{split}.png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "test")
