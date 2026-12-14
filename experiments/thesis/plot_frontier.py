#!/usr/bin/env python
"""Figure for Q10-Q12: users caught vs. meaning kept, for four ways of moving a prompt's embedding."""
import argparse

import matplotlib.pyplot as plt
import pandas as pd

INK, MUTED, GRID = "#2b2b29", "#6f6e69", "#e4e3df"
STYLE = {  # family -> (colour, marker, legend label); colours validated as a categorical set
    "self": ("#257de0", "o", "Self-aware: push away from your own past prompts"),
    "blend": ("#f47230", "s", "Move toward the topic (right end = topic only)"),
    "erase": ("#00b894", "D", "Erase shared 'author' directions (learned on other users)"),
    "noise": ("#f2a600", "^", "Random noise"),
}

parser = argparse.ArgumentParser()
parser.add_argument("--frontier", required=True)
parser.add_argument("--self", dest="self_csv", required=True)
parser.add_argument("--title", default="WildChat, about 9,900 attacked users")
parser.add_argument("--out", required=True)
args = parser.parse_args()

table = pd.concat([pd.read_csv(args.frontier), pd.read_csv(args.self_csv)])
table = table[table.attacker == "naive"]
base = table[table.family == "none"].iloc[0]
figure, ax = plt.subplots(figsize=(8.6, 5.2))
for family, (color, marker, label) in STYLE.items():
    rows = table[table.family == family]
    rows = pd.concat([base.to_frame().T, rows]).sort_values("neighbors_kept", ascending=False)
    if family == "self":  # two strengths: draw each as its own path from the start point
        for beta, style in (("b0.5", ":"), ("b1.0", "-")):
            part = rows[(rows.family == "none") | rows.strength.astype(str).str.endswith(beta)]
            ax.plot(100 * part.neighbors_kept, 100 * part.caught, color=color, lw=2, ls=style,
                    marker=marker, ms=8, mec="white", mew=1.5, zorder=4,
                    label=label + (" (full push)" if beta == "b1.0" else " (half push)"))
        continue
    ax.plot(100 * rows.neighbors_kept, 100 * rows.caught, color=color, lw=2, marker=marker,
            ms=8, mec="white", mew=1.5, label=label, zorder=3)
ax.scatter([100], [100 * base.caught], s=90, color=INK, zorder=5)
ax.annotate(f"no rewrite: {100 * base.caught:.0f}% caught", (100, 100 * base.caught),
            xytext=(4, 12), textcoords="offset points", ha="left", fontsize=9, color=INK)
topic = table[(table.family == "blend") & (table.strength.astype(str).isin(["1.0", "1"]))].iloc[0]
ax.annotate("topic only", (100 * topic.neighbors_kept, 100 * topic.caught), xytext=(6, -12),
            textcoords="offset points", fontsize=9, color=INK)
best = table[table.strength.astype(str) == "m10b1.0"].iloc[0]
ax.annotate("self-aware, 10 past prompts", (100 * best.neighbors_kept, 100 * best.caught),
            xytext=(6, -12), textcoords="offset points", fontsize=9, color=INK)
ax.set_xlim(105, 0)
ax.set_ylim(0, 32)
ax.set_xlabel("meaning kept: share of the 10 closest other-user conversations still found (%)\n"
              "← more meaning kept", fontsize=9, color=MUTED)
ax.set_ylabel("users caught at least once (%)", fontsize=9, color=MUTED)
ax.set_title(args.title + ": what does hiding cost?", fontsize=11, color=INK, loc="left")
ax.grid(color=GRID, lw=0.8)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color(GRID)
ax.tick_params(colors=MUTED, labelsize=9)
ax.legend(loc="lower left", frameon=False, fontsize=8.5)
figure.tight_layout()
figure.savefig(args.out, dpi=200, facecolor="white")
print("wrote", args.out)
