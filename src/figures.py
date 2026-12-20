"""Static figures for the README. Usage: python src/figures.py <out_dir>"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from mplsoccer import Pitch

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, NEUTRAL = "#257de0", "#f47230", "#efefef"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f9ff", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", NEUTRAL, "#f5a87f", "#c4501b"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": GRID, "savefig.dpi": 160, "savefig.facecolor": "white"})

# Names given after reading the centroid table (role_cluster_centroids.csv) for this run.
ROLE_NAMES = {0: "Low-volume holder", 1: "Progressive creator", 2: "Progressive passer",
              3: "Ball carrier / runner", 4: "Ball winner"}


def clean(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)


def xt_map(out):
    grid = np.load(out / "xt_grid.npy")
    pitch = Pitch(pitch_type="statsbomb", line_color="#9c9c9c", linewidth=1, line_zorder=2)
    fig, ax = pitch.draw(figsize=(8, 5.6))
    stat = pitch.bin_statistic([], [], bins=(grid.shape[0], grid.shape[1]))
    stat["statistic"] = grid.T
    hm = pitch.heatmap(stat, ax=ax, cmap=SEQ, edgecolor="white", lw=0.5)
    cb = fig.colorbar(hm, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("Probability the possession ends in a goal (xT)", color=INK2)
    cb.outline.set_visible(False)
    ax.set_title("Expected threat by zone, Ligue 1 2015/16 (attacking left to right)", loc="left", fontsize=11)
    fig.savefig(out / "fig1_xt_grid.png", bbox_inches="tight")


def stability(out):
    s = pd.read_csv(out / "metric_stability.csv").sort_values("season_reliability")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.barh(s["label"], s["season_reliability"], color=BLUE, height=0.6)
    ax.axvline(0.7, color=INK2, lw=1, ls="--")
    ax.text(0.705, -0.9, "0.7: usable for ranking", color=INK2, fontsize=8.5, va="bottom")
    for y, v in enumerate(s["season_reliability"]):
        ax.text(v + 0.01, y, f"{v:.2f}", va="center", fontsize=8.5, color=INK)
    ax.set_xlim(0, 1.05); ax.set_xlabel("Estimated season-long reliability (split-half, Spearman-Brown)")
    ax.set_title("Which midfielder metrics are signal and which are noise?", loc="left", fontsize=11)
    ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True); clean(ax)
    fig.savefig(out / "fig2_metric_stability.png", bbox_inches="tight")


def shortlist(out):
    d = pd.read_csv(out / "cm_metrics_adjusted_ranked.csv").head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    labels = [f"{p}  ({t}, {m:.0f} min)" for p, t, m in zip(d["player"], d["team"], d["minutes"])]
    ax.barh(labels, d["profile_score"], color=BLUE, height=0.6)
    for y, v in enumerate(d["profile_score"]):
        ax.text(v + 0.02, y, f"{v:.2f}", va="center", fontsize=8.5)
    ax.set_xlabel("Profile score (weighted z-score after regression to the mean)")
    ax.set_title("Short list: progressive box-to-box midfielders (CM, ≥900 min)", loc="left", fontsize=11)
    ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True); clean(ax)
    fig.savefig(out / "fig3_shortlist.png", bbox_inches="tight")


def roles(out):
    c = pd.read_csv(out / "role_cluster_centroids.csv", index_col=0)
    labels = pd.read_csv(out / "metric_stability.csv", index_col=0)["label"]
    n = c.pop("players")
    c.index = [f"{ROLE_NAMES.get(i, i)} (n={k})" for i, k in zip(c.index, n)]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    im = ax.imshow(c.to_numpy(), cmap=DIV, vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(range(c.shape[1]), [labels[m] for m in c.columns], rotation=35, ha="right")
    ax.set_yticks(range(c.shape[0]), c.index)
    for i in range(c.shape[0]):
        for j in range(c.shape[1]):
            ax.text(j, i, f"{c.iat[i, j]:+.1f}", ha="center", va="center", fontsize=8, color=INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("z-score vs all CMs", color=INK2); cb.outline.set_visible(False)
    ax.set_title("Midfield roles found by clustering (cluster averages)", loc="left", fontsize=11)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    fig.savefig(out / "fig4_role_clusters.png", bbox_inches="tight")


def similarity(out, target):
    d = pd.read_csv(out / "cm_metrics_adjusted_ranked.csv", index_col=0)
    sim = pd.read_csv(out / "similar_players.csv", index_col=0)
    labels = pd.read_csv(out / "metric_stability.csv", index_col=0)["label"]
    metrics = list(labels.index)
    pct = d[metrics].rank(pct=True) * 100
    t = d.index[d["player"] == target][0]
    m = sim.index[0]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ys = np.arange(len(metrics))
    for y, mt in zip(ys, metrics):
        ax.plot([pct.at[t, mt], pct.at[m, mt]], [y, y], color=GRID, lw=2, zorder=1)
    ax.scatter(pct.loc[t, metrics], ys, s=60, color=BLUE, edgecolor="white", lw=2, zorder=2, label=target)
    ax.scatter(pct.loc[m, metrics], ys, s=60, color=ORANGE, edgecolor="white", lw=2, zorder=3,
               label=f"{d.at[m, 'player']} (cosine similarity {sim.at[m, 'similarity']:.2f})")
    ax.set_yticks(ys, [labels[x] for x in metrics]); ax.set_xlim(0, 102)
    ax.set_xlabel("Percentile among Ligue 1 central midfielders (≥900 min)")
    ax.set_title(f"Closest statistical profile to {target}", loc="left", fontsize=11, pad=26)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=9)
    ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True); clean(ax)
    fig.savefig(out / "fig5_similarity.png", bbox_inches="tight")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    target = json.load(open(out / "summary.json"))["target"]
    xt_map(out); stability(out); shortlist(out); roles(out); similarity(out, target)
