"""Fig. S2: messages, Gini, latency and interventions by condition.

Data: ../group_utterances.csv, summarised by load() below. Dots are groups (A-C) or
participants (D); markers are means with 95% t CIs; diamonds are medians. In D, values
above the axis are drawn as triangles, and the means and medians still use them.

  A  human messages per group
  B  Gini coefficient of total words per participant, within group
  C  median gap (s) between consecutive human messages, per group
  D  interventions each participant was exposed to, by type: private interventions
     addressed to them (Individual LLM) or every public intervention (Group LLM)

Output: outputs/fig_composite_4panel.{pdf,png}
Run:    python figS2_composite_4panel.py
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import _style as S

INPUT_CSV = os.path.join(S.ANALYSIS_DIR, "group_utterances.csv")
IV_TYPES = ("summarization", "nudging", "devils_advocate")


def gini(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def load():
    """(groups, people): per-group panel A-C values and per-participant panel D counts."""
    d = pd.read_csv(INPUT_CSV)
    d["cond"] = d.condition_description.map(S.FROM_DESCRIPTION)
    if d.cond.isna().any():
        raise RuntimeError("unmapped condition_description")

    h = d[d.source == "human"].copy()
    h["words"] = h.content.fillna("").astype(str).str.split().str.len()
    msgs = h.groupby("group_id").size().rename("messages")
    words = h.groupby(["group_id", "sender_label"]).words.sum()
    gin = words.groupby("group_id").apply(gini).rename("gini")
    hs = h.sort_values(["group_id", "conversation_seconds"])
    gaps = hs.groupby("group_id").conversation_seconds.diff()
    lat = gaps.groupby(hs.group_id).median().rename("latency")
    groups = pd.concat([msgs, gin, lat], axis=1)
    groups["cond"] = d.groupby("group_id").cond.first()

    members = (h[["group_id", "sender_label"]].drop_duplicates()
               .merge(d.groupby("group_id").cond.first().reset_index(), on="group_id"))
    iv = d[d.type_of_intervention.notna()].copy()
    iv["itype"] = iv.type_of_intervention.str.strip().str.lower()
    priv = (iv[iv.source == "llm_private"]
            .groupby(["group_id", "recipient", "itype"]).size()
            .rename("n").reset_index()
            .rename(columns={"recipient": "sender_label"}))
    pub = (iv[iv.source == "llm_public"]
           .groupby(["group_id", "itype"]).size().rename("n").reset_index())
    rows = []
    for key in IV_TYPES:
        m = members.copy()
        m["itype"] = key
        ind = (m[m.cond == "Individual"]
               .merge(priv[priv.itype == key], on=["group_id", "sender_label", "itype"], how="left"))
        grp = (m[m.cond == "Group"]
               .merge(pub[pub.itype == key], on=["group_id", "itype"], how="left"))
        rows.append(pd.concat([ind, grp], ignore_index=True))
    people = pd.concat(rows, ignore_index=True)
    people["n"] = people.n.fillna(0.0)
    return groups, people

MEDIAN_DX = 0.13
MS = 10
INTERVENTIONS = [("summarization", "Summary"), ("nudging", "Nudge"), ("devils_advocate", "Devil's\nadvocate")]
D_TOP = 8.3


def summary(ax, x, v, cond, dx=MEDIAN_DX):
    m, lo, hi = S.mean_ci(v)
    S.point_ci(ax, x, m, lo, hi, cond, ms=MS)
    ax.plot(x + dx, np.median(v), "D", ms=9, mfc="white", mec=S.INK, mew=S.LW, zorder=5)


def group_panel(ax, groups, col, ylabel, yticks):
    for i, c in enumerate(S.CONDS):
        v = groups.loc[groups.cond == c, col].dropna().to_numpy()
        S.strip(ax, i, v, c, seed=20260928 + i, spread=0.2, size=30)
        summary(ax, i, v, c)
    ax.set_xticks(range(3), [S.TICK_LABEL[c] for c in S.CONDS])
    ax.set_xlim(-0.5, 2.5)
    ax.set_yticks(yticks)
    ax.set_ylim(0, yticks[-1])
    ax.set_ylabel(ylabel)


def intervention_panel(ax, people):
    for j, (key, _) in enumerate(INTERVENTIONS):
        for k, (c, off) in enumerate((("Individual", -0.2), ("Group", 0.2))):
            v = people.loc[(people.itype == key) & (people.cond == c), "n"].to_numpy()
            inside, above = v[v <= D_TOP], v[v > D_TOP]
            S.strip(ax, j + off, inside, c, seed=20260928 + 10 * j + k, spread=0.13, size=22)
            if len(above):
                xs = j + off + np.linspace(-0.08, 0.08, len(above))
                ax.scatter(xs, np.full(len(above), D_TOP), s=45, marker="^", color=S.COLOR[c],
                           linewidths=0, zorder=3)
            summary(ax, j + off, v, c, dx=0.1)
    ax.set_xticks(range(3), [label for _, label in INTERVENTIONS])
    ax.set_xlim(-0.55, 2.55)
    ax.set_yticks(range(0, 9, 2))
    ax.set_ylim(-0.4, D_TOP + 0.35)
    ax.set_ylabel("Interventions per participant")


def main():
    groups, people = load()
    S.apply()
    fig, axes = plt.subplots(2, 2, figsize=(S.TEXTWIDTH_IN * 0.8, 9.2))
    group_panel(axes[0, 0], groups, "messages", "Messages per group", range(0, 81, 20))
    group_panel(axes[0, 1], groups, "gini", "Gini of words\nper participant", np.arange(0, 0.41, 0.1))
    axes[0, 1].set_ylim(0, 0.42)
    group_panel(axes[1, 0], groups, "latency", "Median response\nlatency (s)", range(0, 36, 10))
    axes[1, 0].set_ylim(0, 35)
    intervention_panel(axes[1, 1], people)
    fig.legend(handles=[S.handle(c, ms=MS) for c in S.CONDS]
               + [Line2D([], [], ls="", marker="D", ms=9, mfc="white", mec=S.INK, mew=S.LW, label="Median")],
               loc="upper center", ncol=4)
    fig.tight_layout(rect=(0.02, 0, 1, 0.95), h_pad=2.5, w_pad=3)
    for ax, letter in zip(axes.ravel(), "ABCD"):
        box = ax.get_position()
        S.panel_letter(fig, letter, x=box.x0 - 0.1, y=box.y1 + 0.035)
    S.save(fig, "fig_composite_4panel")


if __name__ == "__main__":
    main()
