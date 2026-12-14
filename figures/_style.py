"""Shared look and helpers for the manuscript figures.

Self-contained: the figure scripts import only this module and the analysis
scripts in the parent folder (regression_models/), which read that folder's
group_utterances.csv and group_summary.csv. Figures are written to
outputs/ (this folder) as PDF and PNG.

Style: Arial, thin black axes, capped black 95% CIs, individual data shown wherever
they exist, stars on one shared row. Panel letters are capital to match the captions.

Type size matches the old poster_speech_acts_irr (Fig. 3) as printed: 1\\textwidth
corresponds to 13.5 in, so 18 pt ticks are about 9.6 pt on a 183 mm page. Nature's own
limit is 5-7 pt at final size; lower the sizes in apply() if submitting there.

Condition -> fill + marker, so identity survives greyscale printing:
  No Facilitation  grey ring (hollow)    circle
  Individual       yellow, black edge    square
  Group            dark blue, black edge circle
Raw data take the same hue, faded, and legends use the same colours as the marks.
"""
import itertools
import os
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS_DIR = os.path.dirname(HERE)          # regression_models/
OUT_DIR = os.path.join(HERE, "outputs")
SURVEY_CSV = os.path.join(ANALYSIS_DIR, "group_summary.csv")
sys.path.insert(0, ANALYSIS_DIR)              # model*.py and the Welch script

CONDS = ["Control", "Individual", "Group"]
LABEL = {"Control": "No Facilitation", "Individual": "Individual LLM", "Group": "Group LLM"}
TICK_LABEL = {"Control": "No\nFacilitation", "Individual": "Individual\nLLM", "Group": "Group\nLLM"}
# Paul Tol high-contrast: light / mid / dark, so the arms stay apart under every type
# of colour blindness and in greyscale 
COLOR = {"Control": "#8C8C8C", "Individual": "#DDAA33", "Group": "#004488"}
FACE = {"Control": "white", "Individual": "#DDAA33", "Group": "#004488"}
EDGE = {"Control": "#8C8C8C"}
MARKER = {"Control": "o", "Individual": "s", "Group": "o"}
FROM_DESCRIPTION = {"Control (No LLM involved)": "Control",
                    "Individual-level LLM": "Individual",
                    "Group-level LLM": "Group"}
INK = "black"
MUTED = "#6B6B6B"

TEXTWIDTH_IN = 13.5
MS = 10
LW = 1.2


def apply():
    """Call at the start of main(): the imported data modules set their own rcParams."""
    plt.rcParams.update(mpl.rcParamsDefault)
    plt.rcParams.update({
        "font.family": ["Arial", "DejaVu Sans"],
        "font.size": 18, "axes.labelsize": 20, "xtick.labelsize": 18,
        "ytick.labelsize": 18, "legend.fontsize": 17,
        "axes.linewidth": 0.9, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK,
        "xtick.major.width": 0.9, "ytick.major.width": 0.9,
        "xtick.major.size": 5, "ytick.major.size": 5,
        "legend.frameon": False, "legend.handletextpad": 0.3,
        "legend.columnspacing": 1.6, "pdf.fonttype": 42, "axes.unicode_minus": False,
    })


def star(p):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else None


def mean_ci(values):
    """Mean with a 95% t interval."""
    v = np.asarray(values, float)
    m = v.mean()
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return m, m - h, m + h


def point_ci(ax, x, y, lo, hi, cond, horizontal=False, ms=MS):
    """Black-edged point with a capped black 95% CI. cond=None draws a plain black point."""
    err = [[y - lo], [hi - y]] if not horizontal else [[x - lo], [hi - x]]
    bars = ax.errorbar(x, y, **({"xerr": err} if horizontal else {"yerr": err}),
                       fmt=MARKER.get(cond, "o"), ms=ms, mfc=FACE.get(cond, INK), mec=EDGE.get(cond, INK),
                       mew=2 if cond in EDGE else LW, ecolor=INK, elinewidth=LW, capsize=4, zorder=4)
    for cap in bars[1]:  # mew would otherwise thicken the caps of the No Facilitation ring
        cap.set_markeredgewidth(LW)


def strip(ax, x, values, cond, seed, spread=0.15, size=38):
    """Faded per-group or per-participant values, jittered horizontally only."""
    jitter = np.linspace(-spread, spread, len(values))
    np.random.default_rng(seed).shuffle(jitter)
    ax.scatter(x + jitter, values, s=size, marker="o", color=COLOR[cond],
               alpha=0.55, linewidths=0, zorder=2)


def strip_likert(ax, x, values, cond, seed):
    """Faded ratings, jittered both ways; jitter stays symmetric at the 1 and 5 rows."""
    rng = np.random.default_rng(seed)
    ax.scatter(x + rng.uniform(-0.09, 0.09, len(values)), values + rng.uniform(-0.1, 0.1, len(values)),
               s=11, color=COLOR[cond], alpha=0.55, linewidths=0, zorder=2)


def bracket(ax, x1, x2, y, tip, text, size=20):
    ax.plot([x1, x1, x2, x2], [y - tip, y, y, y - tip], color=INK, lw=0.9, clip_on=False)
    ax.text((x1 + x2) / 2, y - tip * 0.55, text, ha="center", va="bottom", fontsize=size)


def handle(cond, ms=MS):
    return Line2D([], [], ls="", marker=MARKER[cond], ms=ms, mfc=FACE[cond], mec=EDGE.get(cond, INK),
                  mew=2 if cond in EDGE else LW, label=LABEL[cond])


def panel_letter(fig, letter, x=0.012, y=0.985):
    fig.text(x, y, letter, ha="left", va="top", fontsize=27, fontweight="bold")


def save(fig, stem):
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        out = os.path.join(OUT_DIR, f"{stem}.{ext}")
        fig.savefig(out, dpi=300)
        print(f"saved {out}")
    plt.close(fig)


def count_figure(stem, values, ylabel, letter, pairs=()):
    """Half-width figure: per-group counts, mean + 95% CI per condition, mean labelled.

    values maps condition -> counts; pairs holds (cond_a, cond_b, p) to bracket.
    """
    apply()
    fig, ax = plt.subplots(figsize=(TEXTWIDTH_IN * 0.49, 5.4))
    ymax = max(np.max(v) for v in values.values())
    for i, c in enumerate(CONDS):
        strip(ax, i, values[c], c, seed=20260423 + i)
        m, lo, hi = mean_ci(values[c])
        point_ci(ax, i, m, lo, hi, c)
        ax.text(i + 0.21, m, f"{m:.1f}", va="center", fontsize=18)
        print(f"{c:11s} mean {m:.2f} [{lo:.2f}, {hi:.2f}]")
    for a, b, p in pairs:
        y = ymax * 1.1
        bracket(ax, CONDS.index(a), CONDS.index(b), y, ymax * 0.025, star(p))
    ax.set_xticks(range(3), [TICK_LABEL[c] for c in CONDS])
    ax.set_xlim(-0.5, 2.6)
    ax.set_ylim(-0.05 * ymax, ymax * (1.22 if pairs else 1.05))
    ticks = MaxNLocator(integer=True, steps=[1, 2, 5, 10]).tick_values(0, ymax)
    ax.set_yticks([t for t in ticks if 0 <= t <= ymax])
    ax.set_ylabel(ylabel)
    fig.tight_layout(rect=(0.03, 0, 1, 1))
    panel_letter(fig, letter)
    save(fig, stem)


def one_tailed_mwu_pairs(values):
    """Condition pairs (earlier arm < later arm) significant in a one-tailed
    Mann-Whitney U at p < .05, as (cond_a, cond_b, p) for count_figure brackets."""
    pairs = []
    for a, b in itertools.combinations(CONDS, 2):
        p = stats.mannwhitneyu(values[a], values[b], alternative="less").pvalue
        print(f"MWU one-tailed {a} < {b}: p={p:.4f}")
        if p < .05:
            pairs.append((a, b, p))
    return pairs


# ------------------------------------------------------------------ survey data
# Survey item -> full question text (tick labels of the survey figures).
QUESTION_MAP = {
    "dialogue_management": "Our discussion flowed smoothly without interruptions.",
    "information_pooling": "I actively asked for other team members' knowledge or expertise.",
    "reaching_consensus": "We carefully evaluated different options before agreeing.",
    "time_management": "We kept track of time and adjusted our pace accordingly.",
    "reciprocal_interaction": "We treated each other with respect and as equals.",
    "individual_task_orientation": "I stayed focused and motivated throughout the task.",
    "mental_demand": "How mentally demanding was the task?",
    "temporal_demand": "How hurried or rushed was the pace of the task?",
    "performance": "How successful were you in accomplishing what you were asked to do?",
    "effort": "How hard did you have to work to accomplish your level of performance?",
    "frustration": "How insecure, discouraged, irritated, stressed, and annoyed were you?",
}
ALL3 = list(FROM_DESCRIPTION)
FAMILIES = {
    "Task Feedback (PostSurveyTask)": (
        ["dialogue_management", "information_pooling", "reaching_consensus",
         "time_management", "reciprocal_interaction", "individual_task_orientation"], ALL3),
    "Cognitive Load (NASA-TLX)": (
        ["mental_demand", "temporal_demand", "performance", "effort", "frustration"], ALL3),
}


def survey_long(metrics, conditions):
    """Per-participant long frame: group_id, condition_description, item, value."""
    df = pd.read_csv(SURVEY_CSV)
    frames = [df[["group_id", "condition_description"] + [f"p{i}_{m}" for m in metrics]]
              .rename(columns={f"p{i}_{m}": m for m in metrics}) for i in (1, 2, 3)]
    out = pd.concat(frames, ignore_index=True)
    out = out[out.condition_description.isin(conditions)]
    long = out.melt(id_vars=["group_id", "condition_description"], value_vars=metrics,
                    var_name="item", value_name="value")
    long["value"] = pd.to_numeric(long.value, errors="coerce")
    return long.dropna(subset=["value"])


def pairwise_pvalues(sub, conditions):
    """Cluster-robust (by group) pairwise p-values for one item: Wald contrasts
    between condition means on an OLS fit with the first condition as reference."""
    ref = conditions[0]
    fit = smf.ols(f"value ~ C(condition_description, Treatment('{ref}'))", data=sub).fit(
        cov_type="cluster", cov_kwds={"groups": sub.group_id})
    params = list(fit.params.index)

    def row(cond):
        v = np.zeros(len(params))
        v[params.index("Intercept")] = 1.0
        if cond != ref:
            v[params.index(next(p for p in params if p.endswith(f"T.{cond}]")))] = 1.0
        return v

    return {(a, b): fit.t_test(row(b) - row(a)).pvalue.item()
            for a, b in itertools.combinations(conditions, 2)}


def survey_figure(stem, family, wrap):
    """Full-width figure of Likert items: raw ratings under cluster-robust means and CIs.

    Same specification as model4_usability_ols.py, with the No Facilitation arm
    added. Cell means come from a no-intercept fit so each CI is on the mean.
    """
    import textwrap

    apply()
    metrics, conditions = FAMILIES[family]
    long = survey_long(metrics, conditions)
    long["cond"] = long.condition_description.map(FROM_DESCRIPTION)
    offsets = dict(zip(CONDS, (-0.24, 0, 0.24)))

    fig, ax = plt.subplots(figsize=(TEXTWIDTH_IN, 7.0))
    for x, item in enumerate(metrics):
        sub = long[long["item"] == item]
        m = smf.ols("value ~ C(cond) - 1", data=sub).fit(
            cov_type="cluster", cov_kwds={"groups": sub.group_id.astype(str)})
        for k, c in enumerate(CONDS):
            term = f"C(cond)[{c}]"
            lo, hi = m.conf_int().loc[term]
            strip_likert(ax, x + offsets[c], sub.loc[sub.cond == c, "value"].to_numpy(float), c,
                         seed=20260423 + 10 * x + k)
            point_ci(ax, x + offsets[c], m.params[term], lo, hi, c, ms=9)
        pvals = pairwise_pvalues(sub, conditions)
        print(f"{item:30s}", {f"{a[:3]}-{b[:3]}": round(p, 3) for (a, b), p in pvals.items()})
        for k, ((a, b), p) in enumerate(pvals.items()):
            if star(p):
                bracket(ax, x + offsets[FROM_DESCRIPTION[a]], x + offsets[FROM_DESCRIPTION[b]],
                        5.35 + k * 0.2, 0.04, star(p))
    ax.set_xticks(range(len(metrics)),
                  [textwrap.fill(QUESTION_MAP[m], wrap) for m in metrics])
    ax.set_xlim(-0.55, len(metrics) - 0.45)
    ax.set_yticks(range(1, 6))
    ax.set_ylim(0.75, 5.25)
    ax.set_ylabel("Rating (1–5)")
    ax.legend(handles=[handle(c) for c in CONDS], loc="lower center", ncol=3,
              bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    save(fig, stem)
