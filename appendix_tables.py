"""Replication code for all the statistics, and regression tables. 

Each cell shows the estimate, its 95% CI in brackets, the Wald z statistic and
the two-sided p-value. Models 1-3 also show the Group LLM vs Individual LLM
Wald contrast as its own row. Count/binary models are reported exponentiated (OR / IRR) to match
the main text. Requires \\usepackage{booktabs} in the preamble.

Multiple-comparison corrections:
  Holm   within each outcome, across its two condition contrasts
         (Individual LLM vs No Facilitation, Group LLM vs No Facilitation)
         -> accuracy, repetition and every dialogue act
  BH     Benjamini-Hochberg false discovery rate across each battery of related
         outcomes -> all 15 condition contrasts of the five dialogue acts ,
         and the eight usability items (one contrast each, so no Holm level)
The pooled any-LLM model is a single test and is not adjusted.

Run:  python appendix_tables.py
"""
import os
import sys
import warnings

import numpy as np
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests


HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model1_accuracy_logistic as m1  # noqa: E402
import model2_repetition_nb as m2  # noqa: E402
import model3_speech_acts_nb as m3  # noqa: E402
import model4_usability_ols as m4  # noqa: E402

OUT_DIR = os.path.join(HERE, "outputs", "appendix")

# Arm labels used in every table. Change here to rename everywhere.
REF_ARM = "No Facilitation"
IND_ARM = "Individual LLM"
GRP_ARM = "Group LLM"
IND, GRP = m1.IND, m1.GRP
# Column heads of the communicative-function table, in the order of m3.ACTS,
# worded as in the manuscript.
MANUSCRIPT_ACT_LABELS = ["Elicit information", "Nonspecific information",
                         "Specific information", "Consensus messages",
                         "Coordination messages"]


# ------------------------------------------------------------------ formatting
def num(x, d=2):
    """Number with a proper LaTeX minus sign."""
    s = f"{x:.{d}f}"
    return s.replace("-", "$-$")


def pval(p, sub=None):
    """'p = 0.022'; with sub='Holm' -> 'p_Holm = 0.044'."""
    lab = r"\textit{p}" + (rf"$_{{\mathrm{{{sub}}}}}$" if sub else "")
    return rf"{lab} $<$ 0.001" if p < 0.001 else rf"{lab} = {p:.3f}"


def ci(lo, hi, d=2):
    return f"[{num(lo, d)}, {num(hi, d)}]"


def zval(z):
    return rf"\textit{{z}} = {num(round(z, 2) + 0.0)}"  # + 0.0 turns -0.00 into 0.00


def term_cells(m, term, exp=True):
    """(estimate, [CI], z, p) for a fitted term; z is statsmodels' Wald statistic."""
    b = m.params[term]
    lo, hi = m.conf_int().loc[term]
    f = np.exp if exp else (lambda v: v)
    return num(f(b)), ci(f(lo), f(hi)), zval(m.tvalues[term]), pval(m.pvalues[term])


def contrast_cells(m, extra=()):
    """(ratio, [CI], z, p) for the Group LLM vs Individual LLM Wald contrast
    (statsmodels t_test), plus any adjusted p-value lines in extra."""
    tt = m.t_test(f"{GRP} - {IND} = 0")
    lo, hi = np.exp(tt.conf_int()[0])
    return (num(np.exp(float(tt.effect[0]))), ci(lo, hi),
            zval(tt.statistic.item()), pval(tt.pvalue.item())) + tuple(
                pval(p, lab) for lab, p in extra)


def holm(ps):
    return list(multipletests(ps, method="holm")[1])


def bh(ps):
    return list(multipletests(ps, method="fdr_bh")[1])


def build_table(caption, label, col_heads, coef_rows, stat_rows, note,
                size=r"\small"):
    """coef_rows: [(label, [cells or None per column])]; a cell is a tuple of
    stacked lines (estimate, [CI], p, then any adjusted p-values).
    stat_rows:  [(label, [str per column])]."""
    k = len(col_heads)
    out = [r"\begin{table}[htbp]", r"\centering", size,
           r"\setlength{\tabcolsep}{4pt}",
           rf"\caption{{{caption}}}", rf"\label{{{label}}}",
           rf"\begin{{tabular}}{{l{'c' * k}}}", r"\toprule",
           " & " + " & ".join(col_heads) + r" \\", r"\midrule"]
    for lab, cells in coef_rows:
        n_lines = max(len(c) for c in cells if c is not None)
        for i in range(n_lines):
            vals = ["" if c is None or i >= len(c) else c[i] for c in cells]
            lead = lab if i == 0 else ""
            line = lead + " & " + " & ".join(vals) + r" \\"
            if i == n_lines - 1:
                line += "[3pt]"
            out.append(line)
    out.append(r"\midrule")
    for lab, vals in stat_rows:
        out.append(lab + " & " + " & ".join(vals) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", "",
            r"\smallskip",
            r"\begin{minipage}{0.95\linewidth}\footnotesize",
            rf"\textit{{Note.}} {note}",
            r"\end{minipage}", r"\end{table}", ""]
    return "\n".join(out)


def fit_stats(models):
    """N, log-likelihood, McFadden pseudo-R2 and LR chi2 for ML models."""
    return [
        ("Observations (groups)", [str(int(m.nobs)) for m in models]),
        ("Log-likelihood", [num(m.llf) for m in models]),
        (r"Pseudo $R^2$ (McFadden)", [num(m.prsquared, 3) for m in models]),
        (r"LR $\chi^2$ (df)", [f"{num(m.llr)} ({int(m.df_model)})" for m in models]),
        (r"LR test \textit{p}", [pval(m.llr_pvalue).replace(r"\textit{p} ", "")
                                 .replace("= ", "") for m in models]),
    ]


def alpha_row(models_kinds):
    vals = []
    for m, kind in models_kinds:
        if kind == "NB2":
            lo, hi = m.conf_int().loc["alpha"]
            vals.append(f"{num(m.params['alpha'])} {ci(lo, hi)}")
        else:
            vals.append("--- (Poisson)")
    return (r"Dispersion $\alpha$ [95\% CI]", vals)


def write(name, tex):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    with open(path, "w") as f:
        f.write(tex)
    print(f"wrote {path}")


COMMON = (r"Entries are {est} with 95\% confidence intervals in brackets, Wald "
          r"\textit{{z}} statistics and two-sided \textit{{p}}-values. {ref} is the "
          r"reference category; the {grp} vs {ind} row is a Wald contrast on the same "
          r"model.").replace("{grp}", GRP_ARM).replace("{ind}", IND_ARM)
HOLM_NOTE = (r" \textit{{p}}$_{{\mathrm{{Holm}}}}$: Holm-adjusted across the two "
             r"condition contrasts{scope}.")


def arm_cells(m, extra):
    """Cells for the two condition terms, each with its adjusted p-value lines.
    extra: list (one per arm, IND then GRP) of [(label, adjusted p), ...]."""
    out = []
    for term, adj in zip((IND, GRP), extra):
        out.append(term_cells(m, term) + tuple(pval(p, lab) for lab, p in adj))
    return out


# ------------------------------------------------------------------ Model 1
def accuracy():
    d = m1.load()
    mc = smf.logit("success ~ C(condition)", data=d).fit(disp=0)
    ma = smf.logit("success ~ any_llm", data=d).fit(disp=0)
    h = holm([mc.pvalues[IND], mc.pvalues[GRP]])
    ind, grp = arm_cells(mc, [[("Holm", h[0])], [("Holm", h[1])]])
    rows = [
        (IND_ARM, [ind, None]),
        (GRP_ARM, [grp, None]),
        (f"{GRP_ARM} vs {IND_ARM}", [contrast_cells(mc), None]),
        ("Any LLM (pooled)", [None, term_cells(ma, "any_llm")]),
        ("Constant (baseline odds)",
         [term_cells(mc, "Intercept"), term_cells(ma, "Intercept")]),
    ]
    note = (COMMON.format(est="odds ratios", ref=REF_ARM)
            + HOLM_NOTE.format(scope=" in model (1); model (2) is a single test")
            + r" Logistic regression, one observation per group. Outcome: the "
            r"group's formal vote was unanimous for the best candidate. "
            r"Model (2) pools both LLM arms.")
    tex = build_table(
        "Logistic regression of group success on facilitation condition",
        "tab:app_accuracy_logit", ["(1) Condition", "(2) Any LLM"],
        rows, fit_stats([mc, ma]), note)
    write("appendix_accuracy_logit.tex", tex)


# ------------------------------------------------------------------ Model 2
def repetition():
    d = m2.load()
    m = m2.fit(d)
    h = holm([m.pvalues[IND], m.pvalues[GRP]])
    ind, grp = arm_cells(m, [[("Holm", h[0])], [("Holm", h[1])]])
    rows = [
        (IND_ARM, [ind]),
        (GRP_ARM, [grp]),
        (f"{GRP_ARM} vs {IND_ARM}", [contrast_cells(m)]),
        ("Distinct attributes surfaced", [term_cells(m, "distinct_facts")]),
        ("Human messages", [term_cells(m, "human_messages")]),
        ("Constant (baseline rate)", [term_cells(m, "Intercept")]),
    ]
    stats = fit_stats([m]) + [alpha_row([(m, "NB2")])]
    note = (COMMON.format(est="incidence rate ratios", ref=REF_ARM)
            + HOLM_NOTE.format(scope="")
            + r" Outcome: mentions of public attributes beyond the first mention of "
            r"each attribute (human messages only).")
    tex = build_table(
        "Negative binomial regression of public-attribute repetition",
        "tab:app_repetition_nb", ["Public-attribute repeats"], rows, stats, note)
    write("appendix_repetition_nb.tex", tex)


# ------------------------------------------------------------------ Model 3
def speech_acts():
    d = m3.load()
    fits = [m3.fit(d, act) for act in m3.ACTS]
    models = [m for m, _ in fits]
    # Holm within each act (2 contrasts vs No Facilitation). BH across all 15
    # condition contrasts of the battery: the 10 shown plus the 5 Group-vs-Individual
    # Wald contrasts, which enter the adjustment but are not shown as rows.
    raw = [(m.pvalues[IND], m.pvalues[GRP]) for m in models]
    h = [holm(list(r)) for r in raw]
    g_vs_i = [m.t_test(f"{GRP} - {IND} = 0").pvalue.item() for m in models]
    b_all = bh([p for r in raw for p in r] + g_vs_i)
    b = [(b_all[2 * i], b_all[2 * i + 1]) for i in range(len(models))]
    b_gi = b_all[2 * len(models):]
    cells = [arm_cells(m, [[("Holm", h[i][0]), ("BH", b[i][0])],
                           [("Holm", h[i][1]), ("BH", b[i][1])]])
             for i, m in enumerate(models)]
    rows = [
        (IND_ARM, [c[0] for c in cells]),
        (GRP_ARM, [c[1] for c in cells]),
        (f"{GRP_ARM} vs {IND_ARM}",
         [contrast_cells(m, [("BH", q)]) for m, q in zip(models, b_gi)]),
        ("Human Messages", [term_cells(m, "log_msgs") for m in models]),
        ("Constant", [term_cells(m, "Intercept") for m in models]),
    ]
    stats = fit_stats(models)
    heads = [r"\shortstack{" + lab.replace(" ", r"\\", 1) + "}"
             for lab in MANUSCRIPT_ACT_LABELS]
    note = (COMMON.format(est="incidence rate ratios", ref=REF_ARM)
            + HOLM_NOTE.format(scope=" within each outcome")
            + r" \textit{p}$_{\mathrm{BH}}$: Benjamini--Hochberg false discovery rate "
            r"adjustment across all 15 condition contrasts of the five communicative "
            r"functions."
            + r" Negative binomial regressions, one observation per group; each "
            r"outcome is the number of human messages with the given communicative "
            r"function.")
    tex = build_table(
        "Negative binomial regressions of communicative function message counts on condition",
        "tab:app_speech_acts_nb", heads, rows, stats, note, size=r"\footnotesize")
    write("appendix_speech_acts_nb.tex", tex)


# ------------------------------------------------------------------ Model 4
def usability():
    long = m4.load()
    lines = [r"\begin{table}[htbp]", r"\centering", r"\small",
             r"\setlength{\tabcolsep}{4pt}",
             r"\caption{OLS regressions of facilitator-usability ratings on "
             r"condition}", r"\label{tab:app_usability_ols}",
             r"\begin{tabular}{lccccc}", r"\toprule",
             rf"Item & {GRP_ARM} & 95\% CI & \textit{{z}} & \textit{{p}} & "
             r"\textit{p}$_{\mathrm{BH}}$ \\", r"\midrule"]
    nobs, ngroups, fits = set(), set(), []
    for item, label in m4.ITEMS.items():
        sub = long[long.item == item].copy()
        m = smf.ols(m4.FORMULA, data=sub).fit(
            cov_type="cluster", cov_kwds={"groups": sub.group_id})
        fits.append((label, m))
        nobs.add(int(m.nobs))
        ngroups.add(sub.group_id.nunique())
    p_bh = bh([m.pvalues[m4.GRP] for _, m in fits])   # BH across the eight items

    def ptxt(p):
        return "$<$0.001" if p < 0.001 else f"{p:.3f}"

    for (label, m), q in zip(fits, p_bh):
        lo, hi = m.conf_int().loc[m4.GRP]
        lines.append(f"{label} & {num(m.params[m4.GRP])} & {ci(lo, hi)} & "
                     f"{num(m.tvalues[m4.GRP])} & "
                     rf"{ptxt(m.pvalues[m4.GRP])} & {ptxt(q)} \\")
    n_txt = "/".join(str(n) for n in sorted(nobs))
    g_txt = "/".join(str(g) for g in sorted(ngroups))
    note = (rf"Each row is a separate OLS regression of the item rating "
            rf"(1--5 Likert) on condition, one observation per participant "
            rf"($N = {n_txt}$ participants in {g_txt} groups). Entries are the "
            rf"{GRP_ARM} coefficient, i.e.\ the difference in mean rating relative "
            rf"to {IND_ARM} (the reference). Confidence intervals, Wald \textit{{z}} "
            r"statistics and two-sided \textit{p}-values use "
            r"cluster-robust standard errors by group. "
            r"\textit{p}$_{\mathrm{BH}}$: Benjamini--Hochberg false discovery rate "
            r"adjustment across the eight items. Each item has a single contrast, "
            r"so no within-outcome (Holm) adjustment applies.")
    lines += [r"\bottomrule", r"\end{tabular}", "", r"\smallskip",
              r"\begin{minipage}{0.95\linewidth}\footnotesize",
              rf"\textit{{Note.}} {note}", r"\end{minipage}", r"\end{table}", ""]
    write("appendix_usability_ols.tex", "\n".join(lines))


if __name__ == "__main__":
    accuracy()
    repetition()
    speech_acts()
    usability()
