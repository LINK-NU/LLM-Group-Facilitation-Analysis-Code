"""Welch t-tests on private-attribute disclosure about the correct candidate (A).

Self-contained: reads group_utterances.csv (this folder).

Outcome : number of distinct PRIVATE attributes about candidate A raised in
          human messages, one value per group (union of the attribute codes in
          candidate_a_attributes across the group's messages); also the TOTAL
          (private + public) attributes about A, reported in the SI.
Tests   : Welch's t (unequal variances), one-tailed in the preregistered
          direction (later arm > earlier arm): Individual > No Facilitation,
          Group > No Facilitation, Group > Individual.
Prints  : t, Welch df, one-tailed p, mean difference with its two-sided 95% CI
          (statsmodels CompareMeans), and Cohen's d (pingouin,
          pooled SD). 

Run:  python ttest_private_disclosure_welch.py
"""
import os

import pandas as pd
import pingouin as pg
from statsmodels.stats.weightstats import CompareMeans, DescrStatsW

HERE = os.path.dirname(os.path.abspath(__file__))
INPUT_CSV = os.path.join(HERE, "group_utterances.csv")  

# Attribute cells are comma lists of canonical codes (cleaned by prepare_utterances.py).
PUBLIC_ATTRIBUTES = {"P", "CI", "E", "CON"}
PRIVATE_ATTRIBUTES = {"F", "I", "COL", "R", "M", "T"}

ARMS = {"Control (No LLM involved)": "No Facilitation",
        "Individual-level LLM": "Individual LLM",
        "Group-level LLM": "Group LLM"}
# (higher arm, lower arm): H1 is mean(higher) > mean(lower)
PAIRS = [("Individual-level LLM", "Control (No LLM involved)"),
         ("Group-level LLM", "Control (No LLM involved)"),
         ("Group-level LLM", "Individual-level LLM")]


def parse_codes(cell, restrict=None):
    """Distinct attribute codes in one candidate_a_attributes cell."""
    if pd.isna(cell):
        return set()
    codes = set(str(cell).split(","))
    return codes if restrict is None else codes & restrict


def load_group_totals(restrict=None):
    """One row per group: condition and number of distinct attributes about A."""
    u = pd.read_csv(INPUT_CSV)
    h = u[(u.source == "human") & u.condition_description.isin(ARMS)].copy()
    h["codes"] = h.candidate_a_attributes.apply(lambda c: parse_codes(c, restrict))
    return (h.groupby(["group_id", "condition_description"])["codes"]
            .agg(lambda sets: len(set().union(*sets)))
            .reset_index()
            .rename(columns={"condition_description": "condition", "codes": "value"}))


def main():
    for label, restrict in (("Private attributes about A", PRIVATE_ATTRIBUTES),
                            ("Total attributes about A", None)):
        g = load_group_totals(restrict)
        v = {c: g.loc[g.condition == c, "value"].to_numpy(float) for c in ARMS}
        print(f"\n=== {label} ===")
        for c, short in ARMS.items():
            print(f"  {short:16s} n = {len(v[c])}  M = {v[c].mean():.2f}  "
                  f"SD = {v[c].std(ddof=1):.2f}")
        for hi_arm, lo_arm in PAIRS:
            a, b = v[hi_arm], v[lo_arm]
            cm = CompareMeans(DescrStatsW(a), DescrStatsW(b))
            t, p, df = cm.ttest_ind(alternative="larger", usevar="unequal")
            lo, hi = cm.tconfint_diff(alpha=0.05, usevar="unequal")  # two-sided 95% CI
            d = pg.compute_effsize(a, b, eftype="cohen")
            print(f"  {ARMS[hi_arm]} vs {ARMS[lo_arm]}: "
                  f"t({df:.1f}) = {t:.2f}, p = {p:.4f} (one-tailed); "
                  f"diff = {a.mean() - b.mean():.2f}, 95% CI [{lo:.2f}, {hi:.2f}]; "
                  f"d = {d:.2f}")


if __name__ == "__main__":
    main()
