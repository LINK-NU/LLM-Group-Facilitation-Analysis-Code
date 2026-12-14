"""Negative binomial regression of public-fact repetition on condition,
controlling for discussion breadth AND message volume.


Group-level values (human utterances only; LLM messages never enter):
  public_repeats  public-fact mentions beyond the first of each fact (outcome)
                  -- a fact is a (candidate, attribute) pair, public attributes
                  P, CI, E, CON, over all three candidates
  distinct_facts  distinct facts surfaced, public + private (breadth)
  human_messages  number of human messages (volume)

Model   : public_repeats ~ C(condition) + distinct_facts + human_messages, NB2
         Control = reference. Both covariates enter raw, so their IRRs
          are per additional distinct fact / per additional message. Group vs
          Individual is a Wald contrast on the same fit.
"""
import os
from collections import Counter

import pandas as pd
import statsmodels.formula.api as smf


HERE = os.path.dirname(os.path.abspath(__file__))
INPUT_CSV = os.path.join(HERE, "group_utterances.csv")  

COND_SHORT = {
    "Control (No LLM involved)": "Control",
    "Individual-level LLM": "Individual",
    "Group-level LLM": "Group",
}
ORDER = ["Control", "Individual", "Group"]
IND, GRP = "C(condition)[T.Individual]", "C(condition)[T.Group]"
FORMULA = "public_repeats ~ C(condition) + distinct_facts + human_messages"

ATTR_COLS = ["candidate_a_attributes", "candidate_b_attributes",
             "candidate_c_attributes"]
PUBLIC = {"P", "CI", "E", "CON"}
PRIVATE = {"F", "I", "COL", "R", "M", "T"}


# ------------------------------------------------------------------ data
def codes_in_cell(v):
    return [] if pd.isna(v) else str(v).split(",")


def load():
    u = pd.read_csv(INPUT_CSV)
    rows = []
    for gid, g in u.groupby("group_id"):
        cond = g.condition_description.iloc[0]
        if cond not in COND_SHORT:
            continue
        hum = g[g.source == "human"]
        mentions = Counter()
        for _, r in hum.iterrows():
            for col in ATTR_COLS:
                cand = col.split("_")[1]
                for c in codes_in_cell(r[col]):
                    mentions[(cand, c)] += 1
        pub = {k: v for k, v in mentions.items() if k[1] in PUBLIC}
        pri = {k: v for k, v in mentions.items() if k[1] in PRIVATE}
        rows.append({"group_id": gid,
                     "condition": COND_SHORT[cond],
                     "public_repeats": sum(pub.values()) - len(pub),
                     "distinct_facts": float(len(pub) + len(pri)),
                     "human_messages": float(len(hum))})
    d = pd.DataFrame(rows)
    d["condition"] = pd.Categorical(d.condition, ORDER)
    return d


def fit(d):
    m = smf.negativebinomial(FORMULA, data=d).fit(disp=0, maxiter=300, method="bfgs")
    if not m.mle_retvals["converged"]:
        raise RuntimeError(f"NB fit did not converge: {FORMULA}")
    return m
