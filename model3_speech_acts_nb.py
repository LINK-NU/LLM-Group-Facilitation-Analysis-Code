"""Negative binomial regressions of dialogue-act (type of language) counts on
condition, with log(number of human messages) as a covariate.


Outcomes:
  elicit       requests for information         elicit == 1
  nonspecific  non-specific information         contribute == 1
  specific     specific information             contribute == 2
  agreement    consensus messages               agreement == 1
  coordinate   coordination/decision messages   coordinate == 1
Model   : y ~ C(condition) + log_msgs, NB2 , Control = reference.
          log(messages) is a freely estimated covariate, so condition IRRs
          compare arms at fixed message volume. 
"""
import os

import numpy as np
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
FORMULA = "y ~ C(condition) + log_msgs"

ACTS = {
    "elicit": "Elicit information",
    "nonspecific": "Non-specific information",
    "specific": "Specific information",
    "agreement": "Consensus messages",
    "coordinate": "Coordination messages",
}


# ------------------------------------------------------------------ data
def load():
    u = pd.read_csv(INPUT_CSV)
    h = u[(u.source == "human") & u.condition_description.isin(COND_SHORT)].copy()
    h["nonspecific"] = (h.contribute == 1).astype(int)
    h["specific"] = (h.contribute == 2).astype(int)

    d = h.groupby("group_id").agg(
        condition=("condition_description", lambda s: COND_SHORT[s.iloc[0]]),
        msgs=("utterance_id", "size"),
        **{a: (a, "sum") for a in ACTS}).reset_index()
    d = d[d.msgs > 0].copy()
    d["condition"] = pd.Categorical(d.condition, ORDER)
    d["log_msgs"] = np.log(d.msgs)
    return d


def fit(d, act):
    dd = d.rename(columns={act: "y"})
    m = smf.negativebinomial(FORMULA, data=dd).fit(disp=0, maxiter=300, method="bfgs")
    return m, "NB2"
