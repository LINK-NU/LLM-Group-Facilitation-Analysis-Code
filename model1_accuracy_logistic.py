"""Logistic regression of task accuracy on facilitation condition.


Outcome : success = unanimous formal vote for candidate A
          (formal_vote_A_count == 3), one row per group, n = 138.
Models  : (1) success ~ C(condition)      Control = reference (three arms)
          (2) success ~ any_llm           both LLM arms pooled vs Control
          Logit (maximum likelihood, smf.logit). Group vs Individual is a Wald contrast on
          model (1), not a separate fit.

Cohen's h (cited in the manuscript): cohens_h(load()).
"""
import os
import warnings

import pandas as pd
from statsmodels.stats.proportion import proportion_effectsize

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
INPUT_CSV = os.path.join(HERE, "group_utterances.csv") 

COND_SHORT = {
    "Control (No LLM involved)": "Control",
    "Individual-level LLM": "Individual",
    "Group-level LLM": "Group",
}
ORDER = ["Control", "Individual", "Group"]
IND, GRP = "C(condition)[T.Individual]", "C(condition)[T.Group]"


# ------------------------------------------------------------------ data
def load():
    """One row per group: condition and binary success.

    condition and formal_vote_A_count are constant within a group in the
    utterance log.
    """
    u = pd.read_csv(INPUT_CSV)
    g = u.groupby("group_id").agg(
        condition_description=("condition_description", "first"),
        formal_vote_A_count=("formal_vote_A_count", "first")).reset_index()
    g = g[g.condition_description.isin(COND_SHORT)].copy()
    g["formal_vote_A_count"] = pd.to_numeric(g.formal_vote_A_count, errors="coerce")
    g = g.dropna(subset=["formal_vote_A_count"])
    g["condition"] = pd.Categorical(g.condition_description.map(COND_SHORT), ORDER)
    g["success"] = g.formal_vote_A_count.eq(3).astype(int)
    g["any_llm"] = (g.condition != "Control").astype(int)
    return g


def cohens_h(d):
    """Cohen's h, success rate of both LLM arms pooled vs Control (statsmodels)."""
    return proportion_effectsize(d.loc[d.any_llm == 1, "success"].mean(),
                                 d.loc[d.any_llm == 0, "success"].mean())
