"""OLS regressions of the LLM-usability survey items on condition, with
cluster-robust standard errors by group.

Outcomes: the 8 LLM-usability items, 1-5 Likert, per PARTICIPANT
          (p1_/p2_/p3_ columns). Control had no facilitator to rate, so only
          the Individual and Group LLM arms are modelled.
Model   : value ~ C(condition), OLS per item, Individual LLM = reference, so
          the slope is the Group - Individual difference in mean rating. SEs
          are cluster-robust by group_id: group is the unit of randomisation
          and the three members of a group are not independent.

Cohen's d (cited in the manuscript): cohens_d(load()).
"""
import os
import pandas as pd
import pingouin as pg


HERE = os.path.dirname(os.path.abspath(__file__))
INPUT_CSV = os.path.join(HERE, "group_summary.csv") 

COND_SHORT = {"Individual-level LLM": "Individual", "Group-level LLM": "Group"}
ORDER = ["Individual", "Group"]
GRP = "C(condition)[T.Group]"
FORMULA = "value ~ C(condition)"

ITEMS = {
    "llm_summary": "Summaries",
    "llm_encouragement": "Encouraged sharing",
    "llm_alternatives": "Raised alternatives",
    "llm_collaboration": "Felt collaborative",
    "llm_satisfaction": "Satisfaction",
    "llm_quality": "Quality",
    "llm_recommendation": "Would recommend",
    "llm_future_use": "Use again",
}
# Items whose Cohen's d the manuscript reports (Results, LLM usability).
D_ITEMS = ["llm_collaboration", "llm_encouragement", "llm_quality",
           "llm_satisfaction", "llm_alternatives"]


# ------------------------------------------------------------------ data
def load():
    """Long frame: group_id, condition, item, value (one row per rating)."""
    df = pd.read_csv(INPUT_CSV)
    df = df[df.condition_description.isin(COND_SHORT)].copy()
    frames = []
    for i in range(1, 4):
        cols = {f"p{i}_{it}": it for it in ITEMS if f"p{i}_{it}" in df.columns}
        part = df[["group_id", "condition_description", *cols]].rename(columns=cols)
        part["participant"] = i
        frames.append(part)
    wide = pd.concat(frames, ignore_index=True)
    long = wide.melt(id_vars=["group_id", "condition_description", "participant"],
                     value_vars=list(ITEMS), var_name="item", value_name="value")
    long["value"] = pd.to_numeric(long.value, errors="coerce")
    long = long.dropna(subset=["value"])
    long["condition"] = pd.Categorical(long.condition_description.map(COND_SHORT), ORDER)
    long["group_id"] = long.group_id.astype(str)
    return long


def cohens_d(long):
    """Cohen's d, Group vs Individual (pingouin, pooled SD), for D_ITEMS.

    Participant-level ratings; ignores the clustering by group.
    """
    return {item: pg.compute_effsize(
                long.loc[(long.item == item) & (long.condition == "Group"), "value"],
                long.loc[(long.item == item) & (long.condition == "Individual"), "value"],
                eftype="cohen")
            for item in D_ITEMS}
