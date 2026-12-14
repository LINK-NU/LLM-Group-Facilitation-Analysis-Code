"""Fig. 2B: private attributes about the correct candidate, per group, by condition.

Values: load_group_totals() from ttest_private_disclosure_welch.py. Dots are groups;
means have 95% t CIs. Brackets mark pairs significant in a one-tailed Mann-Whitney U
(earlier arm < later arm), as in the original figure.

Output: outputs/poster_candidate_a_private_facts_by_condition.{pdf,png}
Run:    python fig2b_private_attributes.py
"""
import _style as S
import ttest_private_disclosure_welch as W


def main():
    grp = W.load_group_totals(W.PRIVATE_ATTRIBUTES)
    grp["cond"] = grp.condition.map(S.FROM_DESCRIPTION)
    values = {c: grp.loc[grp.cond == c, "value"].to_numpy(float) for c in S.CONDS}
    S.count_figure("poster_candidate_a_private_facts_by_condition", values,
                   "Private attributes\nabout correct candidate", "B",
                   S.one_tailed_mwu_pairs(values))


if __name__ == "__main__":
    main()
