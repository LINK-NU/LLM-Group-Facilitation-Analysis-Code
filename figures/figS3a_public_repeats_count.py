"""Fig. S3A: raw count of public attribute repetitions per group.

Values: public_repeats from model2_repetition_nb.py, the outcome of
the Fig. 2A model. No pair differs in a two-sided Mann-Whitney U, so no bracket is drawn.

Run:    python figS3a_public_repeats_count.py
"""
from scipy.stats import mannwhitneyu

import _style as S
import model2_repetition_nb as M


def main():
    d = M.load()
    values = {c: d.loc[d.condition == c, "public_repeats"].to_numpy(float) for c in S.CONDS}
    tests = [(a, b, mannwhitneyu(values[a], values[b]).pvalue)
             for a, b in (("Control", "Individual"), ("Control", "Group"), ("Individual", "Group"))]
    for a, b, p in tests:
        print(f"{a} vs {b}: p={p:.4f}")
    S.count_figure("poster_public_repeats_count_by_condition", values,
                   "Repetitions of\npublic attributes", "A",
                   [t for t in tests if t[2] < .05])


if __name__ == "__main__":
    main()
