"""Fig. 4: ratings on the eight LLM usability items, Individual vs Group LLM.

Values: model4_usability_ols.py (OLS per item, SEs clustered by
group). Means, CIs and stars all come from that fit, so the CIs and p-values use the
same standard errors. Stars are uncorrected across the eight items. Faded dots are
participant ratings.

Run:    python fig4_llm_usability.py
"""
import matplotlib.pyplot as plt
import numpy as np
import statsmodels.formula.api as smf

import _style as S
import model4_usability_ols as M

WRAPPED = {"Encouraged sharing": "Encouraged\nsharing", "Raised alternatives": "Raised\nalternatives",
           "Felt collaborative": "Felt\ncollaborative", "Would recommend": "Would\nrecommend",
           "Use again": "Use\nagain"}
OFF = 0.17


def main():
    S.apply()
    long = M.load()
    fig, ax = plt.subplots(figsize=(S.TEXTWIDTH_IN, 5.4))
    for x, (item, label) in enumerate(M.ITEMS.items()):
        sub = long[long["item"] == item]
        m = smf.ols(M.FORMULA, data=sub).fit(cov_type="cluster",
                                            cov_kwds={"groups": sub.group_id})
        ind, grp = m.t_test("Intercept = 0"), m.t_test(f"Intercept + {M.GRP} = 0")
        for k, (cond, tt, sign) in enumerate((("Individual", ind, -1), ("Group", grp, 1))):
            lo, hi = np.ravel(tt.conf_int())
            S.strip_likert(ax, x + sign * OFF, sub.loc[sub.condition == cond, "value"].to_numpy(float),
                           cond, seed=20260423 + 10 * x + k)
            S.point_ci(ax, x + sign * OFF, float(np.ravel(tt.effect)[0]), lo, hi, cond, ms=9)
        p = m.pvalues[M.GRP]
        print(f"{item:20s} Ind {np.ravel(ind.effect)[0]:.2f}  Grp {np.ravel(grp.effect)[0]:.2f}  p={p:.4f}")
        if S.star(p):
            S.bracket(ax, x - OFF, x + OFF, 5.4, 0.07, S.star(p))
    ax.set_xticks(range(len(M.ITEMS)), [WRAPPED.get(v, v) for v in M.ITEMS.values()])
    ax.set_xlim(-0.55, len(M.ITEMS) - 0.45)
    ax.set_yticks(range(1, 6))
    ax.set_ylim(0.75, 5.85)
    ax.set_ylabel("Rating (1–5)")
    ax.legend(handles=[S.handle("Individual"), S.handle("Group")], loc="lower center", ncol=2,
              bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    S.save(fig, "poster_llm_usability_stripplot")


if __name__ == "__main__":
    main()
