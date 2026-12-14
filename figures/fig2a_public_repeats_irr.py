"""Fig. 2A: adjusted IRRs for repetition of public attributes.

Values: model2_repetition_nb.fit() (NB2, BFGS, on condition, distinct attributes and
human messages). Each row is a Wald test on that fit (statsmodels t_test); Group vs
Individual is a contrast on the same fit.

Output: outputs/fig_public_repeats_irr_two_covariates.{pdf,png}
Run:    python fig2a_public_repeats_irr.py
"""
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
from matplotlib.ticker import NullLocator

import _style as S
import model2_repetition_nb as M

# top to bottom; colour and marker follow the first arm, except the LLM-vs-LLM row,
# which is plain black
ROWS = [("Individual LLM\nvs No Facilitation", f"{M.IND} = 0", "Individual"),
        ("Group LLM\nvs No Facilitation", f"{M.GRP} = 0", "Group"),
        ("Group LLM vs\nIndividual LLM", f"{M.GRP} - {M.IND} = 0", None)]


def main():
    S.apply()
    d = M.load()
    m = M.fit(d)

    fig, ax = plt.subplots(figsize=(S.TEXTWIDTH_IN * 0.49, 5.4))
    transY = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
    for y, (label, restriction, cond) in zip((2, 1, 0), ROWS):
        tt = m.t_test(restriction)
        p = tt.pvalue.item()
        v, (lo, hi) = np.exp(tt.effect.item()), np.exp(tt.conf_int()[0])
        print(f"{label!r}: IRR={v:.2f} [{lo:.2f}, {hi:.2f}] p={p:.4f}")
        S.point_ci(ax, v, y, lo, hi, cond, horizontal=True)
        text = f"{v:.2f} [{lo:.2f}, {hi:.2f}], p = {p:.3f}"
        ax.text(0.02, y + 0.2, text + (f" {S.star(p)}" if S.star(p) else ""),
                transform=transY, fontsize=15, va="bottom", zorder=5,
                bbox=dict(fc="white", ec="none", pad=1.5))
    ax.axvline(1.0, ls=(0, (4, 3)), color=S.MUTED, lw=1.2, zorder=1)
    ax.set_yticks((2, 1, 0), [r[0] for r in ROWS])
    ax.tick_params(axis="y", labelsize=19)
    ax.set_xscale("log")
    ax.set_xlim(0.2, 2.8)
    ax.set_xticks([0.25, 0.5, 1, 2], ["0.25", "0.5", "1", "2"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(-0.5, 2.75)
    ax.set_xlabel("Adjusted IRR (log scale)")
    fig.tight_layout(rect=(0, 0, 1, 1))
    S.panel_letter(fig, "A")
    S.save(fig, "fig_public_repeats_irr_two_covariates")


if __name__ == "__main__":
    main()
