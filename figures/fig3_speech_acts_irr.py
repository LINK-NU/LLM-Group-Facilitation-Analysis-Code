"""Fig. 3: IRRs for each communicative function, Individual and Group LLM vs No Facilitation.

Values: model3_speech_acts_nb.fit() (count ~ condition + log(human messages), one
NB2 model per function,).
Each point is a Wald test on that fit (statsmodels t_test).

Output: outputs/poster_speech_acts_irr.{pdf,png}
Run:    python fig3_speech_acts_irr.py
"""
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
from matplotlib.offsetbox import AnnotationBbox, TextArea, VPacker
from matplotlib.ticker import NullLocator

import _style as S
import model3_speech_acts_nb as M

EXAMPLES = {
    "elicit": "“Does B have any\nexceptionals?”",
    "nonspecific": "“candidate B has the most\nexceptional qualities”",
    "specific": "“My A has exceptionals for\nteaching, citations…”",
    "agreement": "“Ok, I also agree\nwith A”",
    "coordinate": "“So are we between\nA and C?  Is B out?”",
}
ARMS = (("Individual", M.IND, 0.17), ("Group", M.GRP, -0.17))


def main():
    S.apply()
    d = M.load()
    fig, ax = plt.subplots(figsize=(S.TEXTWIDTH_IN * 0.8, 6.0))
    transY = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
    ys = np.arange(len(M.ACTS))[::-1]
    for y, (act, label) in zip(ys, M.ACTS.items()):
        m, kind = M.fit(d, act)
        for cond, term, off in ARMS:
            tt = m.t_test(f"{term} = 0")
            p = tt.pvalue.item()
            v, (lo, hi) = np.exp(tt.effect.item()), np.exp(tt.conf_int()[0])
            print(f"{act:12s} {kind:7s} {cond:10s} IRR={v:.2f} [{lo:.2f}, {hi:.2f}] p={p:.4f}")
            S.point_ci(ax, v, y + off, lo, hi, cond, horizontal=True)
            if S.star(p):
                # stars sit on the far side of the CI from the reference line
                below = hi < 1
                ax.text(lo / 1.05 if below else hi * 1.05, y + off, S.star(p), fontsize=20,
                        ha="right" if below else "left", va="center_baseline")
        box = VPacker(align="right", pad=0, sep=3, children=[
            TextArea(label, textprops=dict(fontsize=19, color=S.INK)),
            TextArea(EXAMPLES[act], textprops=dict(fontsize=12.5, color=S.MUTED, style="italic",
                                                   multialignment="right"))])
        ax.add_artist(AnnotationBbox(box, (-0.02, y), xycoords=transY, frameon=False,
                                     box_alignment=(1.0, 0.5), annotation_clip=False))
    ax.axvline(1.0, ls=(0, (4, 3)), color=S.MUTED, lw=1.2, zorder=1)
    ax.set_xscale("log")
    ax.set_xlim(0.35, 3.2)
    ax.set_xticks([0.5, 1, 2], ["0.5", "1", "2"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks(ys, [])
    ax.set_ylim(-0.55, len(ys) - 0.45)
    ax.set_xlabel("Adjusted incidence rate ratio (log scale)")
    ax.legend(handles=[S.handle(c) for c, _, _ in ARMS], loc="upper right")
    fig.subplots_adjust(left=0.335, right=0.985, top=0.985, bottom=0.145)
    S.save(fig, "poster_speech_acts_irr")


if __name__ == "__main__":
    main()
