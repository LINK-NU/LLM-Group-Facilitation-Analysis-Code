"""Fig. S4: NASA-TLX workload ratings by condition.

Data: ../group_summary.csv. The fit repeats the model 4
specification (OLS per item, SEs clustered by group) with the No Facilitation arm added.

Run:    python figS4_nasa_tlx.py
"""
import _style as S

if __name__ == "__main__":
    S.survey_figure("nasa_tlx_all_stripplot", "Cognitive Load (NASA-TLX)", wrap=19)
