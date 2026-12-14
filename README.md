# Analysis Code for the paper Experimental Evidence of Successful LLM Facilitation in Group Decision-Making
Many of the most consequential decisions are made by groups. Emergency medical teams, juries, hiring committees, and scientific collaborations all rest on the premise that a group of people will reach a better judgment than any one of them could alone \cite{Woolley2010-pk_evidence,Surowiecki2005-cw}. In principle, groups can outperform individuals by pooling diverse perspectives and knowledge \cite{Page2007-ci}. Yet, collective decision-making often falls short of this ideal, as a range of factors undermine group performance. Groups often struggle to integrate information, let a few voices dominate deliberation, suffer from information overload, or settle into premature consensus \cite{Kameda2022_information_ci, Kerr2004-gw,Centola2022_CI,Lu2011_hidden_survey,Brodbeck2007_distr_knowledge}. The costs of these failures can be catastrophic. For example, the 9/11 Commission found that different agencies each held clues to the plot, but a culture that restricted information sharing prevented any agency from assembling the full picture. As the Commission concluded, ``The biggest impediment to all-source analysis—to a greater likelihood of connecting the dots—is the human or systemic resistance to sharing information'' \cite{Kean2004_911report}. It is thus imperative to study how groups can be supported in reaching better collective judgments. 


This repository reproduces the statistics, tables and figures in the manuscript.

## Requirements

Python 3 with `pandas`, `numpy`, `scipy`, `statsmodels`, `pingouin` and `matplotlib`.

## Data

- `group_utterances.csv`: coded messages, one row per message.
- `group_summary.csv`: survey ratings, one row per group.


## Run

From this folder:

```bash
python appendix_tables.py                 # all regression tables -> outputs/appendix/
python ttest_private_disclosure_welch.py  # Welch t-tests on private-attribute disclosure
```

Each `model*.py` script can also be run on its own:

| Script | Analysis |
|---|---|
| `model1_accuracy_logistic.py` | Accuracy: logistic regression |
| `model2_repetition_nb.py` | Public-attribute repetition: negative binomial regression |
| `model3_speech_acts_nb.py` | Communicative functions: negative binomial regressions |
| `model4_usability_ols.py` | Usability ratings: OLS, SEs clustered by group |

Figures: run any script in `figures/` (e.g. `python figures/fig2a_public_repeats_irr.py`). Output goes to `figures/outputs/`. Script names give the manuscript figure number (`fig2a`, `figS3b`, ...).
