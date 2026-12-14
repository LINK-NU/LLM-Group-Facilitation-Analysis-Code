# Analysis Code for the paper Experimental Evidence of Successful LLM Facilitation in Group Decision-Making
Groups often fail to pool the information distributed among their members. Can large language models (LLMs) help? In an online experiment, 138 three-person groups completed a hidden-profile hiring task that requires pooling distributed information. We tested three conditions: no facilitation, an individual-level LLM that messaged each member privately, and a group-level LLM that messaged the whole group. The LLM lacked the information needed to decide, but could adaptively summarize the discussion, nudge quiet members, or play devil's advocate. LLM facilitation raised the rate of unanimous correct decisions from 32.6\% to 56.5\%, and facilitated groups exchanged more messages signaling consensus. Group-level facilitation led participants to disclose more information about the correct candidate, while individual-level facilitation reduced repetition of public information. Group-level facilitation also received more favorable usability ratings. These results suggest that LLMs can deliver adaptive, theory-informed interventions that improve group decisions, and how they are designed shapes how people respond.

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
