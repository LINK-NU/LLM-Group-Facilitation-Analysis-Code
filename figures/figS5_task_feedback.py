"""Fig. S5: task-feedback ratings of the group's process by condition.

Data: ../group_summary.csv. The fit repeats the model 4
specification (OLS per item, SEs clustered by group) with the No Facilitation arm added.

Run:    python figS5_task_feedback.py
"""
import _style as S

if __name__ == "__main__":
    S.survey_figure("task_feedback_all_stripplot", "Task Feedback (PostSurveyTask)", wrap=16)
