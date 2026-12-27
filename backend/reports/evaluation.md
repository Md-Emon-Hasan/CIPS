# Model evaluation - CIPS win probability

_Generated 2026-12-28 01:07:21 - split: **group**, test size 20%, seed 42._

## Dataset

- Rows (ball-by-ball, 2nd innings): **100,508**
- Matches: **426**
- Train / test rows: **80,418** / **20,090**
- Train / test matches: **340** / **86**
- Chasing team won: **53.5%** of rows

## Leaderboard

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Log loss |
|---|---|---|---|---|---|---|
| Baseline - majority class | 0.5123 | 0.5123 | 1.0000 | 0.6775 | 0.5000 | 0.6928 |
| Baseline - run-rate rule | 0.6129 | 0.5977 | 0.7481 | 0.6645 | - | - |
| Logistic Regression | 0.7924 | 0.8150 | 0.7693 | 0.7915 | 0.8883 | 0.4202 |
| Decision Tree | 0.7771 | 0.7849 | 0.7782 | 0.7815 | 0.8278 | 1.2953 |
| Random Forest | 0.7696 | 0.8220 | 0.7024 | 0.7575 | 0.8641 | 0.5246 |
| Gradient Boosting | 0.7562 | 0.8202 | 0.6714 | 0.7384 | 0.8607 | 0.5313 |
| XGBoost | 0.7497 | 0.8351 | 0.6373 | 0.7229 | 0.8553 | 0.6626 |

Lower is better for log loss; higher is better for the other five.

## Best model by stage of the chase

Model: **Logistic Regression**

| Phase | Rows | Accuracy | Log loss |
|---|---|---|---|
| 16-20 overs left | 5,226 | 0.7599 | 0.4878 |
| 11-15 overs left | 5,314 | 0.7926 | 0.4178 |
| 6-10 overs left | 5,174 | 0.7951 | 0.4058 |
| 1-5 overs left | 4,352 | 0.8279 | 0.3591 |

## Serving cost (best model)

Single-row `predict_proba`, as the API calls it, over 200 runs.

| Metric | Value |
|---|---|
| Latency p50 | 9.35 ms |
| Latency p95 | 13.52 ms |
| Model size (pickled) | 3 KB |

## Charts

![ROC curve](roc_curve.png)

![Calibration](calibration.png)

![Confusion matrix](confusion_matrix.png)
