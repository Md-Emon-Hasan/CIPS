# Model evaluation - CIPS win probability

_Generated 2026-12-28 01:10:45 - split: **random**, test size 20%, seed 42._

## Dataset

- Rows (ball-by-ball, 2nd innings): **100,508**
- Matches: **426**
- Train / test rows: **80,406** / **20,102**
- Train / test matches: **426** / **426**
- Chasing team won: **53.5%** of rows

## Leaderboard

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Log loss |
|---|---|---|---|---|---|---|
| Baseline - majority class | 0.5345 | 0.5345 | 1.0000 | 0.6967 | 0.5000 | 0.6908 |
| Baseline - run-rate rule | 0.6011 | 0.6022 | 0.7478 | 0.6671 | - | - |
| Logistic Regression | 0.8202 | 0.8206 | 0.8492 | 0.8347 | 0.9012 | 0.3958 |
| Decision Tree | 0.8497 | 0.8522 | 0.8697 | 0.8609 | 0.9209 | 0.3507 |
| Random Forest | 0.9911 | 0.9868 | 0.9966 | 0.9917 | 0.9997 | 0.0788 |
| Gradient Boosting | 0.9742 | 0.9681 | 0.9843 | 0.9761 | 0.9975 | 0.1233 |
| XGBoost | 0.9970 | 0.9959 | 0.9984 | 0.9972 | 1.0000 | 0.0443 |

Lower is better for log loss; higher is better for the other five.

## Best model by stage of the chase

Model: **XGBoost**

| Phase | Rows | Accuracy | Log loss |
|---|---|---|---|
| 16-20 overs left | 5,159 | 0.9932 | 0.0609 |
| 11-15 overs left | 5,270 | 0.9975 | 0.0495 |
| 6-10 overs left | 5,228 | 0.9987 | 0.0352 |
| 1-5 overs left | 4,427 | 0.9986 | 0.0294 |

## Serving cost (best model)

Single-row `predict_proba`, as the API calls it, over 200 runs.

| Metric | Value |
|---|---|
| Latency p50 | 17.57 ms |
| Latency p95 | 21.42 ms |
| Model size (pickled) | 827 KB |
