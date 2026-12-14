# Model card — cancellation risk

## Intended use
Prioritise low-cost proactive order confirmation and human support review. It must not automatically cancel an order, penalise a customer, or restrict service.

## Training data and method
Synthetic Part A training split (9,568 rows; cancellation prevalence 6.54%). Saved XGBoost pipeline uses the shared `build_features` transformer and training-fitted preprocessing. The operating threshold 0.59 was selected from training out-of-fold probabilities using the stated false-negative/false-positive cost ratio; it was not tuned on the test set.

## Overall performance
- Test PR-AUC: 0.3408; test positive rate: 0.0656.
- At threshold 0.59: precision 0.2345; recall 0.5796.

## Performance by city
| City | N | ETA RMSE (min) | Cancel PR-AUC | Precision | Recall |
| --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 4.673 | 0.221 | 0.205 | 0.545 |
| Delhi | 450 | 4.671 | 0.467 | 0.212 | 0.560 |
| Hyderabad | 426 | 4.914 | 0.332 | 0.236 | 0.586 |
| Mumbai | 525 | 4.809 | 0.343 | 0.216 | 0.655 |
| Pune | 473 | 5.452 | 0.422 | 0.311 | 0.561 |

## Limitations and ethical considerations
The target and costs are synthetic assumptions. Low prevalence means precision can remain modest even when recall is useful. City-level positive counts are small, so subgroup metrics are noisy. Use the score only for supportive interventions, never punitive decisions; monitor calibration, drift and subgroup outcomes, and retain human review.
