# Model card — ETA regression

## Intended use
Order-time delivery-duration estimate for operational planning and customer-facing ETA assistance in this synthetic exercise. It is not a guarantee and must be refreshed as dispatch conditions change.

## Training data and method
Synthetic Part A training split (9,568 rows); test split (2,392 rows). The saved pipeline begins with the shared `build_features` function, then training-fitted preprocessing and Lasso regression. Post-outcome fields are excluded.

## Overall performance
- Test RMSE: 4.908 minutes; test baseline RMSE: 14.750 minutes; relative RMSE reduction: 66.7%.
- The model is evaluated on a random stratified split, not a forward-in-time or geographic external test.

## Performance by city
| City | N | ETA RMSE (min) | Cancel PR-AUC | Precision | Recall |
| --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 4.673 | 0.221 | 0.205 | 0.545 |
| Delhi | 450 | 4.671 | 0.467 | 0.212 | 0.560 |
| Hyderabad | 426 | 4.914 | 0.332 | 0.236 | 0.586 |
| Mumbai | 525 | 4.809 | 0.343 | 0.216 | 0.655 |
| Pune | 473 | 5.452 | 0.422 | 0.311 | 0.561 |

## Limitations and ethical considerations
Synthetic data cannot establish real-world Zomato performance. Weather and preparation-time inputs can be missing or stale; prediction errors may differ by city, restaurant or peak period. Avoid presenting point predictions as certainty, monitor residuals by segment, and keep human dispatch override available.
