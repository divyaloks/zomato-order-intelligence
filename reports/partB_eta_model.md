# Part B Stage 1 — ETA regression

## Framing
Target: `delivery_time_min`; regression; primary metric RMSE in minutes. Baseline predicts training mean **53.917** for every order. Test baseline RMSE **14.750**. Required 30% reduction target: **10.325**. Chosen Lasso test RMSE **4.908** (reduction 66.7%; criterion met). Test was used only for final reporting.

## Feature engineering and leakage
`build_features` is the first saved pipeline step and stores training-only restaurant frequency counts. Restaurant attributes are left-joined; hour, peak, cyclic hour, rain interaction and distance band are engineered. Numeric imputation/scaling and categorical imputation/one-hot fitting occur inside the pipeline; linear-family encoders use `drop="first"` to avoid the dummy-variable rank deficiency. `prep_time_min` and `rider_load` are retained as operationally available at order acceptance; if actual production availability differs, remove and retrain.

| Column | Decision / reason |
|---|---|
| order_id | Direct identifier |
| customer_id | Customer key; no profile join in order-time model |
| restaurant_id | Raw ID replaced with training frequency |
| order_ts | Raw timestamp transformed to hour features |
| delivery_time_min | Target |
| cancelled | Outcome label |
| refund_issued | Post-outcome leakage |
| prep_time_min | Kept: assume the field is a restaurant-provided preparation-time estimate available when ETA is displayed; if it is actual elapsed preparation time, remove it and retrain. |
| rider_load | Kept: current assigned rider workload is assumed available to dispatch at prediction time. |

## Candidate validation

The ExtraTrees randomized search evaluated 20 sampled hyperparameter configurations. Ridge, Lasso and ElasticNet used exhaustive three-fold grid search over eight logarithmically spaced alpha values (ElasticNet also varied three `l1_ratio` values).

ETA validation split is 80/20 of training data with seed 42. CV KNN RMSE (five-fold CV on a deterministic 3,000-row training-only sample to bound compute; no test rows):

| k | mean RMSE | SD |
|---:|---:|---:|
| 3 | 8.096 | 0.185 |
| 5 | 7.695 | 0.170 |
| 7 | 7.494 | 0.138 |
| 9 | 7.447 | 0.136 |
| 11 | 7.461 | 0.177 |
| 13 | 7.499 | 0.170 |
| 15 | 7.527 | 0.137 |
| 17 | 7.535 | 0.151 |
| 19 | 7.553 | 0.165 |
| 21 | 7.592 | 0.164 |
| 23 | 7.638 | 0.167 |
| 25 | 7.663 | 0.182 |
| 27 | 7.700 | 0.187 |
| 29 | 7.729 | 0.194 |
| 31 | 7.761 | 0.196 |

Validation model comparison:

| Model | CV RMSE | CV SD | Validation RMSE | Parameters |
|---|---:|---:|---:|---|
| Ridge | 4.734 | 0.168 | 4.776 | `{'model__alpha': np.float64(0.7196856730011522)}` |
| Lasso | 4.722 | 0.165 | 4.766 | `{'model__alpha': np.float64(0.02682695795279726)}` |
| ElasticNet | 4.731 | 0.167 | 4.772 | `{'model__alpha': np.float64(0.005179474679231213), 'model__l1_ratio': 0.8}` |
| ExtraTrees | 5.502 | 0.232 | 5.254 | `{'model__n_estimators': 80, 'model__min_samples_leaf': 2, 'model__max_depth': None}` |

Regularisation grid (three-fold CV on the training-only sample):

| Family | Parameters | Mean CV RMSE | CV SD |
|---|---|---:|---:|
| Ridge | `{'model__alpha': np.float64(0.001)}` | 4.734 | 0.168 |
| Ridge | `{'model__alpha': np.float64(0.005179474679231213)}` | 4.734 | 0.168 |
| Ridge | `{'model__alpha': np.float64(0.02682695795279726)}` | 4.734 | 0.168 |
| Ridge | `{'model__alpha': np.float64(0.13894954943731375)}` | 4.734 | 0.168 |
| Ridge | `{'model__alpha': np.float64(0.7196856730011522)}` | 4.734 | 0.168 |
| Ridge | `{'model__alpha': np.float64(3.7275937203149416)}` | 4.736 | 0.168 |
| Ridge | `{'model__alpha': np.float64(19.306977288832496)}` | 4.779 | 0.172 |
| Ridge | `{'model__alpha': np.float64(100.0)}` | 5.060 | 0.185 |
| Lasso | `{'model__alpha': np.float64(0.001)}` | 4.733 | 0.167 |
| Lasso | `{'model__alpha': np.float64(0.005179474679231213)}` | 4.729 | 0.166 |
| Lasso | `{'model__alpha': np.float64(0.02682695795279726)}` | 4.722 | 0.165 |
| Lasso | `{'model__alpha': np.float64(0.13894954943731375)}` | 4.820 | 0.179 |
| Lasso | `{'model__alpha': np.float64(0.7196856730011522)}` | 5.751 | 0.263 |
| Lasso | `{'model__alpha': np.float64(3.7275937203149416)}` | 8.751 | 0.461 |
| Lasso | `{'model__alpha': np.float64(19.306977288832496)}` | 14.397 | 0.518 |
| Lasso | `{'model__alpha': np.float64(100.0)}` | 14.397 | 0.518 |
| ElasticNet | `{'model__alpha': np.float64(0.001), 'model__l1_ratio': 0.2}` | 4.734 | 0.168 |
| ElasticNet | `{'model__alpha': np.float64(0.001), 'model__l1_ratio': 0.5}` | 4.734 | 0.167 |
| ElasticNet | `{'model__alpha': np.float64(0.001), 'model__l1_ratio': 0.8}` | 4.733 | 0.167 |
| ElasticNet | `{'model__alpha': np.float64(0.005179474679231213), 'model__l1_ratio': 0.2}` | 4.744 | 0.169 |
| ElasticNet | `{'model__alpha': np.float64(0.005179474679231213), 'model__l1_ratio': 0.5}` | 4.737 | 0.168 |
| ElasticNet | `{'model__alpha': np.float64(0.005179474679231213), 'model__l1_ratio': 0.8}` | 4.731 | 0.167 |
| ElasticNet | `{'model__alpha': np.float64(0.02682695795279726), 'model__l1_ratio': 0.2}` | 4.875 | 0.178 |
| ElasticNet | `{'model__alpha': np.float64(0.02682695795279726), 'model__l1_ratio': 0.5}` | 4.814 | 0.174 |
| ElasticNet | `{'model__alpha': np.float64(0.02682695795279726), 'model__l1_ratio': 0.8}` | 4.753 | 0.169 |
| ElasticNet | `{'model__alpha': np.float64(0.13894954943731375), 'model__l1_ratio': 0.2}` | 5.355 | 0.198 |
| ElasticNet | `{'model__alpha': np.float64(0.13894954943731375), 'model__l1_ratio': 0.5}` | 5.224 | 0.193 |
| ElasticNet | `{'model__alpha': np.float64(0.13894954943731375), 'model__l1_ratio': 0.8}` | 5.041 | 0.188 |
| ElasticNet | `{'model__alpha': np.float64(0.7196856730011522), 'model__l1_ratio': 0.2}` | 6.915 | 0.294 |
| ElasticNet | `{'model__alpha': np.float64(0.7196856730011522), 'model__l1_ratio': 0.5}` | 6.462 | 0.289 |
| ElasticNet | `{'model__alpha': np.float64(0.7196856730011522), 'model__l1_ratio': 0.8}` | 5.994 | 0.285 |
| ElasticNet | `{'model__alpha': np.float64(3.7275937203149416), 'model__l1_ratio': 0.2}` | 11.004 | 0.447 |
| ElasticNet | `{'model__alpha': np.float64(3.7275937203149416), 'model__l1_ratio': 0.5}` | 10.735 | 0.458 |
| ElasticNet | `{'model__alpha': np.float64(3.7275937203149416), 'model__l1_ratio': 0.8}` | 9.995 | 0.457 |
| ElasticNet | `{'model__alpha': np.float64(19.306977288832496), 'model__l1_ratio': 0.2}` | 13.918 | 0.519 |
| ElasticNet | `{'model__alpha': np.float64(19.306977288832496), 'model__l1_ratio': 0.5}` | 14.281 | 0.529 |
| ElasticNet | `{'model__alpha': np.float64(19.306977288832496), 'model__l1_ratio': 0.8}` | 14.397 | 0.518 |
| ElasticNet | `{'model__alpha': np.float64(100.0), 'model__l1_ratio': 0.2}` | 14.397 | 0.518 |
| ElasticNet | `{'model__alpha': np.float64(100.0), 'model__l1_ratio': 0.5}` | 14.397 | 0.518 |
| ElasticNet | `{'model__alpha': np.float64(100.0), 'model__l1_ratio': 0.8}` | 14.397 | 0.518 |

Linear design rank = **33** for 33 columns including intercept. Experiment log contains 20 rows and SHA-256 00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d; only FINAL contains test metrics.

## Final test and residual analysis

RMSE **4.908 min**, MAE **3.532 min**, R² **0.8893**. Residual mean -0.047, SD 4.909. Typical absolute error is represented by MAE, not a guarantee for each order. The distance-band RMSE pattern is short=3.60, medium=4.19, long=5.58; the model's error widens with distance in this run. The `distance missing` segment is least reliable (RMSE 13.73 minutes); missing-distance inputs should trigger a wider ETA range or an operational fallback.

| Segment | RMSE | Residual SD |
|---|---:|---:|
| Bengaluru | 4.673 | 4.677 |
| Delhi | 4.671 | 4.676 |
| Hyderabad | 4.914 | 4.920 |
| Mumbai | 4.809 | 4.813 |
| Pune | 5.452 | 5.443 |
| short | 3.601 | 3.602 |
| medium | 4.185 | 4.185 |
| long | 5.578 | 5.578 |
| distance missing | 13.727 | 13.802 |

The model's saved size is 3.32 KB; SHA-256 `7f1e4ab6251e8ad535de76056ad581f2bceb59d3d0b224d9454e136a9e833ab9`. Never load a model artifact from an untrusted source. Limitations: synthetic data cannot represent real traffic or restaurant operations; errors may vary across city and distance segments, so ETA should be shown as an estimate/range rather than a promise.


## Additional Stage 1 diagnostics

### Linear coefficients and Lasso sparsity

Top linear regression coefficients by absolute value (one-hot effects are differences from the dropped baseline category):

| Feature | Coefficient (minutes) | Interpretation |
|---|---:|---|
| cat__weather_heavy_rain | 13.9293 | About 13.93 minutes longer than the dropped clear-weather baseline, holding other features constant. |
| num__distance_km | 11.1040 | About 11.10 additional minutes per kilometre, holding other features constant. |
| cat__weather_rain | 5.8615 | About 5.86 minutes longer than the dropped clear-weather baseline, holding other features constant. |

Chosen Lasso sets **18** coefficients exactly to zero. Zeroed feature names: num__items, num__hour_sin, num__hour_cos, num__restaurant_frequency, num__price_tier, cat__city_Delhi, cat__city_Hyderabad, cat__city_Mumbai, cat__city_Pune, cat__payment_mode_cod, cat__payment_mode_upi, cat__payment_mode_wallet, cat__cuisine_Chinese, cat__cuisine_Desserts, cat__cuisine_North Indian, cat__cuisine_Pizza, cat__cuisine_South Indian, cat__distance_band_medium. Lasso can drive coefficients exactly to zero through its L1 penalty; Ridge shrinks coefficients continuously but generally does not set them exactly to zero.

### Regularisation grid results

The exhaustive logarithmic alpha grid was `[0.001, 0.00518, 0.02683, 0.13895, 0.71969, 3.7276, 19.307, 100]` (ElasticNet additionally tested l1_ratio 0.2, 0.5, 0.8). Chosen values are in the validation comparison table above.

### Random forest OOB and validation

| OOB R-squared | ETA validation R-squared | ETA validation RMSE | Test R-squared (reporting only) |
|---:|---:|---:|---:|
| 0.8653 | 0.8649 | 5.259 | 0.8644 |

Impurity importance top five:

| Feature | Importance |
|---|---:|
| num__distance_km | 0.66192 |
| num__prep_time_min | 0.14926 |
| num__distance_rain_interaction | 0.05724 |
| num__rider_load | 0.02651 |
| num__peak_hour | 0.02278 |

Permutation importance top five (RMSE increase; deterministic 600-row ETA-validation subsample):

| Feature | Importance |
|---|---:|
| num__promo_used | 10.62401 |
| num__hour | 3.37663 |
| num__hour_sin | 2.51013 |
| num__order_value_inr | 0.92501 |
| num__peak_hour | 0.75141 |

Impurity importance measures split-level reduction accumulated by the forest; permutation importance measures validation-score degradation when a feature is shuffled, so correlated features and feature interactions can make the rankings differ.

XGBoost early stopping best iteration 212; validation RMSE 4.899.
