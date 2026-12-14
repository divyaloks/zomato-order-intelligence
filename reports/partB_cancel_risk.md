# Part B Stage 2 — Cancellation risk

Positive class: `cancelled=1`. Train counts: {0: 8942, 1: 626}; test counts: {0: 2235, 1: 157}. Never-cancelled dummy accuracy **0.9344**; no-skill PR-AUC equals test positive rate **0.0656**. Accuracy and ROC-AUC can look strong while missing most rare cancellations; PR-AUC focuses on positive-class retrieval and precision.

## Leakage register and order-time availability

| Column | Decision | Reason |
|---|---|---|
| `order_id` | Exclude | Direct identifier. |
| `customer_id` | Exclude | Identifier; customer profile not used in the order-time feature set. |
| `restaurant_id` | Transform | Raw ID replaced by training-only frequency feature. |
| `order_ts` | Transform | Raw timestamp converted to hour/peak/cyclical features. |
| `delivery_time_min` | Exclude | Realised delivery outcome, unavailable at order time. |
| `cancelled` | Target only | Positive-class label. |
| `refund_issued` | Exclude | Post-outcome field and direct leakage. |
| `prep_time_min` | Keep under explicit assumption | Treated as restaurant-provided prep estimate available at order acceptance; exclude if it is realised elapsed time. |
| `rider_load` | Keep | Current dispatch workload assumed known at prediction time. |

## Candidate comparison (stratified 5-fold, seed 42)

| Approach | Precision | Recall | F1 | PR-AUC | ROC-AUC | PR-AUC SD |
|---|---:|---:|---:|---:|---:|---:|
| Logistic default | 0.505 | 0.049 | 0.090 | 0.263 | 0.780 | 0.039 |
| Logistic balanced | 0.153 | 0.685 | 0.250 | 0.250 | 0.777 | 0.033 |
| Random forest | 0.268 | 0.324 | 0.293 | 0.227 | 0.765 | 0.033 |
| XGBoost weighted | 0.157 | 0.665 | 0.254 | 0.272 | 0.784 | 0.035 |
| Logistic SMOTE (fold-local) | 0.158 | 0.700 | 0.258 | 0.251 | 0.775 | 0.034 |

Selected by highest mean CV PR-AUC: **XGBoost weighted** (configured with `scale_pos_weight = negative_count / positive_count` from the training labels). Its mean PR-AUC is 0.271 versus 0.263 for default logistic regression; the 0.008 difference is smaller than either fold standard deviation (0.034 and 0.040), so this is a near-tie, but XGBoost is selected strictly by the required highest-mean criterion. The SMOTE implementation synthesises minority examples only after each fold-specific preprocessing fit; validation folds and test set remain untouched. The default dummy and PR-AUC baseline are intentionally not headline performance measures.

## Cost threshold

False negative cost INR 120; false positive cost INR 15. Ninety-one thresholds from 0.05 through 0.95 (step 0.01) were evaluated on training out-of-fold probabilities only. OOF threshold selected: **0.59**, cost **INR 5632.8/1,000**.

| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Cost INR/1,000 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 1674 | 561 | 47 | 110 | 0.164 | 0.701 | 0.266 | 5875.8 |
| 0.59 | 1938 | 297 | 66 | 91 | 0.235 | 0.580 | 0.334 | 5173.5 |


## Tree diagnostics

Unpruned tree train PR-AUC 1.000; test PR-AUC 0.078. Pruned tree train PR-AUC 0.198; test PR-AUC 0.191. Root Gini by hand = 0.12229161; library = 0.12229161.

```text
|--- cat__payment_mode_cod <= 0.50
|   |--- num__distance_km <= 0.92
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 1
|   |--- num__distance_km >  0.92
|   |   |--- num__order_value_inr <= -0.28
|   |   |   |--- num__avg_prep_min <= 0.15
|   |   |   |   |--- class: 0
|   |   |   |--- num__avg_prep_min >  0.15
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.28
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 1
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 1
|--- cat__payment_mode_cod >  0.50
|   |--- num__rider_load <= -0.35
|   |   |--- num__distance_km <= -0.49
|   |   |   |--- num__prep_time_min <= 0.16
|   |   |   |   |--- class: 0
|   |   |   |--- num__prep_time_min >  0.16
|   |   |   |   |--- class: 0
|   |   |--- num__distance_km >  -0.49
|   |   |   |--- num__items <= -0.39
|   |   |   |   |--- class: 0
|   |   |   |--- num__items >  -0.39
|   |   |   |   |--- class: 1
|   |--- num__rider_load >  -0.35
|   |   |--- num__order_value_inr <= -0.10
|   |   |   |--- num__distance_km <= 0.26
|   |   |   |   |--- class: 1
|   |   |   |--- num__distance_km >  0.26
|   |   |   |   |--- class: 1
|   |   |--- num__order_value_inr >  -0.10
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 1
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 1

```

## Test metrics and fairness

| City | Selection rate | TPR | FPR | Precision | Positive count |
|---|---:|---:|---:|---:|---:|
| Bengaluru | 0.170 | 0.545 | 0.144 | 0.205 | 33 |
| Delhi | 0.147 | 0.560 | 0.122 | 0.212 | 25 |
| Hyderabad | 0.169 | 0.586 | 0.139 | 0.236 | 29 |
| Mumbai | 0.168 | 0.655 | 0.139 | 0.216 | 29 |
| Pune | 0.156 | 0.561 | 0.118 | 0.311 | 41 |

Demographic parity difference=0.023; equal opportunity difference=0.110; selection ratio=0.863. City positive counts are small, so rates are noisy. A mitigation is threshold calibration or monitoring by city; trade-off: group-specific thresholds add operational complexity and may reduce overall cost performance.

The saved threshold is derived from training OOF predictions only. The final pipeline is `models/cancel_pipeline.joblib`.


## Leakage demonstration and logistic regression (executed diagnostics)

A deliberately leaky logistic regression using both `delivery_time_min` and `refund_issued` achieved test ROC-AUC **0.9975**. These fields are unavailable at order time: delivery time is the realised outcome and refund status is recorded after the outcome. Both are excluded from the production feature set.

| Logistic model | TN | FP | FN | TP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Default | 2228 | 7 | 144 | 13 | 0.650 | 0.083 | 0.147 |
| Class weighted | 1656 | 579 | 42 | 115 | 0.166 | 0.732 | 0.270 |

Five default-logistic test examples (hard class at 0.5 versus predicted probability): `[(100376, 0, 0.019492976232196053), (105045, 0, 0.20474266586632767), (105272, 0, 0.011552219837558645), (104708, 0, 0.00719115071096918), (101619, 1, 0.5316856999460519)]`. Hand-computed precision, recall and F1 were asserted equal to scikit-learn values for both models.


## XGBoost SHAP explanations

The selected model is the XGBoost weighted classifier. TreeExplainer values are computed across the full test set for global importance and on the three risk-ranked orders below for local explanations. Additivity is checked against the XGBoost raw log-odds margin (`predict(output_margin=True)`), not probability; the maximum absolute reconstruction error is 4.77e-07.

| Feature | Mean absolute SHAP value |
|---|---:|
| num__rider_load | 0.315928 |
| cat__payment_mode_cod | 0.315262 |
| num__distance_km | 0.310656 |
| num__order_value_inr | 0.287253 |
| num__promo_used | 0.126229 |


| Test order | Base value | Raw margin | Probability | Top three signed contributions |
|---|---:|---:|---:|---|
| highest-risk (#107570) | 0.01617 | 1.87627 | 0.8672 | num__distance_km +0.5364; cat__payment_mode_cod +0.3446; cat__weather_heavy_rain +0.3396 |
| median-risk (#110794) | 0.01617 | -0.54615 | 0.3668 | num__order_value_inr +0.5322; num__rider_load -0.3609; num__distance_km -0.2787 |
| lowest-risk (#110665) | 0.01617 | -2.04912 | 0.1141 | num__rider_load -0.5644; num__distance_km -0.4440; num__promo_used -0.3179 |


Operations interpretation: the highest-risk order is the strongest candidate for proactive confirmation; the median-risk order should be evaluated against the saved cost threshold; the lowest-risk order does not warrant intervention on model score alone. SHAP describes model associations, not causal effects.
