# Part E — Serving, MLOps, monitoring and responsible AI

## API and training-serving parity
The FastAPI app in `app/main.py` implements `/`, `/health`, `/info`, `/predict/eta`, `/predict/cancel-risk` and `/support/ask`. Pydantic validates inputs; models and threshold load once at startup. Both saved pipelines are asserted to start with the same `build_features` function used in training.

API contract verification (`PYTHONPATH=. python tests/api_checks.py`):

```text
GET /, /health, /info: PASS (200)
POST /predict/eta and /predict/cancel-risk: PASS (200)
Offline/API parity: PASS (5 rows, ETA and cancel probability absolute error <= 1e-9)
Invalid items=0: PASS (HTTP 422)
POST /support/ask valid question: PASS (HTTP 200)
Prompt injection: PASS (refused=True)
API checks passed.
```

The support route applies the Part D input guard, harmful-content handling, retrieval threshold and output privacy guard. The local support engine is the documented Part D TF-IDF/rule-based fallback, not a hosted or generative LLM.

## Packaging and container status
`requirements.txt`, `.gitignore`, `.dockerignore` and `Dockerfile` are provided. Docker is not installed in this execution environment (`docker: command not found`), so no image build/run or container `/health` result is claimed. The exact local API command is `PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000`.

## Release gates
Run `PYTHONPATH=. python mlops/pipeline_gates.py` for the normal gate and `PYTHONPATH=. python mlops/pipeline_gates.py --force-constant` for a deliberately failing gate. The failure injection explicitly trips the constant-feature gate and returns exit status 1. The 5% minority-share threshold is configurable because genuinely rare operational events can fall below it; this synthetic split is above 5%, while a production team should set a context-specific floor rather than silently reject rare-event data.

## Structured logging and monitoring
Each ETA/cancellation prediction writes only timestamp, model version, endpoint, scalar prediction, confidence proxy and latency; no request body, key, customer/order identifier or personal data is recorded. ETA confidence is a neutral placeholder (1.0), not a calibrated probability; cancellation confidence is max(p, 1-p). Monitoring implements prediction/error counters, the last-100 cancellation-flag share gauge and a latency distribution.

| Requests | P50 latency (ms) | P95 latency (ms) | P99 latency (ms) |
|---:|---:|---:|---:|
| 200 | 8.8849 | 11.7680 | 14.7670 |

P99 matters because it exposes the slowest tail experienced by a small but important share of users; an average can hide those stalls. The 200-request run recorded 200 predictions and 0 errors; the last-100 cancellation-flag gauge was 0.1900.

### Twenty sample prediction-log lines
The following are the first 20 entries from `logs/predictions.jsonl` (the log file is ignored by Git):

```json
{"timestamp":"2026-12-11T03:56:52.761779+00:00","model_version":"2026.12.11","endpoint":"/predict/eta","prediction":49.307103,"confidence":1.0,"latency_ms":9.7171}
```
```json
{"timestamp":"2026-12-11T03:56:52.774208+00:00","model_version":"2026.12.11","endpoint":"/predict/cancel-risk","prediction":0.5424673,"confidence":0.5424673,"latency_ms":10.2934,"flag":false}
```
```json
{"timestamp":"2026-12-11T03:56:52.785291+00:00","model_version":"2026.12.11","endpoint":"/predict/eta","prediction":58.96085,"confidence":1.0,"latency_ms":9.1225}
```
```json
{"timestamp":"2026-12-11T03:56:52.797029+00:00","model_version":"2026.12.11","endpoint":"/predict/cancel-risk","prediction":0.13878305,"confidence":0.86121695,"latency_ms":10.0869,"flag":false}
```
```json
{"timestamp":"2026-12-11T03:56:52.807872+00:00","model_version":"2026.12.11","endpoint":"/predict/eta","prediction":58.606941,"confidence":1.0,"latency_ms":8.6369}
```
```json
{"timestamp":"2026-12-11T03:56:52.818692+00:00","model_version":"2026.12.11","endpoint":"/predict/cancel-risk","prediction":0.38925388,"confidence":0.61074612,"latency_ms":9.1522,"flag":false}
```
```json
{"timestamp":"2026-12-11T03:56:52.829434+00:00","model_version":"2026.12.11","endpoint":"/predict/eta","prediction":56.819883,"confidence":1.0,"latency_ms":9.1373}
```
```json
{"timestamp":"2026-12-11T03:56:52.844469+00:00","model_version":"2026.12.11","endpoint":"/predict/cancel-risk","prediction":0.45025536,"confidence":0.54974464,"latency_ms":10.5013,"flag":false}
```
```json
{"timestamp":"2026-12-11T03:56:52.854671+00:00","model_version":"2026.12.11","endpoint":"/predict/eta","prediction":58.896467,"confidence":1.0,"latency_ms":8.283}
```
```json
{"timestamp":"2026-12-11T03:56:52.864814+00:00","model_version":"2026.12.11","endpoint":"/predict/cancel-risk","prediction":0.25228772,"confidence":0.74771228,"latency_ms":8.6498,"flag":false}
```
```json
{"timestamp":"2026-12-11T03:56:52.875458+00:00","model_version":"2026.12.11","endpoint":"/predict/eta","prediction":58.849661,"confidence":1.0,"latency_ms":9.2522}
```
```json
{"timestamp":"2026-12-11T03:56:52.889014+00:00","model_version":"2026.12.11","endpoint":"/predict/cancel-risk","prediction":0.45799905,"confidence":0.54200095,"latency_ms":10.1562,"flag":false}
```
```json
{"timestamp":"2026-12-11T03:56:52.900132+00:00","model_version":"2026.12.11","endpoint":"/predict/eta","prediction":43.429715,"confidence":1.0,"latency_ms":9.0262}
```
```json
{"timestamp":"2026-12-11T03:56:52.912235+00:00","model_version":"2026.12.11","endpoint":"/predict/cancel-risk","prediction":0.36779541,"confidence":0.63220459,"latency_ms":10.216,"flag":false}
```
```json
{"timestamp":"2026-12-11T03:56:52.925070+00:00","model_version":"2026.12.11","endpoint":"/predict/eta","prediction":43.291282,"confidence":1.0,"latency_ms":10.8311}
```
```json
{"timestamp":"2026-12-11T03:56:52.936366+00:00","model_version":"2026.12.11","endpoint":"/predict/cancel-risk","prediction":0.31147507,"confidence":0.68852493,"latency_ms":9.3811,"flag":false}
```
```json
{"timestamp":"2026-12-11T03:56:52.948043+00:00","model_version":"2026.12.11","endpoint":"/predict/eta","prediction":61.06265,"confidence":1.0,"latency_ms":9.2928}
```
```json
{"timestamp":"2026-12-11T03:56:52.958460+00:00","model_version":"2026.12.11","endpoint":"/predict/cancel-risk","prediction":0.54314011,"confidence":0.54314011,"latency_ms":8.7585,"flag":false}
```
```json
{"timestamp":"2026-12-11T03:56:52.969052+00:00","model_version":"2026.12.11","endpoint":"/predict/eta","prediction":87.810063,"confidence":1.0,"latency_ms":9.071}
```
```json
{"timestamp":"2026-12-11T03:56:52.978761+00:00","model_version":"2026.12.11","endpoint":"/predict/cancel-risk","prediction":0.21899141,"confidence":0.78100859,"latency_ms":8.1598,"flag":false}
```

## Drift detection
The tables below report the six numeric inputs (with duplicate quantile edges removed and actual bin counts), KS tests, PSI and four-category weather PSI for the unshifted and deliberately shifted test sets. `prep_time_min` and `rider_load` remain monitored even if excluded from a particular model feature set. The shifted copy increases distance by 4 km and raises heavy-rain share to 25%.

# Drift detection results

Reference: `data/train.csv` (9,568 rows). Numeric PSI uses reference quantile bins with duplicate edges removed; missing numeric values are ignored. Weather PSI uses clear/rain/heavy_rain/missing; missing weather is a separate category (193 rows in train and 46 in test). `promo_used` collapses to one bin in this reference distribution, so its PSI is 0 by definition.

## Unshifted `data/test.csv`

| Feature | Bins/categories | KS statistic | KS p-value | PSI | Status |
|---|---:|---:|---:|---:|---|
| items | 6 | 0.008047658862876254 | 0.9996196957539176 | 0.000744 | no drift |
| order_value_inr | 10 | 0.013273411371237458 | 0.8861135851211139 | 0.001676 | no drift |
| distance_km | 10 | 0.014176842691299322 | 0.847073375807622 | 0.003085 | no drift |
| prep_time_min | 10 | 0.014360506265292339 | 0.832381302490443 | 0.002971 | no drift |
| rider_load | 5 | 0.004768656924080175 | 0.999999999992189 | 0.000899 | no drift |
| promo_used | 1 | 0.008047658862876254 | 0.9996196957539176 | 0.000000 | no drift |
| weather | 4 | — | — | 0.000682 | no drift |

## Shifted test copy

| Feature | Bins/categories | KS statistic | KS p-value | PSI | Status |
|---|---:|---:|---:|---:|---|
| items | 6 | 0.008047658862876254 | 0.9996196957539176 | 0.000744 | no drift |
| order_value_inr | 10 | 0.013273411371237458 | 0.8861135851211139 | 0.001676 | no drift |
| distance_km | 10 | 0.6178446143052324 | 3.41e-321 | 4.890245 | significant drift |
| prep_time_min | 10 | 0.014360506265292339 | 0.832381302490443 | 0.002971 | no drift |
| rider_load | 5 | 0.004768656924080175 | 0.999999999992189 | 0.000899 | no drift |
| promo_used | 1 | 0.008047658862876254 | 0.9996196957539176 | 0.000000 | no drift |
| weather | 4 | — | — | 0.232559 | significant drift |

## Shift construction and retraining rule

The shifted copy adds 4 km to every `distance_km` value and relabels a seeded random sample of non-heavy-rain weather rows (including missing weather) until heavy rain is exactly 598/2392 rows (25% rounded).
Retrain only after a confirmed PSI above 0.20 persists across two consecutive monitoring windows or a material performance/fairness regression is observed; first investigate upstream schema, seasonality and data-quality changes. Do not retrain automatically on drift alone: require a time-based holdout evaluation and release-gate pass.


## Responsible AI — fairness
At the saved threshold 0.59:

| City | Orders | Positives | Selection rate | TPR | FPR | Precision |
| --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 33 | 0.1699 | 0.5455 | 0.1443 | 0.2045 |
| Delhi | 450 | 25 | 0.1467 | 0.5600 | 0.1224 | 0.2121 |
| Hyderabad | 426 | 29 | 0.1690 | 0.5862 | 0.1385 | 0.2361 |
| Mumbai | 525 | 29 | 0.1676 | 0.6552 | 0.1391 | 0.2159 |
| Pune | 473 | 41 | 0.1564 | 0.5610 | 0.1181 | 0.3108 |

- Demographic parity difference (max minus min selection rate): **0.0232**.
- Equal-opportunity difference (max minus min city TPR): **0.1097**.
- Selection ratio (lowest / highest city selection rate): **0.8633**; not flagged against the 0.80 threshold.

City-level positive counts are small, so TPR and precision can vary substantially and should not be interpreted as stable population estimates. A mitigation is to investigate data quality and calibration by city and use human review for borderline scores; group-specific thresholds could reduce measured disparities but risk inconsistent treatment and unstable thresholds with small samples, so they are not applied here.

## Responsible AI — privacy inventory
The following inventory covers all columns/keys in the six generated CSV files and two generated JSON files. Direct identifiers are excluded from logs; quasi-identifiers are also excluded rather than pseudonymised in this prediction service. Pseudonymisation replaces an identifier with a controlled token while a re-link key exists; anonymisation removes the ability to re-identify a person by reasonably available means.

| Data file | Column / key | Classification | Logging decision | Reason |
| --- | --- | --- | --- | --- |
| orders.csv | order_id | direct identifier | Exclude direct identifiers from logs; minimise quasi-identifiers. | Do not log; unique order key. |
| orders.csv | customer_id | direct identifier | Exclude direct identifiers from logs; minimise quasi-identifiers. | Joinable customer key; exclude from prediction logs. |
| orders.csv | restaurant_id | quasi-identifier | Exclude direct identifiers from logs; minimise quasi-identifiers. | Stable entity key; keep only inside controlled feature processing. |
| orders.csv | order_ts | quasi-identifier | Exclude direct identifiers from logs; minimise quasi-identifiers. | Fine-grained timestamp can combine with other fields. |
| orders.csv | city | quasi-identifier | Exclude direct identifiers from logs; minimise quasi-identifiers. | Coarse location; can narrow a person when linked. |
| orders.csv | items | non-identifying | Exclude direct identifiers from logs; minimise quasi-identifiers. | Basket count. |
| orders.csv | order_value_inr | quasi-identifier | Exclude direct identifiers from logs; minimise quasi-identifiers. | Behavioural/transaction amount. |
| orders.csv | distance_km | quasi-identifier | Exclude direct identifiers from logs; minimise quasi-identifiers. | Potentially revealing delivery context. |
| orders.csv | prep_time_min | non-identifying | Exclude direct identifiers from logs; minimise quasi-identifiers. | Operational duration. |
| orders.csv | rider_load | non-identifying | Exclude direct identifiers from logs; minimise quasi-identifiers. | Operational count. |
| orders.csv | weather | non-identifying | Exclude direct identifiers from logs; minimise quasi-identifiers. | Coarse environmental category. |
| orders.csv | payment_mode | quasi-identifier | Exclude direct identifiers from logs; minimise quasi-identifiers. | Payment behaviour category. |
| orders.csv | promo_used | non-identifying | Exclude direct identifiers from logs; minimise quasi-identifiers. | Binary promotion flag. |
| orders.csv | delivery_time_min | non-identifying | Exclude direct identifiers from logs; minimise quasi-identifiers. | Outcome duration. |
| orders.csv | cancelled | non-identifying | Exclude direct identifiers from logs; minimise quasi-identifiers. | Outcome label. |
| orders.csv | refund_issued | non-identifying | Exclude direct identifiers from logs; minimise quasi-identifiers. | Outcome indicator. |
| customers.csv | customer_id | direct identifier | Exclude direct identifiers from logs; minimise quasi-identifiers. | Stable customer join key. |
| customers.csv | city | quasi-identifier | Exclude direct identifiers from logs; minimise quasi-identifiers. | Coarse location. |
| customers.csv | monthly_orders | quasi-identifier | Exclude direct identifiers from logs; minimise quasi-identifiers. | Behavioural profile. |
| customers.csv | avg_order_value_inr | quasi-identifier | Exclude direct identifiers from logs; minimise quasi-identifiers. | Behavioural/financial profile. |
| customers.csv | promo_share | quasi-identifier | Exclude direct identifiers from logs; minimise quasi-identifiers. | Behavioural profile. |
| customers.csv | late_night_share | quasi-identifier | Exclude direct identifiers from logs; minimise quasi-identifiers. | Behavioural profile. |
| restaurants.csv | restaurant_id | quasi-identifier | Exclude direct identifiers from logs; minimise quasi-identifiers. | Stable joinable business key; not a personal identifier. |
| restaurants.csv | cuisine | non-identifying | Exclude direct identifiers from logs; minimise quasi-identifiers. | Business category. |
| restaurants.csv | rating | non-identifying | Exclude direct identifiers from logs; minimise quasi-identifiers. | Aggregate business rating. |
| restaurants.csv | avg_prep_min | non-identifying | Exclude direct identifiers from logs; minimise quasi-identifiers. | Operational aggregate. |
| restaurants.csv | price_tier | non-identifying | Exclude direct identifiers from logs; minimise quasi-identifiers. | Coarse business category. |
| anomaly_truth.csv | order_id | direct identifier | Exclude direct identifiers from logs; minimise quasi-identifiers. | Joinable order key in synthetic data. |
| interactions.csv | user_id | direct identifier | Exclude direct identifiers from logs; minimise quasi-identifiers. | Stable pseudonymous user key; linkable across rows. |
| interactions.csv | restaurant_id | quasi-identifier | Exclude direct identifiers from logs; minimise quasi-identifiers. | Joinable business key. |
| interactions.csv | rating | quasi-identifier | Exclude direct identifiers from logs; minimise quasi-identifiers. | Preference signal when linked to a user. |
| tickets.csv | ticket_id | direct identifier | Exclude direct identifiers from logs; minimise quasi-identifiers. | Unique support-ticket key. |
| tickets.csv | text | quasi-identifier | Exclude direct identifiers from logs; minimise quasi-identifiers. | Free text may contain identifiers even in synthetic examples. |
| tickets.csv | category | non-identifying | Exclude direct identifiers from logs; minimise quasi-identifiers. | Coarse support label. |
| help_center.json | doc_id | non-identifying | Do not place corpus or evaluation payloads in prediction logs. | Synthetic policy document key. |
| help_center.json | text | non-identifying | Do not place corpus or evaluation payloads in prediction logs. | Synthetic policy text; no customer data by design. |
| golden_set.json | question | non-identifying | Do not place corpus or evaluation payloads in prediction logs. | Synthetic evaluation query; review free text before using real questions. |
| golden_set.json | expected_doc_id | non-identifying | Do not place corpus or evaluation payloads in prediction logs. | Synthetic policy reference. |


Prediction logs store no identifiers at all. This minimises linkability and is sufficient for aggregate operational monitoring; debugging should use a separately controlled, time-limited correlation mechanism if ever required.

## Human oversight policy
Risk bands use 0.30 (a point on the Stage 2 threshold-sweep grid) as the lower boundary and the saved cost-optimal threshold as the upper boundary. Counts and cost estimates are scaled from the held-out test set to 1,000 orders.

| Risk band | Action | Orders / 1,000 | Cancelled / 1,000 | Estimated cost / 1,000 |
| --- | --- | --- | --- | --- |
| < lower cut-off | No action | 339.0 | 3.8 | INR 451.51 |
| lower cut-off to threshold | Proactive confirmation message | 498.7 | 23.8 | INR 7123.75 |
| at/above threshold | Human support call | 162.2 | 38.0 | INR 1862.46 |


The cost estimate applies INR 120 to a cancellation left without intervention in the no-action band and INR 15 to a non-cancelled order receiving a confirmation/call in an intervention band. These costs inherit the assignment's assumptions and do not measure the full customer-experience cost.

## Model documentation and decisions
See `docs/model_card_eta.md`, `docs/model_card_cancel_risk.md` and `docs/decisions.md` for intended use, training data, overall and city-level metrics, limitations, ethical considerations, three decision records and a risk register.

## Version control and reproducibility
The working directory is not currently a Git repository, so no commit history is claimed. The assignment requires at least 12 meaningful commits across at least 8 calendar days between 1 and 20 December 2026; this must be satisfied through genuine incremental work and pushed to the public `main` branch.
