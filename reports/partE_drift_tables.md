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
