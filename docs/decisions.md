# Architecture and responsible-AI decision records

## Decision 1 — preserve training-serving feature parity
- **Context:** The Part B pipelines use a fitted restaurant-frequency map and feature engineering.
- **Decision:** Load the saved sklearn pipelines once at API startup and keep `build_features` as the first pipeline step.
- **Consequence:** API predictions can be compared directly with offline pipeline outputs; the service must ship the matching restaurant reference data.

## Decision 2 — cost-derived cancellation threshold
- **Context:** False negatives are more costly than false positives under the exercise assumptions.
- **Decision:** Use the saved Part B out-of-fold cost-optimal threshold; never tune it on the test set.
- **Consequence:** Threshold is reproducible and tied to the assumed INR cost model, but must be revisited if operational costs change.

## Decision 3 — supportive human-in-the-loop actions
- **Context:** Cancellation scores are uncertain and subgroup metrics can be noisy.
- **Decision:** Use no-action, confirmation-message and human-call bands; do not auto-cancel orders.
- **Consequence:** Reduces risk of punitive automation but creates contact-centre workload and customer-friction costs.

## Risk register
| Risk | Likelihood / impact | Mitigation | Owner / trigger |
|---|---|---|---|
| Feature/data drift | Medium / High | PSI, KS and schema monitoring; time-based revalidation | ML operations; PSI > 0.20 |
| Training-serving skew | Low / High | Shared persisted pipeline; parity tests | API owner; parity error > 1e-9 |
| Unequal city outcomes | Medium / High | City metrics, small-sample caution, human review | Responsible-AI owner; ratio < 0.80 |
| Sensitive data in logs | Medium / High | Allowlisted scalar fields only; no request body or identifiers | Security owner; log audit failure |
| Unsupported policy answer | Medium / Medium | Similarity threshold and exact refusal | Support owner; unsupported answer audit |
