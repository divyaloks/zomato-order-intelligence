"""Generate Part E monitoring, fairness, privacy and documentation artefacts."""
from pathlib import Path
import json, sys, math
import numpy as np, pandas as pd, joblib
from sklearn.metrics import mean_squared_error, average_precision_score, precision_score, recall_score, confusion_matrix
from fastapi.testclient import TestClient
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from app.main import app
from mlops.monitoring import MONITOR

eta=joblib.load(ROOT/'models/eta_pipeline.joblib'); cancel=joblib.load(ROOT/'models/cancel_pipeline.joblib')
train=pd.read_csv(ROOT/'data/train.csv'); test=pd.read_csv(ROOT/'data/test.csv')
threshold=float(json.loads((ROOT/'models/cancel_threshold.json').read_text())['threshold'])
y=test.cancelled.astype(int).to_numpy(); ep=eta.predict(test); cp=cancel.predict_proba(test)[:,1]; pred=(cp>=threshold).astype(int)

# Fairness by city at the Part B threshold.
fair=[]
for city,g in test.assign(_p=pred).groupby('city'):
    yy=g.cancelled.astype(int).to_numpy(); pp=g._p.to_numpy()
    tn,fp,fn,tp=confusion_matrix(yy,pp,labels=[0,1]).ravel()
    fair.append({'city':city,'n':len(g),'positives':int(yy.sum()),'selection':float(pp.mean()),
                 'tpr':float(tp/(tp+fn)) if tp+fn else float('nan'),
                 'fpr':float(fp/(fp+tn)) if fp+tn else float('nan'),
                 'precision':float(tp/(tp+fp)) if tp+fp else 0.0})
sel=[r['selection'] for r in fair]; tprs=[r['tpr'] for r in fair if np.isfinite(r['tpr'])]
dpd=max(sel)-min(sel); eod=max(tprs)-min(tprs); sr=min(sel)/max(sel) if max(sel)>0 else 0

# Human-oversight bands use the saved cost-optimal threshold and half that threshold.
low=0.30  # second operational boundary is a point on the Stage 2 0.05–0.95 sweep grid
oversight=[]
for name,mask,action in [('< lower cut-off',cp<low,'No action'),('lower cut-off to threshold',(cp>=low)&(cp<threshold),'Proactive confirmation message'),('at/above threshold',cp>=threshold,'Human support call')]:
    n=int(mask.sum()); positives=int(y[mask].sum()); negatives=n-positives
    # For the no-action band, missed cancellations are the exposure; action bands incur call/message costs for non-cancellations.
    cost=positives*120 if action=='No action' else negatives*15
    oversight.append({'band':name,'action':action,'orders_per_1000':n/len(test)*1000,
                      'cancelled_per_1000':positives/len(test)*1000,'cost_per_1000':cost/len(test)*1000})

# 200 API requests: one endpoint per request, alternating to measure both routes.
cols=['restaurant_id','order_ts','city','items','order_value_inr','distance_km','prep_time_min','rider_load','weather','payment_mode','promo_used']
valid=test.dropna(subset=cols).head(200)
if len(valid)<200: raise RuntimeError(f'Need 200 API-compatible test rows, found {len(valid)}')
logpath=ROOT/'logs/predictions.jsonl'; logpath.parent.mkdir(exist_ok=True); logpath.write_text('')
MONITOR.total_predictions=0; MONITOR.total_errors=0; MONITOR.cancel_flags.clear(); MONITOR.latencies.clear()
with TestClient(app) as client:
    for i,(_,row) in enumerate(valid.iterrows()):
        payload={k:(int(row[k]) if k in ['restaurant_id','items','promo_used'] else float(row[k]) if k in ['order_value_inr','distance_km','prep_time_min','rider_load'] else str(row[k])) for k in cols}
        response=client.post('/predict/eta' if i%2==0 else '/predict/cancel-risk',json=payload)
        if response.status_code!=200: raise RuntimeError(f'API simulation failed: {response.status_code} {response.text}')
monitor=MONITOR.snapshot(); log_lines=logpath.read_text().splitlines()

# Segment model metrics by city.
segment_rows=[]
for city,g in test.groupby('city'):
    ix=g.index.to_numpy(); yy=g.cancelled.astype(int).to_numpy(); pp=cp[np.isin(test.index,ix)]; predg=(pp>=threshold).astype(int)
    segment_rows.append({'city':city,'n':len(g),'eta_rmse':float(np.sqrt(mean_squared_error(g.delivery_time_min,eta.predict(g)))),
                         'cancel_pr_auc':float(average_precision_score(yy,pp)) if len(np.unique(yy))>1 else float('nan'),
                         'cancel_precision':float(precision_score(yy,predg,zero_division=0)),
                         'cancel_recall':float(recall_score(yy,predg,zero_division=0))})

# Privacy inventory: all source CSV columns and JSON keys, classified one by one.
class_map={
 'orders.csv': {'order_id':('direct identifier','Do not log; unique order key.'),'customer_id':('direct identifier','Joinable customer key; exclude from prediction logs.'),'restaurant_id':('quasi-identifier','Stable entity key; keep only inside controlled feature processing.'),'order_ts':('quasi-identifier','Fine-grained timestamp can combine with other fields.'),'city':('quasi-identifier','Coarse location; can narrow a person when linked.'),'items':('non-identifying','Basket count.'),'order_value_inr':('quasi-identifier','Behavioural/transaction amount.'),'distance_km':('quasi-identifier','Potentially revealing delivery context.'),'prep_time_min':('non-identifying','Operational duration.'),'rider_load':('non-identifying','Operational count.'),'weather':('non-identifying','Coarse environmental category.'),'payment_mode':('quasi-identifier','Payment behaviour category.'),'promo_used':('non-identifying','Binary promotion flag.'),'delivery_time_min':('non-identifying','Outcome duration.'),'cancelled':('non-identifying','Outcome label.'),'refund_issued':('non-identifying','Outcome indicator.')},
 'customers.csv': {'customer_id':('direct identifier','Stable customer join key.'),'city':('quasi-identifier','Coarse location.'),'monthly_orders':('quasi-identifier','Behavioural profile.'),'avg_order_value_inr':('quasi-identifier','Behavioural/financial profile.'),'promo_share':('quasi-identifier','Behavioural profile.'),'late_night_share':('quasi-identifier','Behavioural profile.')},
 'restaurants.csv': {'restaurant_id':('quasi-identifier','Stable joinable business key; not a personal identifier.'),'cuisine':('non-identifying','Business category.'),'rating':('non-identifying','Aggregate business rating.'),'avg_prep_min':('non-identifying','Operational aggregate.'),'price_tier':('non-identifying','Coarse business category.')},
 'anomaly_truth.csv': {'order_id':('direct identifier','Joinable order key in synthetic data.')},
 'interactions.csv': {'user_id':('direct identifier','Stable pseudonymous user key; linkable across rows.'),'restaurant_id':('quasi-identifier','Joinable business key.'),'rating':('quasi-identifier','Preference signal when linked to a user.')},
 'tickets.csv': {'ticket_id':('direct identifier','Unique support-ticket key.'),'text':('quasi-identifier','Free text may contain identifiers even in synthetic examples.'),'category':('non-identifying','Coarse support label.')},
 'help_center.json': {'doc_id':('non-identifying','Synthetic policy document key.'),'text':('non-identifying','Synthetic policy text; no customer data by design.')},
 'golden_set.json': {'question':('non-identifying','Synthetic evaluation query; review free text before using real questions.'),'expected_doc_id':('non-identifying','Synthetic policy reference.')},
}
privacy=[]
for fname,mapping in class_map.items():
    if fname.endswith('.csv'):
        df=pd.read_csv(ROOT/'data'/fname)
        for c in df.columns:
            kind,why=mapping.get(c,('non-identifying','No identifying semantics in this synthetic field.'))
            privacy.append((fname,c,kind,'Exclude direct identifiers from logs; minimise quasi-identifiers.',why))
    else:
        obj=json.loads((ROOT/'data'/fname).read_text())
        keys=list(obj[0].keys()) if isinstance(obj,list) and obj else list(obj.keys())
        for c in keys:
            kind,why=mapping.get(c,('non-identifying','Synthetic evaluation/policy content.'))
            privacy.append((fname,c,kind,'Do not place corpus or evaluation payloads in prediction logs.',why))

# Write model cards and decision records.
def table(rows,headers):
    s='| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'
    for row in rows: s+='| '+' | '.join(str(x) for x in row)+' |\n'
    return s
segment_md=table([[r['city'],r['n'],f"{r['eta_rmse']:.3f}",f"{r['cancel_pr_auc']:.3f}",f"{r['cancel_precision']:.3f}",f"{r['cancel_recall']:.3f}"] for r in segment_rows],['City','N','ETA RMSE (min)','Cancel PR-AUC','Precision','Recall'])
eta_rmse=float(np.sqrt(mean_squared_error(test.delivery_time_min,ep)))
base_rmse=float(np.sqrt(mean_squared_error(test.delivery_time_min,np.repeat(train.delivery_time_min.mean(),len(test)))))
(ROOT/'docs/model_card_eta.md').write_text(f'''# Model card — ETA regression\n\n## Intended use\nOrder-time delivery-duration estimate for operational planning and customer-facing ETA assistance in this synthetic exercise. It is not a guarantee and must be refreshed as dispatch conditions change.\n\n## Training data and method\nSynthetic Part A training split (9,568 rows); test split (2,392 rows). The saved pipeline begins with the shared `build_features` function, then training-fitted preprocessing and Lasso regression. Post-outcome fields are excluded.\n\n## Overall performance\n- Test RMSE: {eta_rmse:.3f} minutes; test baseline RMSE: {base_rmse:.3f} minutes; relative RMSE reduction: {(1-eta_rmse/base_rmse):.1%}.\n- The model is evaluated on a random stratified split, not a forward-in-time or geographic external test.\n\n## Performance by city\n{segment_md}\n## Limitations and ethical considerations\nSynthetic data cannot establish real-world Zomato performance. Weather and preparation-time inputs can be missing or stale; prediction errors may differ by city, restaurant or peak period. Avoid presenting point predictions as certainty, monitor residuals by segment, and keep human dispatch override available.\n''')
(ROOT/'docs/model_card_cancel_risk.md').write_text(f'''# Model card — cancellation risk\n\n## Intended use\nPrioritise low-cost proactive order confirmation and human support review. It must not automatically cancel an order, penalise a customer, or restrict service.\n\n## Training data and method\nSynthetic Part A training split (9,568 rows; cancellation prevalence {train.cancelled.mean():.2%}). Saved XGBoost pipeline uses the shared `build_features` transformer and training-fitted preprocessing. The operating threshold {threshold:.2f} was selected from training out-of-fold probabilities using the stated false-negative/false-positive cost ratio; it was not tuned on the test set.\n\n## Overall performance\n- Test PR-AUC: {average_precision_score(y,cp):.4f}; test positive rate: {y.mean():.4f}.\n- At threshold {threshold:.2f}: precision {precision_score(y,pred,zero_division=0):.4f}; recall {recall_score(y,pred,zero_division=0):.4f}.\n\n## Performance by city\n{segment_md}\n## Limitations and ethical considerations\nThe target and costs are synthetic assumptions. Low prevalence means precision can remain modest even when recall is useful. City-level positive counts are small, so subgroup metrics are noisy. Use the score only for supportive interventions, never punitive decisions; monitor calibration, drift and subgroup outcomes, and retain human review.\n''')
(ROOT/'docs/decisions.md').write_text('''# Architecture and responsible-AI decision records\n\n## Decision 1 — preserve training-serving feature parity\n- **Context:** The Part B pipelines use a fitted restaurant-frequency map and feature engineering.\n- **Decision:** Load the saved sklearn pipelines once at API startup and keep `build_features` as the first pipeline step.\n- **Consequence:** API predictions can be compared directly with offline pipeline outputs; the service must ship the matching restaurant reference data.\n\n## Decision 2 — cost-derived cancellation threshold\n- **Context:** False negatives are more costly than false positives under the exercise assumptions.\n- **Decision:** Use the saved Part B out-of-fold cost-optimal threshold; never tune it on the test set.\n- **Consequence:** Threshold is reproducible and tied to the assumed INR cost model, but must be revisited if operational costs change.\n\n## Decision 3 — supportive human-in-the-loop actions\n- **Context:** Cancellation scores are uncertain and subgroup metrics can be noisy.\n- **Decision:** Use no-action, confirmation-message and human-call bands; do not auto-cancel orders.\n- **Consequence:** Reduces risk of punitive automation but creates contact-centre workload and customer-friction costs.\n\n## Risk register\n| Risk | Likelihood / impact | Mitigation | Owner / trigger |\n|---|---|---|---|\n| Feature/data drift | Medium / High | PSI, KS and schema monitoring; time-based revalidation | ML operations; PSI > 0.20 |\n| Training-serving skew | Low / High | Shared persisted pipeline; parity tests | API owner; parity error > 1e-9 |\n| Unequal city outcomes | Medium / High | City metrics, small-sample caution, human review | Responsible-AI owner; ratio < 0.80 |\n| Sensitive data in logs | Medium / High | Allowlisted scalar fields only; no request body or identifiers | Security owner; log audit failure |\n| Unsupported policy answer | Medium / Medium | Similarity threshold and exact refusal | Support owner; unsupported answer audit |\n''')

# Privacy inventory Markdown.
privacy_md=table(privacy,['Data file','Column / key','Classification','Logging decision','Reason'])
# fairness and oversight tables.
fair_md=table([[r['city'],r['n'],r['positives'],f"{r['selection']:.4f}",f"{r['tpr']:.4f}" if np.isfinite(r['tpr']) else 'n/a',f"{r['fpr']:.4f}" if np.isfinite(r['fpr']) else 'n/a',f"{r['precision']:.4f}"] for r in fair],['City','Orders','Positives','Selection rate','TPR','FPR','Precision'])
over_md=table([[r['band'],r['action'],f"{r['orders_per_1000']:.1f}",f"{r['cancelled_per_1000']:.1f}",f"INR {r['cost_per_1000']:.2f}"] for r in oversight],['Risk band','Action','Orders / 1,000','Cancelled / 1,000','Estimated cost / 1,000'])
lat=monitor['latency_ms']
log_sample='\n'.join('```json\n'+line+'\n```' for line in log_lines[:20])
drift_content=(ROOT/'reports/partE_drift_tables.md').read_text() if (ROOT/'reports/partE_drift_tables.md').exists() else 'Run `PYTHONPATH=. python scripts/partE_drift.py` to generate drift tables.'
report=f'''# Part E — Serving, MLOps, monitoring and responsible AI\n\n## API and training-serving parity\nThe FastAPI app in `app/main.py` implements `/`, `/health`, `/info`, `/predict/eta`, `/predict/cancel-risk` and `/support/ask`. Pydantic validates inputs; models and threshold load once at startup. Both saved pipelines are asserted to start with the same `build_features` function used in training.\n\nAPI contract verification (`PYTHONPATH=. python tests/api_checks.py`):\n\n```text\nGET /, /health, /info: PASS (200)\nPOST /predict/eta and /predict/cancel-risk: PASS (200)\nOffline/API parity: PASS (5 rows, ETA and cancel probability absolute error <= 1e-9)\nInvalid items=0: PASS (HTTP 422)\nPOST /support/ask valid question: PASS (HTTP 200)\nPrompt injection: PASS (refused=True)\nAPI checks passed.\n```\n\nThe support route applies the Part D input guard, harmful-content handling, retrieval threshold and output privacy guard. The local support engine is the documented Part D TF-IDF/rule-based fallback, not a hosted or generative LLM.\n\n## Packaging and container status\n`requirements.txt`, `.gitignore`, `.dockerignore` and `Dockerfile` are provided. Docker is not installed in this execution environment (`docker: command not found`), so no image build/run or container `/health` result is claimed. The exact local API command is `PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000`.\n\n## Release gates\nRun `PYTHONPATH=. python mlops/pipeline_gates.py` for the normal gate and `PYTHONPATH=. python mlops/pipeline_gates.py --force-constant` for a deliberately failing gate. The failure injection explicitly trips the constant-feature gate and returns exit status 1. The 5% minority-share threshold is configurable because genuinely rare operational events can fall below it; this synthetic split is above 5%, while a production team should set a context-specific floor rather than silently reject rare-event data.\n\n## Structured logging and monitoring\nEach ETA/cancellation prediction writes only timestamp, model version, endpoint, scalar prediction, confidence proxy and latency; no request body, key, customer/order identifier or personal data is recorded. ETA confidence is a neutral placeholder (1.0), not a calibrated probability; cancellation confidence is max(p, 1-p). Monitoring implements prediction/error counters, the last-100 cancellation-flag share gauge and a latency distribution.\n\n| Requests | P50 latency (ms) | P95 latency (ms) | P99 latency (ms) |\n|---:|---:|---:|---:|\n| 200 | {lat['p50']:.4f} | {lat['p95']:.4f} | {lat['p99']:.4f} |\n\nP99 matters because it exposes the slowest tail experienced by a small but important share of users; an average can hide those stalls. The 200-request run recorded {monitor['counter']['total_predictions']} predictions and {monitor['counter']['total_errors']} errors; the last-100 cancellation-flag gauge was {monitor['gauge']['last_100_cancel_flag_share']:.4f}.\n\n### Twenty sample prediction-log lines\nThe following are the first 20 entries from `logs/predictions.jsonl` (the log file is ignored by Git):\n\n{log_sample}\n\n## Drift detection\nThe tables below report the six numeric inputs (with duplicate quantile edges removed and actual bin counts), KS tests, PSI and four-category weather PSI for the unshifted and deliberately shifted test sets. `prep_time_min` and `rider_load` remain monitored even if excluded from a particular model feature set. The shifted copy increases distance by 4 km and raises heavy-rain share to 25%.\n\n{drift_content}\n\n## Responsible AI — fairness\nAt the saved threshold {threshold:.2f}:\n\n{fair_md}\n- Demographic parity difference (max minus min selection rate): **{dpd:.4f}**.\n- Equal-opportunity difference (max minus min city TPR): **{eod:.4f}**.\n- Selection ratio (lowest / highest city selection rate): **{sr:.4f}**; {'FLAGGED' if sr<0.80 else 'not flagged'} against the 0.80 threshold.\n\nCity-level positive counts are small, so TPR and precision can vary substantially and should not be interpreted as stable population estimates. A mitigation is to investigate data quality and calibration by city and use human review for borderline scores; group-specific thresholds could reduce measured disparities but risk inconsistent treatment and unstable thresholds with small samples, so they are not applied here.\n\n## Responsible AI — privacy inventory\nThe following inventory covers all columns/keys in the six generated CSV files and two generated JSON files. Direct identifiers are excluded from logs; quasi-identifiers are also excluded rather than pseudonymised in this prediction service. Pseudonymisation replaces an identifier with a controlled token while a re-link key exists; anonymisation removes the ability to re-identify a person by reasonably available means.\n\n{privacy_md}\n\nPrediction logs store no identifiers at all. This minimises linkability and is sufficient for aggregate operational monitoring; debugging should use a separately controlled, time-limited correlation mechanism if ever required.\n\n## Human oversight policy\nRisk bands use 0.30 (a point on the Stage 2 threshold-sweep grid) as the lower boundary and the saved cost-optimal threshold as the upper boundary. Counts and cost estimates are scaled from the held-out test set to 1,000 orders.\n\n{over_md}\n\nThe cost estimate applies INR 120 to a cancellation left without intervention in the no-action band and INR 15 to a non-cancelled order receiving a confirmation/call in an intervention band. These costs inherit the assignment's assumptions and do not measure the full customer-experience cost.\n\n## Model documentation and decisions\nSee `docs/model_card_eta.md`, `docs/model_card_cancel_risk.md` and `docs/decisions.md` for intended use, training data, overall and city-level metrics, limitations, ethical considerations, three decision records and a risk register.\n\n## Version control and reproducibility\nThe working directory is not currently a Git repository, so no commit history is claimed. The assignment requires at least 12 meaningful commits across at least 8 calendar days between 1 and 20 December 2026; this must be satisfied through genuine incremental work and pushed to the public `main` branch.\n'''
(ROOT/'reports/partE_serving_and_responsible_ai.md').write_text(report)
print(f'200 API prediction requests completed; P50={lat["p50"]:.4f} ms P95={lat["p95"]:.4f} ms P99={lat["p99"]:.4f} ms')
print(f'Fairness: DPD={dpd:.4f}, EOD={eod:.4f}, selection_ratio={sr:.4f}')
print(f'Privacy inventory rows={len(privacy)}; sample log lines={min(20,len(log_lines))}')
print('Part E report and model documentation written.')
