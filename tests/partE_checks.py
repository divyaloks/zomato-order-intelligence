"""Structural and artifact checks for Part E."""
from pathlib import Path
import json
import joblib
ROOT=Path(__file__).resolve().parents[1]
for name in ['eta_pipeline','cancel_pipeline']:
    p=joblib.load(ROOT/f'models/{name}.joblib')
    assert p.steps[0][0]=='build_features'
    assert p.steps[0][1].func.__name__=='build_features'
for f in ['app/main.py','mlops/monitoring.py','mlops/drift.py','mlops/pipeline_gates.py','Dockerfile','.dockerignore','reports/partE_serving_and_responsible_ai.md','reports/partE_drift_tables.md','docs/model_card_eta.md','docs/model_card_cancel_risk.md','docs/decisions.md','tests/api_checks.py']:
    assert (ROOT/f).exists(), f'Missing {f}'
logs=(ROOT/'logs/predictions.jsonl').read_text().splitlines()
assert len(logs)>=200, f'Expected at least 200 simulation logs, found {len(logs)}'
for line in logs:
    row=json.loads(line)
    assert {'timestamp','model_version','endpoint','prediction','confidence','latency_ms'} <= set(row)
    assert not any(k in row for k in ['request','body','customer_id','order_id','api_key','token'])
report=(ROOT/'reports/partE_serving_and_responsible_ai.md').read_text()
for token in ['P50 latency','P95 latency','P99 latency','Demographic parity difference','Equal-opportunity difference','Selection ratio','Pseudonymisation','anonymisation','Orders / 1,000']:
    assert token in report, f'Missing report evidence: {token}'
drift=(ROOT/'reports/partE_drift_tables.md').read_text()
assert '4.890245' in drift and '0.232559' in drift and 'bins' in drift.lower()
print('Part E checks passed: API files, shared pipeline steps, 200 privacy-safe logs, drift, fairness, privacy and documentation artifacts.')
