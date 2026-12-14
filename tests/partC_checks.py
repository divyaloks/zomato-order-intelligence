"""Acceptance checks for Part C. Run: PYTHONPATH=. python tests/partC_checks.py"""
from pathlib import Path
import re
import pandas as pd

report = Path('reports/partC_customer_intelligence.md').read_text(encoding='utf-8')
assert all(f'| {k} |' in report for k in range(2, 8))
assert '**Chosen K = 3.**' in report
assert 'Dunn index' in report and '0.33418' in report
assert all(x in report for x in ['PC1', 'PC2', 'PC3', 'PC4', 'Components required to retain at least 95% variance: **3**'])
assert all(x in report for x in ['Premium night customers', 'Steady mid-frequency customers', 'Frequent promotion seekers'])
assert 'Z-score abs(z) > 3' in report and 'IQR 1.5×IQR' in report
assert all(f'| {x:.3f} |' in report for x in (.005, .010, .020))
assert '10.5778' in report and 'mask the mean and standard deviation' in report
assert 'Rating panel sparsity: **0.9179**' in report
assert 'Global training mean | 1.1771' in report and 'collaborative filtering | 0.9694' in report
expected = {1: [71, 58, 56, 46, 6], 2: [42, 68, 10, 8, 59], 3: [1, 11, 12, 13, 14]}
for user, ids in expected.items():
    section = report.split(f'**User {user}**', 1)[1].split('**User ', 1)[0]
    found = [int(x) for x in re.findall(r'^\| \d+ \| (\d+) \|', section, flags=re.M)]
    assert found == ids, (user, found)
# Ensure recommendation lists exclude already-rated restaurants.
interactions = pd.read_csv('data/interactions.csv')
for user, ids in expected.items():
    rated = set(interactions.loc[interactions.user_id == user, 'restaurant_id'].astype(int))
    assert not (rated & set(ids))
print('Part C checks passed: K sweep/Dunn, profiles, PCA, anomaly methods/sensitivity, CF RMSE and recommendation exclusions.')
