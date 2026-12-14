from pathlib import Path
import pandas as pd
from mlops.drift import NUMERIC,numeric_drift,weather_drift,shifted_test
ROOT=Path(__file__).resolve().parents[1]
ref=pd.read_csv(ROOT/'data/train.csv'); test=pd.read_csv(ROOT/'data/test.csv'); shifted=shifted_test(test)
for label,cur in [('Unshifted test',test),('Shifted test',shifted)]:
 print('\n'+label)
 rows=[numeric_drift(ref,cur,f) for f in NUMERIC]+[weather_drift(ref,cur)]
 for r in rows: print(r)
 if label=='Unshifted test': normal=rows
 else: shifted_rows=rows
out=['# Drift detection results','', 'Reference: `data/train.csv` (9,568 rows). Numeric PSI uses reference quantile bins with duplicate edges removed; missing numeric values are ignored. Weather PSI uses clear/rain/heavy_rain/missing; missing weather is a separate category (193 rows in train and 46 in test). `promo_used` collapses to one bin in this reference distribution, so its PSI is 0 by definition.', '']
for label,rows in [('Unshifted `data/test.csv`',normal),('Shifted test copy',shifted_rows)]:
 out += [f'## {label}','', '| Feature | Bins/categories | KS statistic | KS p-value | PSI | Status |','|---|---:|---:|---:|---:|---|']
 for r in rows: out.append(f"| {r['feature']} | {r.get('bins',r.get('categories'))} | {r.get('ks_stat','—') if r.get('ks_stat') is not None else '—'} | {r.get('ks_p','—') if r.get('ks_p') is not None else '—'} | {r['psi']:.6f} | {r['status']} |")
 out.append('')
out += ['## Shift construction and retraining rule','',f"The shifted copy adds 4 km to every `distance_km` value and relabels a seeded random sample of non-heavy-rain weather rows (including missing weather) until heavy rain is exactly {int((shifted.weather=='heavy_rain').sum())}/{len(shifted)} rows (25% rounded).",'Retrain only after a confirmed PSI above 0.20 persists across two consecutive monitoring windows or a material performance/fairness regression is observed; first investigate upstream schema, seasonality and data-quality changes. Do not retrain automatically on drift alone: require a time-based holdout evaluation and release-gate pass.']
(ROOT/'reports/partE_drift_tables.md').write_text('\n'.join(out)+'\n')
