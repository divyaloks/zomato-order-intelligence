from pathlib import Path
import json, numpy as np, pandas as pd, joblib
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (average_precision_score,roc_auc_score,precision_score,recall_score,f1_score,confusion_matrix,precision_recall_curve)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier
from sklearn.tree import DecisionTreeClassifier,export_text
from sklearn.base import clone
from src.modeling import make_pipeline,feature_input,cost
from src.features import NUMERIC_FEATURES,CATEGORICAL_FEATURES
Path('models').mkdir(exist_ok=True)
tr=pd.read_csv('data/train.csv').reset_index(drop=True); te=pd.read_csv('data/test.csv').reset_index(drop=True); X=feature_input(tr); Xt=feature_input(te); y=tr.cancelled.astype(int); yt=te.cancelled.astype(int); freq=tr.restaurant_id.value_counts().to_dict()
cv=StratifiedKFold(5,shuffle=True,random_state=42)
# Demonstrate post-outcome leakage separately.
leaky=make_pipeline('classification',freq,LogisticRegression(max_iter=2000),True); Xleak=tr[['restaurant_id','order_ts','city','items','order_value_inr','distance_km','prep_time_min','rider_load','weather','payment_mode','promo_used']].copy();
# Model candidates; random oversampling is performed only on each fold's training indices.
candidates={'Logistic default':LogisticRegression(max_iter=2000),'Logistic balanced':LogisticRegression(max_iter=2000,class_weight='balanced'),'Random forest':RandomForestClassifier(n_estimators=60,max_depth=10,min_samples_leaf=6,class_weight='balanced_subsample',random_state=42,n_jobs=-1)}
try:
 from xgboost import XGBClassifier
 candidates['XGBoost weighted']=XGBClassifier(n_estimators=70,max_depth=3,learning_rate=.04,subsample=.85,colsample_bytree=.85,scale_pos_weight=float((y==0).sum()/(y==1).sum()),eval_metric='logloss',random_state=42,n_jobs=4)
except Exception: pass
cvrows=[]; oof_by={}
for name,model in candidates.items():
 fold=[]; oof=np.zeros(len(tr))
 for a,b in cv.split(X,y):
  p=make_pipeline('classification',freq,clone(model),drop_first=name.startswith('Logistic'))
  p.fit(X.iloc[a],y.iloc[a]); prob=p.predict_proba(X.iloc[b])[:,1]; oof[b]=prob
  fold.append((precision_score(y.iloc[b],prob>=.5,zero_division=0),recall_score(y.iloc[b],prob>=.5,zero_division=0),f1_score(y.iloc[b],prob>=.5,zero_division=0),average_precision_score(y.iloc[b],prob),roc_auc_score(y.iloc[b],prob)))
 oof_by[name]=oof; arr=np.asarray(fold); cvrows.append((name,*arr.mean(axis=0),arr[:,3].std(ddof=1)))
# Fold-local SMOTE implemented after fold-specific preprocessing (never touches validation/test rows).
from sklearn.neighbors import NearestNeighbors
fold=[]; oof=np.zeros(len(tr))
for a,b in cv.split(X,y):
 p=make_pipeline('classification',freq,LogisticRegression(max_iter=2000),True)
 raw_a=p.named_steps['build_features'].transform(X.iloc[a]); raw_b=p.named_steps['build_features'].transform(X.iloc[b])
 za=p.named_steps['preprocess'].fit_transform(raw_a,y.iloc[a]); zb=p.named_steps['preprocess'].transform(raw_b); za=za.toarray() if hasattr(za,'toarray') else za; zb=zb.toarray() if hasattr(zb,'toarray') else zb
 ya=y.iloc[a].to_numpy(); pos=np.where(ya==1)[0]; neg=np.where(ya==0)[0]; rng=np.random.default_rng(42+len(fold)); need=max(0,len(neg)-len(pos))
 if need and len(pos)>1:
  nn=NearestNeighbors(n_neighbors=min(6,len(pos))).fit(za[pos]); neigh=nn.kneighbors(return_distance=False); synthetic=[]
  for _ in range(need):
   base_i=int(rng.integers(len(pos))); near=int(rng.choice(neigh[base_i][1:])) if neigh.shape[1]>1 else base_i; lam=rng.random(); synthetic.append(za[pos[base_i]]+lam*(za[pos[near]]-za[pos[base_i]]))
  zfit=np.vstack([za,np.asarray(synthetic)]); yfit=np.r_[ya,np.ones(len(synthetic),dtype=int)]
 else: zfit, yfit=za, ya
 p.named_steps['model'].fit(zfit,yfit); prob=p.named_steps['model'].predict_proba(zb)[:,1]; oof[b]=prob
 fold.append((precision_score(y.iloc[b],prob>=.5,zero_division=0),recall_score(y.iloc[b],prob>=.5,zero_division=0),f1_score(y.iloc[b],prob>=.5,zero_division=0),average_precision_score(y.iloc[b],prob),roc_auc_score(y.iloc[b],prob)))
a=np.asarray(fold); cvrows.append(('Logistic SMOTE (fold-local)',*a.mean(axis=0),a[:,3].std(ddof=1))); oof_by['Logistic SMOTE (fold-local)']=oof
best= max(cvrows,key=lambda z:z[4]); chosen=best[0]; model=candidates.get(chosen,LogisticRegression(max_iter=2000))
# threshold sweep based only on training OOF scores
probs=oof_by[chosen]; thresholds=np.round(np.arange(.05,.951,.01),2); sweep=[(float(t),cost(y,probs,t)) for t in thresholds]; threshold=min(sweep,key=lambda z:z[1])[0]
final=make_pipeline('classification',freq,clone(model),drop_first=chosen.startswith('Logistic')); final.fit(X,y); tp=final.predict_proba(Xt)[:,1];
joblib.dump(final,'models/cancel_pipeline.joblib',compress=3); Path('models/cancel_threshold.json').write_text(json.dumps({'threshold':threshold,'selection':'minimum OOF cost on training only','false_negative_cost_inr':120,'false_positive_cost_inr':15},indent=2))
# Metrics and confusion matrix
metrics=[]
for t in [0.5,threshold]:
 pr=(tp>=t).astype(int); cm=confusion_matrix(yt,pr); metrics.append((t,cm,precision_score(yt,pr,zero_division=0),recall_score(yt,pr,zero_division=0),f1_score(yt,pr,zero_division=0),cost(yt,tp,t)))
# Tree root impurity check and pruned tree rules
small=make_pipeline('classification',freq,DecisionTreeClassifier(random_state=42),False).fit(X,y)
rootp=small.named_steps['model'].tree_.value[0][0]; rootp=rootp/rootp.sum(); gini=1-float(np.sum(rootp**2)); assert abs(gini-small.named_steps['model'].tree_.impurity[0])<1e-9
pruned=make_pipeline('classification',freq,DecisionTreeClassifier(max_depth=4,min_samples_leaf=80,class_weight='balanced',random_state=42),False).fit(X,y)
# Selected-model SHAP global and local explanations are produced by partB_cancel_detail.py.
# fairness by city
cityrows=[]; chosen_pred=(tp>=threshold).astype(int)
for city,idx in te.groupby('city').groups.items():
 ii=np.array(list(idx)); yy=yt.iloc[ii].to_numpy(); pp=chosen_pred[ii];
 tpr=((pp==1)&(yy==1)).sum()/max(1,(yy==1).sum()); fpr=((pp==1)&(yy==0)).sum()/max(1,(yy==0).sum()); cityrows.append((city,float(pp.mean()),float(tpr),float(fpr),float(precision_score(yy,pp,zero_division=0)),int(yy.sum())))
sel=[r[1] for r in cityrows]; tprs=[r[2] for r in cityrows]
# Oversight bands use threshold and 0.5 threshold as a high-risk boundary
bands=[('Low',0,threshold,'No action'),('Medium',threshold,max(threshold,.5),'Proactive confirmation message'),('High',max(threshold,.5),1.000001,'Human support call')]
report=f'''# Part B Stage 2 — Cancellation risk\n\nPositive class: `cancelled=1`. Train counts: {y.value_counts().to_dict()}; test counts: {yt.value_counts().to_dict()}. Never-cancelled dummy accuracy **{(yt==0).mean():.4f}**; no-skill PR-AUC equals test positive rate **{yt.mean():.4f}**. Accuracy and ROC-AUC can look strong while missing most rare cancellations; PR-AUC focuses on positive-class retrieval and precision.\n\n## Leakage register and order-time availability\n\n| Column | Decision | Reason |\n|---|---|---|\n| `order_id` | Exclude | Direct identifier. |\n| `customer_id` | Exclude | Identifier; customer profile not used in the order-time feature set. |\n| `restaurant_id` | Transform | Raw ID replaced by training-only frequency feature. |\n| `order_ts` | Transform | Raw timestamp converted to hour/peak/cyclical features. |\n| `delivery_time_min` | Exclude | Realised delivery outcome, unavailable at order time. |\n| `cancelled` | Target only | Positive-class label. |\n| `refund_issued` | Exclude | Post-outcome field and direct leakage. |\n| `prep_time_min` | Keep under explicit assumption | Treated as restaurant-provided prep estimate available at order acceptance; exclude if it is realised elapsed time. |\n| `rider_load` | Keep | Current dispatch workload assumed known at prediction time. |\n\n## Candidate comparison (stratified 5-fold, seed 42)\n\n| Approach | Precision | Recall | F1 | PR-AUC | ROC-AUC | PR-AUC SD |\n|---|---:|---:|---:|---:|---:|---:|\n'''+''.join(f'| {r[0]} | {r[1]:.3f} | {r[2]:.3f} | {r[3]:.3f} | {r[4]:.3f} | {r[5]:.3f} | {r[6]:.3f} |\n' for r in cvrows)+f'''\nSelected by highest mean CV PR-AUC: **{chosen}**. The SMOTE implementation synthesises minority examples only after each fold-specific preprocessing fit; validation folds and test set remain untouched. The default dummy and PR-AUC baseline are intentionally not headline performance measures.\n\n## Cost threshold\n\nFalse negative cost INR 120; false positive cost INR 15. OOF threshold selected: **{threshold:.2f}**, cost **INR {min(sweep,key=lambda z:z[1])[1]:.1f}/1,000**.\n\n| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Cost INR/1,000 |\n|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n'''+''.join(f'| {t:.2f} | {cm[0,0]} | {cm[0,1]} | {cm[1,0]} | {cm[1,1]} | {p:.3f} | {r:.3f} | {f:.3f} | {c:.1f} |\n' for t,cm,p,r,f,c in metrics)+f'''\n\n## Tree diagnostics\n\nUnpruned tree train PR-AUC {average_precision_score(y,small.predict_proba(X)[:,1]):.3f}; test PR-AUC {average_precision_score(yt,small.predict_proba(Xt)[:,1]):.3f}. Pruned tree train PR-AUC {average_precision_score(y,pruned.predict_proba(X)[:,1]):.3f}; test PR-AUC {average_precision_score(yt,pruned.predict_proba(Xt)[:,1]):.3f}. Root Gini by hand = {gini:.8f}; library = {small.named_steps['model'].tree_.impurity[0]:.8f}.\n\n```text\n{export_text(pruned.named_steps['model'],feature_names=list(pruned.named_steps['preprocess'].get_feature_names_out()),max_depth=4)}\n```\n\n## Test metrics and fairness\n\n| City | Selection rate | TPR | FPR | Precision | Positive count |\n|---|---:|---:|---:|---:|---:|\n'''+''.join(f'| {c} | {s:.3f} | {t:.3f} | {f:.3f} | {p:.3f} | {n} |\n' for c,s,t,f,p,n in cityrows)+f'''\nDemographic parity difference={max(sel)-min(sel):.3f}; equal opportunity difference={max(tprs)-min(tprs):.3f}; selection ratio={min(sel)/max(sel) if max(sel)>0 else 0:.3f}. City positive counts are small, so rates are noisy. A mitigation is threshold calibration or monitoring by city; trade-off: group-specific thresholds add operational complexity and may reduce overall cost performance.\n\nThe saved threshold is derived from training OOF predictions only. The final pipeline is `models/cancel_pipeline.joblib`.\n'''
Path('reports/partB_cancel_risk.md').write_text(report)
print(f'Cancel selected={chosen}; threshold={threshold:.2f}; test PR-AUC={average_precision_score(yt,tp):.4f}; cost={cost(yt,tp,threshold):.1f}/1000; gini={gini:.5f}')
