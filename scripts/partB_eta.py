from pathlib import Path
import json, hashlib, itertools
import numpy as np, pandas as pd
from sklearn.model_selection import KFold, cross_val_score, train_test_split, RandomizedSearchCV, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error,r2_score
from src.modeling import make_pipeline,feature_input,rmse
Path('models').mkdir(exist_ok=True); Path('reports').mkdir(exist_ok=True)
tr=pd.read_csv('data/train.csv'); te=pd.read_csv('data/test.csv')
X=feature_input(tr); Xt=feature_input(te); y=tr.delivery_time_min; yt=te.delivery_time_min
freq=tr.restaurant_id.value_counts().to_dict(); cv=KFold(5,shuffle=True,random_state=42)
# Bound the expensive KNN CV sweep to a deterministic 3,000-row training-only sample; all final fits use the full training set.
cv_idx=np.random.default_rng(42).choice(len(X),size=min(3000,len(X)),replace=False); Xcv=X.iloc[cv_idx].reset_index(drop=True); ycv=y.iloc[cv_idx].reset_index(drop=True)
base=float(np.sqrt(np.mean((yt-y.mean())**2)))
# Cross-validated KNN sweep and regularised linear models
knn=[]
for k in range(3,32,2):
 p=make_pipeline('regression',freq,KNeighborsRegressor(n_neighbors=k),drop_first=True)
 s=-cross_val_score(p,Xcv,ycv,cv=cv,scoring='neg_root_mean_squared_error',n_jobs=1)
 knn.append((k,s.mean(),s.std()))
# Holdout split fixed for model validation
Xa,Xv,ya,yv=train_test_split(X,y,test_size=.2,random_state=42)
configs=[]
grid_results=[]
for model_name,model in [('Ridge',Ridge()),('Lasso',Lasso(max_iter=5000)),('ElasticNet',ElasticNet(max_iter=5000))]:
 p=make_pipeline('regression',freq,model,drop_first=True)
 grid={'model__alpha':np.logspace(-3,2,8)}
 if model_name=='ElasticNet': grid['model__l1_ratio']=[.2,.5,.8]
 gs=GridSearchCV(p,grid,cv=3,scoring='neg_root_mean_squared_error',n_jobs=1).fit(Xcv,ycv)
 for gi,gparams in enumerate(gs.cv_results_['params']): grid_results.append((model_name,gparams,float(-gs.cv_results_['mean_test_score'][gi]),float(gs.cv_results_['std_test_score'][gi])))
 configs.append((model_name,gs.best_estimator_,float(-gs.best_score_),float(gs.cv_results_['std_test_score'][gs.best_index_]),gs.best_params_))
# Randomized search >=20 configs (random forest)
p=make_pipeline('regression',freq,ExtraTreesRegressor(random_state=42,n_jobs=1),drop_first=False)
rs=RandomizedSearchCV(p,{'model__n_estimators':[40,60,80],'model__max_depth':[8,12,16,None],'model__min_samples_leaf':[2,4,8]},n_iter=20,cv=3,scoring='neg_root_mean_squared_error',random_state=42,n_jobs=1).fit(Xcv,ycv)
configs.append(('ExtraTrees',rs.best_estimator_,float(-rs.best_score_),float(rs.cv_results_['std_test_score'][rs.best_index_]),rs.best_params_))
# Validation holdout selects model; use refit best candidate on full train
val=[]
for name,estimator,cvscore,cvstd,params in configs:
 est=__import__('sklearn.base',fromlist=['clone']).clone(estimator)
 est.fit(Xa,ya); vp=est.predict(Xv); val.append((name,rmse(yv,vp),cvscore,cvstd,params,estimator))
chosen=sorted(val,key=lambda z:z[1])[0]
name=chosen[0]
final=__import__('sklearn.base',fromlist=['clone']).clone(chosen[5])
final.fit(X,y); pred=final.predict(Xt); test_rmse=rmse(yt,pred); test_mae=float(mean_absolute_error(yt,pred)); test_r2=float(r2_score(yt,pred))
import joblib
joblib.dump(final,'models/eta_pipeline.joblib',compress=3)
# Linear design rank diagnostic
lin=make_pipeline('regression',freq,LinearRegression(),True).fit(X,y); Z=lin.named_steps['preprocess'].transform(lin.named_steps['build_features'].transform(X)); Z=Z.toarray() if hasattr(Z,'toarray') else Z
rank=int(np.linalg.matrix_rank(np.column_stack([np.ones(len(Z)),Z])))
# residual analysis
res=yt.to_numpy()-pred; seg=[]
te2=te.copy(); te2['pred']=pred; te2['residual']=res
for city,g in te2.groupby('city'): seg.append((city,rmse(g.delivery_time_min,g.pred),float(g.residual.std(ddof=1))))
te2['dist_band']=pd.cut(te2.distance_km,[-np.inf,3,7,np.inf],labels=['short','medium','long'])
for band,g in te2.groupby('dist_band',observed=False):
 if len(g): seg.append((str(band),rmse(g.delivery_time_min,g.pred),float(g.residual.std(ddof=1))))
g=te2[te2.distance_km.isna()]; seg.append(('distance missing',rmse(g.delivery_time_min,g.pred) if len(g) else float('nan'),float(g.residual.std(ddof=1)) if len(g)>1 else float('nan')))
sha=hashlib.sha256(Path('data/train.csv').read_bytes()).hexdigest()
# Required experiment log schema; only FINAL has test metrics.
cols=['run_id','model','data_version','params_json','cv_rmse_mean','cv_rmse_std','val_rmse','test_rmse','test_mae','test_r2','notes']; rows=[]
for k,m,s in knn:
 kp=make_pipeline('regression',freq,KNeighborsRegressor(n_neighbors=k),drop_first=True).fit(Xa,ya)
 kv=rmse(yv,kp.predict(Xv))
 rows.append([f'KNN_{k}','KNN',sha,json.dumps({'k':k}),m,s,kv,'','','','5-fold CV plus fixed ETA validation split'])
for n,v,c,cs,p0,_ in val: rows.append([n,n,sha,json.dumps(p0),c,cs,v,'','','','validation split selection'])
rows.append(['FINAL',name,sha,json.dumps(chosen[4]),chosen[2],chosen[3],chosen[1],test_rmse,test_mae,test_r2,'single final test evaluation'])
pd.DataFrame(rows,columns=cols).to_csv('experiments/experiment_log.csv',index=False)
report=f'''# Part B Stage 1 — ETA regression\n\n## Framing\nTarget: `delivery_time_min`; regression; primary metric RMSE in minutes. Baseline predicts training mean **{y.mean():.3f}** for every order. Test baseline RMSE **{base:.3f}**. Required 30% reduction target: **{base*.7:.3f}**. Chosen {name} test RMSE **{test_rmse:.3f}** (reduction {(1-test_rmse/base)*100:.1f}%; criterion {'met' if test_rmse<=base*.7 else 'not met'}). Test was used only for final reporting.\n\n## Feature engineering and leakage\n`build_features` is the first saved pipeline step and stores training-only restaurant frequency counts. Restaurant attributes are left-joined; hour, peak, cyclic hour, rain interaction and distance band are engineered. Numeric imputation/scaling and categorical imputation/one-hot fitting occur inside the pipeline. `prep_time_min` and `rider_load` are retained as operationally available at order acceptance; if actual production availability differs, remove and retrain.\n\n| Column | Decision / reason |\n|---|---|\n'''+''.join(f'| {k} | {v} |\n' for k,v in {'order_id':'Direct identifier','customer_id':'Customer key; no profile join in order-time model','restaurant_id':'Raw ID replaced with training frequency','order_ts':'Raw timestamp transformed to hour features','delivery_time_min':'Target','cancelled':'Outcome label','refund_issued':'Post-outcome leakage'}.items())+ '| prep_time_min | Kept: assume the field is a restaurant-provided preparation-time estimate available when ETA is displayed; if it is actual elapsed preparation time, remove it and retrain. |\n| rider_load | Kept: current assigned rider workload is assumed available to dispatch at prediction time. |\n'+f'''\n## Candidate validation\n\nETA validation split is 80/20 of training data with seed 42. CV KNN RMSE (five-fold CV on a deterministic 3,000-row training-only sample to bound compute; no test rows):\n\n| k | mean RMSE | SD |\n|---:|---:|---:|\n'''+''.join(f'| {k} | {m:.3f} | {s:.3f} |\n' for k,m,s in knn)+'''\nValidation model comparison:\n\n| Model | CV RMSE | CV SD | Validation RMSE | Parameters |\n|---|---:|---:|---:|---|\n'''+''.join(f'| {n} | {c:.3f} | {cs:.3f} | {v:.3f} | `{p0}` |\n' for n,v,c,cs,p0,_ in val)+f'''\nRegularisation grid (three-fold CV on the training-only sample):\n\n| Family | Parameters | Mean CV RMSE | CV SD |\n|---|---|---:|---:|\n'''+''.join(f'| {fam} | `{pa}` | {mean:.3f} | {sd:.3f} |\n' for fam,pa,mean,sd in grid_results)+f'''\nLinear design rank = **{rank}** for {Z.shape[1]+1} columns including intercept. Experiment log contains {len(rows)} rows and SHA-256 {sha}; only FINAL contains test metrics.\n\n## Final test and residual analysis\n\nRMSE **{test_rmse:.3f} min**, MAE **{test_mae:.3f} min**, R² **{test_r2:.4f}**. Residual mean {res.mean():.3f}, SD {res.std(ddof=1):.3f}. Typical absolute error is represented by MAE, not a guarantee for each order. The distance-band RMSE pattern is {', '.join(f'{a}={b:.2f}' for a,b,c in seg if a in ['short','medium','long'])}; the model's error widens with distance in this run. The `distance missing` segment is least reliable (RMSE {next((b for a,b,c in seg if a=='distance missing'),float('nan')):.2f} minutes); missing-distance inputs should trigger a wider ETA range or an operational fallback.\n\n| Segment | RMSE | Residual SD |\n|---|---:|---:|\n'''+''.join(f'| {a} | {b:.3f} | {c:.3f} |\n' for a,b,c in seg)+f'''\nThe model's saved size is {Path('models/eta_pipeline.joblib').stat().st_size/1024:.2f} KB; SHA-256 `{hashlib.sha256(Path('models/eta_pipeline.joblib').read_bytes()).hexdigest()}`. Never load a model artifact from an untrusted source. Limitations: synthetic data cannot represent real traffic or restaurant operations; errors may vary across city and distance segments, so ETA should be shown as an estimate/range rather than a promise.\n'''
Path('reports/partB_eta_model.md').write_text(report)
print(f'ETA selected={name}; baseline RMSE={base:.3f}; test RMSE={test_rmse:.3f}; MAE={test_mae:.3f}; R2={test_r2:.3f}; rank={rank}/{Z.shape[1]+1}')
