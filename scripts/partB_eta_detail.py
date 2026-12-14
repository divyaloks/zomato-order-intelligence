from pathlib import Path
import numpy as np,pandas as pd,joblib,hashlib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression,Lasso,Ridge,ElasticNet
from sklearn.metrics import r2_score
from src.modeling import make_pipeline,feature_input,rmse
tr=pd.read_csv('data/train.csv'); te=pd.read_csv('data/test.csv'); X=feature_input(tr); y=tr.delivery_time_min; Xt=feature_input(te); freq=tr.restaurant_id.value_counts().to_dict(); Xa,Xv,ya,yv=train_test_split(X,y,test_size=.2,random_state=42)
# Linear coefficients and selected Lasso sparsity
lin=make_pipeline('regression',freq,LinearRegression(),True).fit(X,y); names=lin.named_steps['preprocess'].get_feature_names_out(); coefs=lin.named_steps['model'].coef_; top=np.argsort(np.abs(coefs))[-3:][::-1]
lasso=joblib.load('models/eta_pipeline.joblib'); lasso_coef=lasso.named_steps['model'].coef_; zero=int((lasso_coef==0).sum()); lnames=lasso.named_steps['preprocess'].get_feature_names_out(); zero_names=[str(lnames[i]) for i in np.where(lasso_coef==0)[0]]
# Random forest OOB on same 80/20 ETA validation split
rf=make_pipeline('regression',freq,RandomForestRegressor(n_estimators=50,max_depth=12,min_samples_leaf=5,oob_score=True,bootstrap=True,random_state=42,n_jobs=1),False).fit(Xa,ya)
rf_val=rf.predict(Xv); oob=float(rf.named_steps['model'].oob_score_); valr=rmse(yv,rf_val); valr2=r2_score(yv,rf_val); test_r2=r2_score(te.delivery_time_min,rf.predict(Xt))
imp=rf.named_steps['model'].feature_importances_; fn=rf.named_steps['preprocess'].get_feature_names_out(); impurity=sorted(zip(fn,imp),key=lambda z:z[1],reverse=True)[:5]
# Permutation importance uses a deterministic 600-row validation-only sample to bound compute.
pi=np.random.default_rng(42).choice(len(Xv),size=min(600,len(Xv)),replace=False)
perm=permutation_importance(rf,Xv.iloc[pi],yv.iloc[pi],n_repeats=2,random_state=42,scoring='neg_root_mean_squared_error',n_jobs=1); ptop=sorted(zip(fn,perm.importances_mean),key=lambda z:z[1],reverse=True)[:5]
# XGBoost early stopping uses the same fixed ETA validation split, never CV.
try:
 from xgboost import XGBRegressor
 prep=make_pipeline('regression',freq,LinearRegression(),False); prep.fit(Xa,ya)
 za=prep.named_steps['preprocess'].transform(prep.named_steps['build_features'].transform(Xa)); zv=prep.named_steps['preprocess'].transform(prep.named_steps['build_features'].transform(Xv)); za=za.toarray() if hasattr(za,'toarray') else za; zv=zv.toarray() if hasattr(zv,'toarray') else zv
 xgb=XGBRegressor(n_estimators=300,max_depth=4,learning_rate=.04,subsample=.85,colsample_bytree=.85,reg_lambda=2,early_stopping_rounds=15,eval_metric='rmse',random_state=42,n_jobs=2)
 xgb.fit(za,ya,eval_set=[(zv,yv)],verbose=False); best_iter=int(xgb.best_iteration); xgb_val=rmse(yv,xgb.predict(zv)); xgb_note=f'XGBoost early stopping best iteration {best_iter}; validation RMSE {xgb_val:.3f}.'
except Exception as e: xgb_note=f'XGBoost early-stopping run unavailable: {type(e).__name__}: {e}.'
report='''\n\n## Additional Stage 1 diagnostics\n\n### Linear coefficients and Lasso sparsity\n\nTop linear regression coefficients by absolute value (one-hot effects are differences from the dropped baseline category):\n\n| Feature | Coefficient (minutes) | Interpretation |\n|---|---:|---|\n'''
for i in top:
 feature=str(names[i]); coef=float(coefs[i])
 if 'distance_km' in feature: meaning=f'{coef:+.2f} minutes per additional kilometre, holding other features constant.'
 elif 'weather_heavy_rain' in feature: meaning=f'{coef:+.2f} minutes versus the dropped clear-weather baseline.'
 elif 'weather_rain' in feature: meaning=f'{coef:+.2f} minutes versus the dropped clear-weather baseline.'
 else: meaning='Change relative to the model reference/one-unit increase, holding other features constant.'
 report+='| %s | %.4f | %s |\n'%(feature,coef,meaning)
report+=f'\nChosen Lasso sets **{zero}** coefficients exactly to zero. Zeroed feature names: '+', '.join(zero_names[:30])+(' …' if len(zero_names)>30 else '')+'. Lasso can drive coefficients exactly to zero through its L1 penalty; Ridge shrinks coefficients continuously but generally does not set them exactly to zero.\n\n### Regularisation grid results\n\nThe exhaustive logarithmic alpha grid was `[0.001, 0.00518, 0.02683, 0.13895, 0.71969, 3.7276, 19.307, 100]` (ElasticNet additionally tested l1_ratio 0.2, 0.5, 0.8). Chosen values are in the validation comparison table above.\n\n### Random forest OOB and validation\n\n| OOB R-squared | ETA validation R-squared | ETA validation RMSE | Test R-squared (reporting only) |\n|---:|---:|---:|---:|\n| %.4f | %.4f | %.3f | %.4f |\n\nImpurity importance top five:\n\n| Feature | Importance |\n|---|---:|\n'''%(oob,valr2,valr,test_r2)
for n,v in impurity: report+='| %s | %.5f |\n'%(n,v)
report+='\nPermutation importance top five (RMSE increase; deterministic 600-row ETA-validation subsample):\n\n| Feature | Importance |\n|---|---:|\n'
for n,v in ptop: report+='| %s | %.5f |\n'%(n,v)
report+='\nImpurity importance measures split-level reduction accumulated by the forest; permutation importance measures validation-score degradation when a feature is shuffled, so correlated features and feature interactions can make the rankings differ.\n\n'+xgb_note+'\n'
Path('reports/partB_eta_model.md').write_text(Path('reports/partB_eta_model.md').read_text()+report)
print(f'ETA supplement: Lasso zero coefficients={zero}; RF OOB R2={oob:.3f}; val R2={valr2:.3f}; {xgb_note}; pipeline size={Path("models/eta_pipeline.joblib").stat().st_size}')
