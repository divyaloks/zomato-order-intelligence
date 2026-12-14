from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (roc_auc_score, confusion_matrix, precision_score,
                             recall_score, f1_score, average_precision_score)
from src.modeling import make_pipeline, feature_input

tr=pd.read_csv('data/train.csv').reset_index(drop=True)
te=pd.read_csv('data/test.csv').reset_index(drop=True)
y=tr.cancelled.astype(int); yt=te.cancelled.astype(int)
X=feature_input(tr); Xt=feature_input(te)
freq=tr.restaurant_id.value_counts().to_dict()

# Deliberately leaky diagnostic: both post-outcome columns are included together.
leaky_cols=['delivery_time_min','refund_issued']
leaky=Pipeline([('impute',SimpleImputer(strategy='median')),
                ('scale',StandardScaler()),('lr',LogisticRegression(max_iter=2000))])
leaky.fit(tr[leaky_cols],y)
leaky_auc=roc_auc_score(yt,leaky.predict_proba(te[leaky_cols])[:,1])

logistic_rows=[]; example_rows=[]
for label,clf in [('Default',LogisticRegression(max_iter=2000)),
                 ('Class weighted',LogisticRegression(max_iter=2000,class_weight='balanced'))]:
    pipe=make_pipeline('classification',freq,clf,True).fit(X,y)
    prob=pipe.predict_proba(Xt)[:,1]; pred=(prob>=.5).astype(int)
    tn,fp,fn,tp=confusion_matrix(yt,pred,labels=[0,1]).ravel()
    p=tp/max(1,tp+fp); r=tp/max(1,tp+fn); f=2*p*r/max(1e-12,p+r)
    assert abs(p-precision_score(yt,pred,zero_division=0))<1e-12
    assert abs(r-recall_score(yt,pred,zero_division=0))<1e-12
    assert abs(f-f1_score(yt,pred,zero_division=0))<1e-12
    logistic_rows.append((label,tn,fp,fn,tp,p,r,f))
    if label=='Default':
        example_rows=[(int(te.order_id.iloc[i]),int(pred[i]),float(prob[i])) for i in range(5)]

# The best Stage 2 model is XGBoost in the executed CV comparison.
pipe=joblib.load('models/cancel_pipeline.joblib')
model=pipe.named_steps['model']
assert model.__class__.__name__.startswith('XGB'), 'SHAP stage expects selected XGBoost model'
Z=pipe.named_steps['preprocess'].transform(pipe.named_steps['build_features'].transform(Xt))
Z=Z.toarray() if hasattr(Z,'toarray') else Z
import shap
explainer=shap.TreeExplainer(model)
sv=explainer(Z)
values=np.asarray(sv.values)
if values.ndim==3: values=values[:,:,1]
base_values=np.asarray(sv.base_values)
if base_values.ndim==2: base_values=base_values[:,-1]
base_values=base_values.reshape(-1)
raw=model.predict(Z,output_margin=True)
assert np.max(np.abs(base_values+values.sum(axis=1)-raw))<1e-4
feature_names=pipe.named_steps['preprocess'].get_feature_names_out()
global_importance=np.mean(np.abs(values),axis=0)
top=np.argsort(global_importance)[-5:][::-1]
prob=pipe.predict_proba(Xt)[:,1]
ids=[int(np.argmax(prob)),int(np.argsort(prob)[len(prob)//2]),int(np.argmin(prob))]
labels=['highest-risk','median-risk','lowest-risk']
individual=[]
for label,i in zip(labels,ids):
    ix=np.argsort(np.abs(values[i]))[-3:][::-1]
    contributions=[(str(feature_names[j]),float(values[i,j])) for j in ix]
    individual.append((label,int(te.order_id.iloc[i]),float(base_values[i]),float(raw[i]),
                       float(prob[i]),contributions))

p=Path('reports/partB_cancel_risk.md')
report='''

## Leakage demonstration and logistic regression (executed diagnostics)

A deliberately leaky logistic regression using both `delivery_time_min` and `refund_issued` achieved test ROC-AUC **%.4f**. These fields are unavailable at order time: delivery time is the realised outcome and refund status is recorded after the outcome. Both are excluded from the production feature set.

| Logistic model | TN | FP | FN | TP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
'''%leaky_auc
for row in logistic_rows:
    report+='| %s | %d | %d | %d | %d | %.3f | %.3f | %.3f |\n'%row
report+='\nFive default-logistic test examples (hard class at 0.5 versus predicted probability): `'+str(example_rows)+'`. Hand-computed precision, recall and F1 were asserted equal to scikit-learn values for both models.\n'
report+='''

## XGBoost SHAP explanations

The selected model is the XGBoost weighted classifier. TreeExplainer values are computed across the full test set for global importance and on the three risk-ranked orders below for local explanations. Additivity is checked against the XGBoost raw log-odds margin (`predict(output_margin=True)`), not probability; the maximum absolute reconstruction error is %.3g.

| Feature | Mean absolute SHAP value |
|---|---:|
'''%float(np.max(np.abs(base_values+values.sum(axis=1)-raw)))
for j in top:
    report+='| %s | %.6f |\n'%(feature_names[j],global_importance[j])
report+='''

| Test order | Base value | Raw margin | Probability | Top three signed contributions |
|---|---:|---:|---:|---|
'''
for label,oid,bv,margin,pr,contrib in individual:
    cs='; '.join(f'{n} {v:+.4f}' for n,v in contrib)
    report+='| %s (#%d) | %.5f | %.5f | %.4f | %s |\n'%(label,oid,bv,margin,pr,cs)
report+='''

Operations interpretation: the highest-risk order is the strongest candidate for proactive confirmation; the median-risk order should be evaluated against the saved cost threshold; the lowest-risk order does not warrant intervention on model score alone. SHAP describes model associations, not causal effects.
'''
p.write_text(p.read_text()+report)
print(f'Leakage ROC-AUC={leaky_auc:.4f}; logistic metric hand-checks passed; SHAP global and local additivity checks passed; max error={np.max(np.abs(base_values+values.sum(axis=1)-raw)):.2e}')
