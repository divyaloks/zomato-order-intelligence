"""Release gates for data, model quality and output validity."""
import argparse, joblib, numpy as np, pandas as pd
from sklearn.metrics import mean_squared_error, average_precision_score
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def evaluate(data_path=None, force_constant=False):
    tr=pd.read_csv(data_path or ROOT/'data/train.csv'); te=pd.read_csv(ROOT/'data/test.csv')
    if force_constant:
        tr['items']=1  # deliberate fault: collapse a model input to one value
    eta=joblib.load(ROOT/'models/eta_pipeline.joblib'); cancel=joblib.load(ROOT/'models/cancel_pipeline.joblib')
    reasons=[]; checks=[]
    def add(name,ok,detail): checks.append((name,bool(ok),detail));
    xt=cancel.named_steps['build_features'].transform(tr)
    transformed=cancel.named_steps['preprocess'].transform(xt)
    if hasattr(transformed, 'toarray'):
        transformed=transformed.toarray()
    nfeat=transformed.shape[1]
    constant=int(np.sum(np.nanstd(transformed,axis=0)<1e-10))
    minority=float(min(tr.cancelled.mean(),1-tr.cancelled.mean()))
    add('no missing after fitted imputation',np.isfinite(transformed).all(),f'finite={bool(np.isfinite(transformed).all())}')
    add('exact expected feature count',nfeat==len(cancel.named_steps['preprocess'].get_feature_names_out()),f'actual={nfeat}, expected={len(cancel.named_steps["preprocess"].get_feature_names_out())}')
    add('binary cancelled target',set(tr.cancelled.dropna().unique()).issubset({0,1}),f'labels={sorted(tr.cancelled.dropna().unique().tolist())}')
    add('no constant feature',constant==0,f'constant_features={constant}')
    add('minority share at least 5 percent',minority>=0.05,f'minority_share={minority:.5f}')
    y=te.cancelled.astype(int); X=te
    eta_pred=eta.predict(X); eta_rmse=float(np.sqrt(mean_squared_error(te.delivery_time_min,eta_pred)))
    baseline=float(np.sqrt(mean_squared_error(te.delivery_time_min,np.repeat(tr.delivery_time_min.mean(),len(te)))))
    eta_improvement=1-eta_rmse/baseline
    prob=cancel.predict_proba(X)[:,1]; pr=float(average_precision_score(y,prob)); rate=float(y.mean())
    add('ETA RMSE at least 30 percent below baseline',eta_improvement>=0.30,f'rmse={eta_rmse:.4f}, baseline={baseline:.4f}, improvement={eta_improvement:.4%}')
    add('cancel PR-AUC at least twice positive rate',pr>=2*rate,f'PR-AUC={pr:.5f}, 2x_rate={2*rate:.5f}')
    add('predicted probabilities contain no NaN',np.isfinite(prob).all(),f'finite={bool(np.isfinite(prob).all())}')
    threshold=float(__import__('json').loads((ROOT/'models/cancel_threshold.json').read_text())['threshold'])
    labels=(prob>=threshold).astype(int)
    add('cancel labels only 0 or 1',set(np.unique(labels)).issubset({0,1}),f'labels={sorted(np.unique(labels).tolist())}')
    add('ETA predictions all positive',(eta_pred>0).all(),f'min_eta={float(np.min(eta_pred)):.4f}')
    return checks
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--force-constant',action='store_true'); ap.add_argument('--data'); args=ap.parse_args()
    rows=evaluate(args.data,args.force_constant); failed=False
    for n,ok,d in rows:
        print(f"{'PASS' if ok else 'FAIL'} | {n} | {d}")
        failed |= not ok
    print(f"Release gates: {'FAILED' if failed else 'PASSED'} ({sum(ok for _,ok,_ in rows)}/{len(rows)} checks)")
    raise SystemExit(1 if failed else 0)
