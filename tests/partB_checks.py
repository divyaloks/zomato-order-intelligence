"""Fast assertions for the Part B trained artifacts; run from repository root."""
from pathlib import Path
import hashlib, json, os
import numpy as np
import pandas as pd
import joblib
from src.modeling import feature_input

root=Path(__file__).resolve().parents[1]
train=pd.read_csv(root/"data/train.csv")
test=pd.read_csv(root/"data/test.csv")
log=pd.read_csv(root/"experiments/experiment_log.csv")
required=["run_id","model","data_version","params_json","cv_rmse_mean","cv_rmse_std","val_rmse","test_rmse","test_mae","test_r2","notes"]
assert log.columns.tolist()==required
assert len(log)>=12 and int((log.run_id=="FINAL").sum())==1
assert log.data_version.nunique()==1
assert log.data_version.iloc[0]==hashlib.sha256((root/"data/train.csv").read_bytes()).hexdigest()
assert log.loc[log.run_id!="FINAL",["test_rmse","test_mae","test_r2"]].isna().all().all()
assert log[["cv_rmse_mean","cv_rmse_std","val_rmse"]].notna().all().all()

eta=joblib.load(root/"models/eta_pipeline.joblib")
cancel=joblib.load(root/"models/cancel_pipeline.joblib")
assert list(eta.named_steps)[0]=="build_features"
assert list(cancel.named_steps)[0]=="build_features"
assert os.path.getsize(root/"models/eta_pipeline.joblib")<25*1024*1024
assert os.path.getsize(root/"models/cancel_pipeline.joblib")<25*1024*1024
X=feature_input(test.iloc[:5])
assert np.isfinite(eta.predict(X)).all()
assert np.isfinite(cancel.predict_proba(X)[:,1]).all()
threshold=json.loads((root/"models/cancel_threshold.json").read_text())["threshold"]
assert 0.05<=threshold<=0.95
assert (train.cancelled.isin([0,1])).all() and (test.cancelled.isin([0,1])).all()
for name in ["partB_eta_model.md","partB_cancel_risk.md","partB_neural_challenger.md"]:
    assert (root/"reports"/name).is_file()
assert (root/"models/cancel_mlp.pt").is_file()
print("Part B checks PASS: experiment log, training hash, pipeline order, five-row predictions, threshold and model artifacts.")
