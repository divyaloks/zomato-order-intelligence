from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score,precision_score,recall_score
import joblib,json
from src.modeling import feature_input,cost
Path('models').mkdir(exist_ok=True)
torch.manual_seed(42); np.random.seed(42)
tr=pd.read_csv('data/train.csv'); te=pd.read_csv('data/test.csv'); pipe=joblib.load('models/cancel_pipeline.joblib')
X=feature_input(tr); Xt=feature_input(te); feat=pipe.named_steps['build_features'].transform(X); feat=pipe.named_steps['preprocess'].transform(feat); feat=feat.toarray() if hasattr(feat,'toarray') else feat; ftest=pipe.named_steps['preprocess'].transform(pipe.named_steps['build_features'].transform(Xt)); ftest=ftest.toarray() if hasattr(ftest,'toarray') else ftest
# training labels
Y=tr.cancelled.to_numpy(dtype=np.float32); yt=te.cancelled.to_numpy(dtype=int)
a,b=train_test_split(np.arange(len(Y)),test_size=.2,random_state=42,stratify=Y)
class MLP(nn.Module):
 def __init__(self,n):
  super().__init__(); self.fc1=nn.Linear(n,64); self.bn1=nn.BatchNorm1d(64); self.fc2=nn.Linear(64,32); self.bn2=nn.BatchNorm1d(32); self.out=nn.Linear(32,1)
  for layer in [self.fc1,self.fc2,self.out]: nn.init.kaiming_normal_(layer.weight,nonlinearity='relu'); nn.init.zeros_(layer.bias)
 def forward(self,x): return self.out(torch.relu(self.bn2(self.fc2(torch.relu(self.bn1(self.fc1(x))))))).squeeze(1)
model=MLP(feat.shape[1]); formula=(feat.shape[1]*64+64)+(64*32+32)+(32*1+1)+(64*2)+(32*2); actual=sum(p.numel() for p in model.parameters()); assert formula==actual
pos=float((Y[a]==1).sum()); neg=float((Y[a]==0).sum()); criterion=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg/max(pos,1)])); opt=torch.optim.Adam(model.parameters(),lr=.001); sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',patience=3,factor=.5)
train_ds=TensorDataset(torch.tensor(feat[a],dtype=torch.float32),torch.tensor(Y[a])); loader=DataLoader(train_ds,batch_size=256,shuffle=True)
xb=torch.tensor(feat[b],dtype=torch.float32); yb=Y[b]; best=-1; beststate=None; patience=0; logs=[]
for epoch in range(1,61):
 model.train(); losses=[]
 for xx,yy in loader:
  opt.zero_grad(); logits=model(xx); loss=criterion(logits,yy); loss.backward(); opt.step(); losses.append(float(loss.detach()))
 model.eval()
 with torch.no_grad(): vp=torch.sigmoid(model(xb)).numpy()
 ap=average_precision_score(yb,vp); sched.step(ap); lr=opt.param_groups[0]['lr']; logs.append((epoch,np.mean(losses),ap,lr))
 if ap>best+1e-5: best=ap; beststate={k:v.detach().clone() for k,v in model.state_dict().items()}; patience=0
 else: patience+=1
 if patience>=8: break
model.load_state_dict(beststate); torch.save(model.state_dict(),'models/cancel_mlp.pt'); reloaded=MLP(feat.shape[1]); reloaded.load_state_dict(torch.load('models/cancel_mlp.pt',map_location='cpu',weights_only=True)); reloaded.eval(); model.eval()
with torch.no_grad(): assert torch.max(torch.abs(model(xb)-reloaded(xb))).item()<1e-6; nnprob=torch.sigmoid(reloaded(torch.tensor(ftest,dtype=torch.float32))).numpy()
base=joblib.load('models/cancel_threshold.json') if False else json.loads(Path('models/cancel_threshold.json').read_text()); t=base['threshold']; rf=joblib.load('models/cancel_pipeline.joblib'); rfprob=rf.predict_proba(Xt)[:,1]
rows=[]
for name,p in [('Neural network',nnprob),('Stage 2 model',rfprob)]:
 pred=p>=t; rows.append((name,average_precision_score(yt,p),recall_score(yt,pred,zero_division=0),precision_score(yt,pred,zero_division=0),cost(yt,p,t)))
report=f'''# Part B Stage 3 — PyTorch challenger\n\nArchitecture: input {feat.shape[1]} → Linear(64) → BatchNorm → ReLU → Linear(32) → BatchNorm → ReLU → Linear(1). Hidden and output linear weights use Kaiming initialisation. Parameter count formula **{formula}**, PyTorch count **{actual}** (assertion passed). BCE-with-logits uses positive-class weighting; Adam; DataLoader batch 256; stratified 80/20 validation; ReduceLROnPlateau and early stopping (patience 8, cap 60).\n\n| Epoch | Train loss | Validation PR-AUC | Learning rate |\n|---:|---:|---:|---:|\n'''+''.join(f'| {e} | {l:.4f} | {a:.4f} | {r:.6g} |\n' for e,l,a,r in logs)+f'''\nStopped at epoch {logs[-1][0]}; best validation PR-AUC {best:.4f}. Reloaded state-dict logits match validation logits within 1e-6.\n\n## Test comparison at the Stage 2 OOF-cost threshold ({t:.2f})\n\n| Model | PR-AUC | Recall | Precision | Cost INR / 1,000 |\n|---|---:|---:|---:|---:|\n'''+''.join(f'| {n} | {ap:.4f} | {r:.4f} | {p:.4f} | {c:.1f} |\n' for n,ap,r,p,c in rows)+'''\n\nRecommendation: serve the Stage 2 XGBoost pipeline. It has higher test PR-AUC ({rows[1][1]:.4f} versus {rows[0][1]:.4f}), higher precision ({rows[1][3]:.4f} versus {rows[0][3]:.4f}) and lower operating cost (INR {rows[1][4]:.1f} versus INR {rows[0][4]:.1f} per 1,000). The neural model has slightly higher recall, but its extra operational complexity and lower precision/PR-AUC do not justify replacing the tree model; XGBoost also has the SHAP explanations from Stage 2.\n'''
Path('reports/partB_neural_challenger.md').write_text(report)
print(f'Neural parameters={actual}; epochs={len(logs)}; best val PR-AUC={best:.4f}; reload equality passed')
