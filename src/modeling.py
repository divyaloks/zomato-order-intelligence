import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, average_precision_score, roc_auc_score, precision_recall_curve
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold, cross_val_score, RandomizedSearchCV
from sklearn.base import clone
from src.features import build_features, NUMERIC_FEATURES, CATEGORICAL_FEATURES
import json, hashlib

def make_pipeline(task, freq_counts, model=None, drop_first=False):
    num=Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())])
    cat=Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(drop='first' if drop_first else None,handle_unknown='ignore'))])
    prep=ColumnTransformer([('num',num,NUMERIC_FEATURES),('cat',cat,CATEGORICAL_FEATURES)],remainder='drop')
    if model is None:
        model=RandomForestRegressor(n_estimators=180,max_depth=18,min_samples_leaf=3,random_state=42,n_jobs=-1) if task=='regression' else RandomForestClassifier(n_estimators=250,max_depth=12,min_samples_leaf=4,class_weight='balanced_subsample',random_state=42,n_jobs=-1)
    return Pipeline([('build_features',FunctionTransformer(build_features,kw_args={'freq_counts':freq_counts},validate=False)),('preprocess',prep),('model',model)])

def feature_input(df):
    cols=['restaurant_id','order_ts','city','items','order_value_inr','distance_km','prep_time_min','rider_load','weather','payment_mode','promo_used']
    return df[cols].copy()

def rmse(y,p): return float(np.sqrt(mean_squared_error(y,p)))
def cost(y,p,t):
    pred=(np.asarray(p)>=t).astype(int); y=np.asarray(y)
    fn=((y==1)&(pred==0)).sum(); fp=((y==0)&(pred==1)).sum()
    return float((120*fn+15*fp)/len(y)*1000)
