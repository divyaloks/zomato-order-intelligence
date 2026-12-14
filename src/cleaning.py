import numpy as np
import pandas as pd

MISSING_COLS = ['distance_km', 'prep_time_min', 'rider_load', 'weather']

def clean_orders(df: pd.DataFrame, audit_path='reports/partA_data_audit.md') -> pd.DataFrame:
    rows=[]
    def log(step, frame):
        rows.append({'Step':step,'Rows':len(frame),'Missing cells (distance/prep/load/weather)':int(frame[MISSING_COLS].isna().sum().sum())})
    x=df.copy(); log('Raw',x)
    x=x.drop_duplicates(keep='first').copy(); log('1. Remove exact duplicates',x)
    for c in x.select_dtypes(include='object').columns:
        x[c]=x[c].str.strip()
    x['city']=x['city'].str.title().replace({'Bangalore':'Bengaluru'})
    x['weather']=x['weather'].replace('NA',np.nan)
    log('2. Standardise strings and missing weather',x)
    x['order_value_inr']=(x['order_value_inr'].astype(str).str.replace(r'[^0-9.\-]','',regex=True).replace('',np.nan).astype(float))
    ts=x['order_ts'].astype(str)
    year_first=ts.str.match(r'^\d{4}-\d{2}-\d{2} ')
    parsed=pd.Series(pd.NaT,index=x.index,dtype='datetime64[ns]')
    parsed.loc[year_first]=pd.to_datetime(ts.loc[year_first],format='%Y-%m-%d %H:%M',errors='coerce')
    parsed.loc[~year_first]=pd.to_datetime(ts.loc[~year_first],format='%d/%m/%Y %H:%M',errors='coerce')
    x['order_ts']=parsed
    for c in ['items','distance_km','prep_time_min','rider_load','delivery_time_min','cancelled','promo_used']:
        x[c]=pd.to_numeric(x[c],errors='coerce')
    log('3. Correct types and parse timestamps',x)
    x=x[(x['items']>=1)&(x['distance_km'].isna() | (x['distance_km']>0))].copy()
    log('4. Remove impossible values',x)
    Path=__import__('pathlib').Path
    Path(audit_path).parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_markdown(Path(audit_path),index=False)
    return x

def flag_outliers(train, test):
    q1=train.order_value_inr.quantile(.25); q3=train.order_value_inr.quantile(.75); iqr=q3-q1
    lo,hi=q1-1.5*iqr,q3+1.5*iqr
    a=train.copy(); b=test.copy()
    a['is_value_outlier']=((a.order_value_inr<lo)|(a.order_value_inr>hi)).astype(int)
    b['is_value_outlier']=((b.order_value_inr<lo)|(b.order_value_inr>hi)).astype(int)
    return a,b,lo,hi

def impute_train_test(train,test):
    a=train.copy(); b=test.copy()
    numeric=a.select_dtypes(include=np.number).columns.tolist()
    for c in numeric:
        if a[c].isna().any():
            v=a[c].median(); a[c]=a[c].fillna(v); b[c]=b[c].fillna(v)
    mode=a.weather.mode().iloc[0]; a['weather']=a.weather.fillna(mode); b['weather']=b.weather.fillna(mode)
    assert not a.isna().any().any() and not b.isna().any().any()
    return a,b
