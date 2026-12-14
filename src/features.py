"""Leakage-aware feature construction shared by training and serving."""
import numpy as np
import pandas as pd
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def build_features(df, freq_counts):
    x=df.copy()
    x['order_ts']=pd.to_datetime(x['order_ts'],errors='coerce')
    x['hour']=x.order_ts.dt.hour
    x['peak_hour']=x.hour.between(19,21).astype(int)
    x['hour_sin']=np.sin(2*np.pi*x.hour/24)
    x['hour_cos']=np.cos(2*np.pi*x.hour/24)
    x['restaurant_frequency']=x.restaurant_id.map(freq_counts).fillna(0).astype(float)
    x['rain_indicator']=x.weather.isin(['rain','heavy_rain']).astype(int)
    # Preserve missing distance here; the downstream training-fitted imputer handles it.
    # Computing a median on each request batch would create training-serving skew.
    x['distance_rain_interaction']=x.distance_km*x.rain_indicator
    x['distance_band']=pd.cut(x.distance_km,[-np.inf,3,7,np.inf],labels=['short','medium','long']).astype('object').fillna('missing')
    rest=pd.read_csv(ROOT/'data/restaurants.csv')
    x=x.merge(rest[['restaurant_id','cuisine','rating','avg_prep_min','price_tier']],on='restaurant_id',how='left')
    return x

NUMERIC_FEATURES=['items','order_value_inr','distance_km','prep_time_min','rider_load','promo_used','hour','peak_hour','hour_sin','hour_cos','restaurant_frequency','distance_rain_interaction','rating','avg_prep_min','price_tier']
CATEGORICAL_FEATURES=['city','weather','payment_mode','cuisine','distance_band']
FEATURE_COLUMNS=NUMERIC_FEATURES+CATEGORICAL_FEATURES
LEAKAGE_REGISTER={
 'order_id':'Direct row identifier; not a predictive signal.', 'customer_id':'Identifier; customer-level attributes are not needed for this order-time model.',
 'restaurant_id':'Raw high-cardinality key; replaced by training-only frequency encoding.',
 'order_ts':'Raw timestamp; decomposed into hour and cyclical/peak features.',
 'delivery_time_min':'ETA target; never a feature.', 'cancelled':'Outcome target for the cancellation model; unavailable for ETA.',
 'refund_issued':'Post-outcome field; severe target leakage.',
}
