from pathlib import Path
import hashlib
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split
from src.cleaning import clean_orders, flag_outliers, impute_train_test

SEED=42
Path('reports').mkdir(exist_ok=True); Path('data').mkdir(exist_ok=True)
raw=pd.read_csv('data/orders.csv',keep_default_na=False,na_values=[''])
clean=clean_orders(raw)
assert clean.duplicated().sum()==0
assert set(clean.city.unique())=={'Bengaluru','Mumbai','Delhi','Hyderabad','Pune'}
assert (clean["items"]>=1).all() and (clean.loc[clean.distance_km.notna(),'distance_km']>0).all()
assert clean.order_ts.notna().all()
assert clean.order_ts.min()>=pd.Timestamp('2026-01-01') and clean.order_ts.max()<=pd.Timestamp('2026-04-30 23:59')
assert pd.api.types.is_numeric_dtype(clean.order_value_inr)
train,test=train_test_split(clean,test_size=.2,random_state=SEED,stratify=clean.cancelled)
train=train.copy(); test=test.copy()
train,test,lo,hi=flag_outliers(train,test)
train.to_csv('data/train.csv',index=False); test.to_csv('data/test.csv',index=False)
train_i,test_i=impute_train_test(train,test)
train_i.to_csv('data/train_imputed.csv',index=False); test_i.to_csv('data/test_imputed.csv',index=False)
# append audit details
# Append the training-only outlier and imputation steps to the same audit log table.
audit_path=Path('reports/partA_data_audit.md')
audit=audit_path.read_text()
audit += f"\n| 5. Training-IQR outlier flags (train + test) | {len(train)+len(test)} | {int(train[['distance_km','prep_time_min','rider_load','weather']].isna().sum().sum()+test[['distance_km','prep_time_min','rider_load','weather']].isna().sum().sum())} |\n| 6. Training-only median/mode imputation (train + test) | {len(train_i)+len(test_i)} | {int(train_i[['distance_km','prep_time_min','rider_load','weather']].isna().sum().sum()+test_i[['distance_km','prep_time_min','rider_load','weather']].isna().sum().sum())} |\n\n## Split, outliers and imputation\n"
audit_path.write_text(audit)
with open('reports/partA_data_audit.md','a') as f:
    f.write(f"\n\n- Cleaned rows: **{len(clean):,}**\n- Train/test: **{len(train):,} / {len(test):,}**\n- Training IQR fences for order value: **{lo:.2f} to {hi:.2f} INR**\n- Outliers flagged: train **{int(train.is_value_outlier.sum())}**, test **{int(test.is_value_outlier.sum())}**\n- Missing cells after imputation: train **{int(train_i.isna().sum().sum())}**, test **{int(test_i.isna().sum().sum())}**\n")
# merge and descriptive tables
rest=pd.read_csv('data/restaurants.csv'); cust=pd.read_csv('data/customers.csv').drop(columns=['city'])
merged=train_i.merge(rest,on='restaurant_id',how='left',indicator='_merge_restaurant').merge(cust,on='customer_id',how='left',indicator='_merge_customer')
assert not (merged._merge_restaurant=='left_only').any() and not (merged._merge_customer=='left_only').any()
pd_table=merged.groupby(['city','weather'],dropna=False).agg(mean_delivery=('delivery_time_min','mean'),orders=('order_id','count'),cancel_rate=('cancelled','mean')).reset_index()
city_pct=merged.assign(over60=merged.delivery_time_min>60).groupby('city').over60.mean().mul(100)
# NumPy cross-check, no row loops
cities=np.array(['Bengaluru','Mumbai','Delhi','Hyderabad','Pune']); weathers=np.array(['clear','rain','heavy_rain'])
y=merged.delivery_time_min.to_numpy(); c=merged.city.to_numpy(); w=merged.weather.to_numpy()
np_pct={city:float(np.mean(y[c==city]>60)*100) for city in cities}
np_mat=np.array([[np.nanmean(y[(c==city)&(w==weather)]) for weather in weathers] for city in cities])
pd_mat=merged.pivot_table(index='city',columns='weather',values='delivery_time_min',aggfunc='mean').reindex(index=cities,columns=weathers).to_numpy()
maxdiff=float(np.nanmax(np.abs(np_mat-pd_mat)))
assert max(abs(np_pct[k]-city_pct[k]) for k in cities)<1e-6
assert maxdiff<1e-6
# EDA
skew_rows=[]
for col in ['delivery_time_min','order_value_inr']:
    v=train_i[col].astype(float); skew_rows.append((col,float(v.skew()),float(np.log1p(v.clip(lower=0)).skew())))
corr=train_i.select_dtypes(include='number').corr(numeric_only=True).delivery_time_min.drop('delivery_time_min').abs().sort_values(ascending=False).head(3)
# Statistical tests
rng=np.random.default_rng(SEED)
clear=train_i.loc[train_i.weather=='clear','delivery_time_min']; rain=train_i.loc[train_i.weather=='rain','delivery_time_min']
a=clear.sample(min(500,len(clear)),random_state=SEED); b=rain.sample(min(500,len(rain)),random_state=SEED)
sh_a=stats.shapiro(a); sh_b=stats.shapiro(b)
normal=(sh_a.pvalue>=.05 and sh_b.pvalue>=.05)
weather_test=stats.ttest_ind(a,b,equal_var=False) if normal else stats.mannwhitneyu(a,b,alternative='two-sided')
city_groups=[g.delivery_time_min.values for _,g in train_i.groupby('city')]
city_normal=normal
city_test=stats.f_oneway(*city_groups) if city_normal else stats.kruskal(*city_groups)
ct=pd.crosstab(train_i.payment_mode,train_i.cancelled); chi=stats.chi2_contingency(ct)
n=len(train_i); mean=train_i.delivery_time_min.mean(); sd=train_i.delivery_time_min.std(ddof=1); ci=(mean-1.96*sd/np.sqrt(n),mean+1.96*sd/np.sqrt(n))
with open('reports/partA_data_audit.md','a') as f:
 f.write('\n## Training-only exploratory analysis\n\n### Skewness\n\n| Feature | Raw skewness | log1p skewness |\n|---|---:|---:|\n')
 for r in skew_rows:f.write(f'| {r[0]} | {r[1]:.4f} | {r[2]:.4f} |\n')
 f.write('\n### Three strongest numeric correlations with delivery time\n\n| Feature | Pearson r |\n|---|---:|\n')
 for k,v in corr.items():f.write(f'| {k} | {train_i[k].corr(train_i.delivery_time_min):.4f} |\n')
 f.write('\n### City/weather aggregation\n\n'+pd_table.to_markdown(index=False)+'\n\n### Percentage over 60 minutes by city\n\n| City | Percent |\n|---|---:|\n')
 for k,v in city_pct.items():f.write(f'| {k} | {v:.4f} |\n')
 f.write(f'\nNumPy/Pandas maximum matrix difference: **{maxdiff:.12f}**.\n')
 f.write('\n### Hypothesis tests\n\n')
 f.write(f'- **Weather normality:** Shapiro clear W={sh_a.statistic:.5f}, p={sh_a.pvalue:.5g}; rain W={sh_b.statistic:.5f}, p={sh_b.pvalue:.5g}. Both normal at 0.05: **{normal}**. Used **{"Welch independent t-test" if normal else "Mann–Whitney U"}**; statistic={weather_test.statistic:.5f}, p={weather_test.pvalue:.5g}. H0: clear and rain delivery-time distributions/means are equal. H1: they differ. Decision: **{"reject H0" if weather_test.pvalue<.05 else "fail to reject H0"}**; weather-related delivery times are {"statistically distinguishable" if weather_test.pvalue<.05 else "not shown to differ statistically"} in this training sample.\n')
 f.write(f'- **City comparison:** Used **{"one-way ANOVA" if city_normal else "Kruskal–Wallis"}**; statistic={city_test.statistic:.5f}, p={city_test.pvalue:.5g}. H0: all five city groups have equal central delivery time; H1: at least one differs. Decision: **{"reject H0" if city_test.pvalue<.05 else "fail to reject H0"}**.\n')
 f.write(f'- **Payment/cancellation independence:** chi-square={chi.statistic:.5f}, p={chi.pvalue:.5g}, dof={chi.dof}. H0: payment mode and cancellation are independent; H1: associated. Decision: **{"reject H0" if chi.pvalue<.05 else "fail to reject H0"}**. Association does not establish causation because confounding variables and selection effects may explain it.\n')
 f.write('\nObserved payment/cancel table:\n\n'+ct.to_markdown()+'\n\nExpected frequencies:\n\n'+pd.DataFrame(chi.expected_freq,index=ct.index,columns=ct.columns).to_markdown()+'\n')
 f.write(f'\n- **95% confidence interval:** n={n}, mean={mean:.4f}, sample SD={sd:.4f}; interval **[{ci[0]:.4f}, {ci[1]:.4f}] minutes**. In repeated samples, 95% of intervals constructed this way would contain the true population mean. A Type I error for test 1 is declaring a weather difference when none exists; a Type II error is missing a real difference.\n')
 f.write('\n### NumPy 5 × 3 mean-delivery matrix (city × weather)\n\n'+pd.DataFrame(np_mat,index=cities,columns=weathers).to_markdown(floatfmt='.4f')+'\n')
 f.write('\n### Data-quality dimensions\n\n| Dimension | Defect found | Affected rows | Cleaning step |\n|---|---|---:|---|\n')
 f.write('| Accuracy | Zero items or negative distance | 40 | Step 4 |\n')
 f.write('| Completeness | Missing distance/prep/load plus 240 weather values encoded as text NA | 1,382 rows affected after step 2 (1,440 missing cells; 240 weather NA values) | Step 2; remaining values imputed after split |\n')
 f.write('| Consistency | Mixed timestamp formats, city spelling/case/spacing, INR-formatted text values | 2,400 day-first timestamps; 1,800 city-format variants; 1,200 INR-text values (defect-specific counts) | Steps 2 and 3 |\n')
 f.write(f'| Timeliness | Timestamp outside 2026-01-01 through 2026-04-30 23:59 | {int(((clean.order_ts < pd.Timestamp("2026-01-01")) | (clean.order_ts > pd.Timestamp("2026-04-30 23:59"))).sum())} | None required |\n')
print(f'Cleaned row count: {len(clean)}; train={len(train)} test={len(test)}; NumPy/Pandas max abs diff={maxdiff:.12g}')
print(f'Weather test p={weather_test.pvalue:.6g}; city test p={city_test.pvalue:.6g}; payment chi-square p={chi.pvalue:.6g}')
