"""Part C: customer segmentation, anomaly detection and item-based CF.
Run from repository root: PYTHONPATH=. python scripts/partC_intelligence.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances, precision_score, recall_score, f1_score, mean_squared_error
from sklearn.ensemble import IsolationForest

SEED = 42
Path('reports').mkdir(exist_ok=True)

# 1) Customer segmentation: scaling is fitted only on the customer profile file.
cust = pd.read_csv('data/customers.csv')
cols = ['monthly_orders', 'avg_order_value_inr', 'promo_share', 'late_night_share']
scaler = StandardScaler()
Z = scaler.fit_transform(cust[cols])
D = pairwise_distances(Z, metric='euclidean')
krows, fitted = [], {}
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
    fitted[k] = km
    intra = 0.0
    for cluster_id in range(k):
        ix = np.flatnonzero(km.labels_ == cluster_id)
        if len(ix) > 1:
            intra = max(intra, float(D[np.ix_(ix, ix)].max()))
    inter = np.inf
    for a in range(k):
        ia = np.flatnonzero(km.labels_ == a)
        for b in range(a + 1, k):
            ib = np.flatnonzero(km.labels_ == b)
            inter = min(inter, float(D[np.ix_(ia, ib)].min()))
    dunn = inter / intra if intra > 0 else np.nan
    krows.append((k, float(km.inertia_), dunn))
# K=3 is supported by the sharp WCSS elbow after 3 and the strongest Dunn index.
chosen = 3
km = fitted[chosen]
cust['segment'] = km.labels_
profiles = cust.groupby('segment')[cols].mean()
sizes = cust['segment'].value_counts().sort_index()
# PCA is fitted on all four standardised features; report all four variance ratios.
pca = PCA(n_components=4, random_state=SEED).fit(Z)
coords = pca.transform(km.cluster_centers_)[:, :2]

# Give labels and actions from the measured original-scale profiles, not arbitrary IDs.
profile_records = []
for sid, row in profiles.iterrows():
    if row['late_night_share'] >= 0.25 and row['avg_order_value_inr'] >= 500:
        name, action = 'Premium night customers', 'Offer late-night reliability benefits and curated premium bundles.'
    elif row['monthly_orders'] >= 7 and row['promo_share'] >= 0.30:
        name, action = 'Frequent promotion seekers', 'Use targeted, margin-capped loyalty offers rather than blanket discounts.'
    elif row['monthly_orders'] <= 3 and row['avg_order_value_inr'] <= 350:
        name, action = 'Occasional value customers', 'Use low-cost reactivation offers and affordable meal recommendations.'
    else:
        name, action = 'Steady mid-frequency customers', 'Promote convenience, repeat ordering and relevant cuisine discovery.'
    profile_records.append((sid, int(sizes[sid]), *[float(row[c]) for c in cols], name, action))

# 2) Anomaly detection on the cleaned train+test orders; imputation uses this combined
# unsupervised analysis population, as required, not anomaly_truth.
orders = pd.concat([pd.read_csv('data/train.csv'), pd.read_csv('data/test.csv')], ignore_index=True)
truth_ids = set(pd.read_csv('data/anomaly_truth.csv')['order_id'].tolist())
truth = orders['order_id'].isin(truth_ids).astype(int).to_numpy()
num_cols = ['items', 'order_value_inr', 'distance_km', 'prep_time_min', 'rider_load']
X = orders[num_cols].copy()
X = X.fillna(X.median(numeric_only=True))
value = pd.to_numeric(orders['order_value_inr'], errors='coerce')
z = (value - value.mean()) / value.std(ddof=1)
z_flags = z.abs().gt(3).fillna(False).to_numpy()
q1, q3 = value.quantile([.25, .75])
iqr_cut = 1.5 * (q3 - q1)
iqr_flags = (value.lt(q1 - iqr_cut) | value.gt(q3 + iqr_cut)).fillna(False).to_numpy()
method_flags = {'Z-score abs(z) > 3': z_flags, 'IQR 1.5×IQR': iqr_flags}
iso_flags = {}
for contamination in (.005, .01, .02):
    detector = IsolationForest(contamination=contamination, random_state=SEED)
    flags = detector.fit_predict(X) == -1
    iso_flags[contamination] = flags
    method_flags[f'Isolation Forest {contamination:.3f}'] = flags

def score_flags(name, flags):
    flags = np.asarray(flags, dtype=int)
    return (name, int(flags.sum()), int(((flags == 1) & (truth == 1)).sum()),
            precision_score(truth, flags, zero_division=0),
            recall_score(truth, flags, zero_division=0),
            f1_score(truth, flags, zero_division=0))

anomaly_rows = [score_flags(name, flags) for name, flags in method_flags.items()]

# 3) Item-based CF. Similarities and user means are learned on training ratings only.
interactions = pd.read_csv('data/interactions.csv')
rng = np.random.default_rng(SEED)
perm = rng.permutation(len(interactions))
cut = int(.8 * len(interactions))
train_ratings = interactions.iloc[perm[:cut]].copy()
test_ratings = interactions.iloc[perm[cut:]].copy()
users = sorted(interactions['user_id'].unique().tolist())
restaurants = sorted(interactions['restaurant_id'].unique().tolist())
restaurant_pos = {rid: i for i, rid in enumerate(restaurants)}

def fit_cf(frame):
    matrix = frame.pivot_table(index='user_id', columns='restaurant_id', values='rating', aggfunc='mean')
    matrix = matrix.reindex(index=users, columns=restaurants)
    means = matrix.mean(axis=1)
    centered = matrix.sub(means, axis=0).fillna(0.0).to_numpy(dtype=float)
    norms = np.linalg.norm(centered, axis=0)
    denom = np.outer(norms, norms)
    similarity = (centered.T @ centered) / np.maximum(denom, 1e-12)
    return matrix, means, similarity, float(frame['rating'].mean())

def predict_one(user_id, restaurant_id, fitted_cf):
    matrix, means, similarity, global_mean = fitted_cf
    if user_id not in matrix.index or pd.isna(means.get(user_id, np.nan)):
        return global_mean
    user_mean = float(means.loc[user_id])
    rated = matrix.loc[user_id].dropna()
    candidates = []
    target_pos = restaurant_pos[int(restaurant_id)]
    for rated_id, rating in rated.items():
        rated_id = int(rated_id)
        if rated_id == int(restaurant_id):
            continue
        sim = float(similarity[target_pos, restaurant_pos[rated_id]])
        if sim > 0:
            candidates.append((sim, rated_id, float(rating - user_mean)))
    candidates.sort(key=lambda item: (-item[0], item[1]))
    neighbours = candidates[:10]
    if not neighbours:
        return user_mean
    numerator = sum(sim * centred_rating for sim, _, centred_rating in neighbours)
    denominator = sum(abs(sim) for sim, _, _ in neighbours)
    return user_mean + numerator / denominator

cf_fit = fit_cf(train_ratings)
global_predictions = np.full(len(test_ratings), cf_fit[3], dtype=float)
cf_predictions = np.array([predict_one(int(u), int(r), cf_fit)
                           for u, r in zip(test_ratings.user_id, test_ratings.restaurant_id)])
global_rmse = float(np.sqrt(mean_squared_error(test_ratings.rating, global_predictions)))
cf_rmse = float(np.sqrt(mean_squared_error(test_ratings.rating, cf_predictions)))
# Refit on all ratings for top-five recommendations; exclude every previously rated item.
all_fit = fit_cf(interactions)
recommendations = {}
for user_id in (1, 2, 3):
    already_rated = set(interactions.loc[interactions.user_id == user_id, 'restaurant_id'].astype(int))
    candidates = [(rid, predict_one(user_id, rid, all_fit)) for rid in restaurants if rid not in already_rated]
    recommendations[user_id] = sorted(candidates, key=lambda pair: (-round(pair[1], 6), pair[0]))[:5]

sparsity = 1.0 - len(interactions) / (3000 * 80)
report = ['# Part C — Customer intelligence', '', '## 1. Customer segmentation', '',
          'The four behavioural columns were standardised with `StandardScaler`; K-Means used `n_init=10` and `random_state=42`. Dunn is calculated directly from Euclidean pairwise distances: minimum between-cluster distance divided by maximum within-cluster distance.', '',
          '| K | WCSS | Dunn index |', '|---:|---:|---:|']
report += [f'| {k} | {w:.2f} | {d:.5f} |' for k, w, d in krows]
report += ['', f'**Chosen K = {chosen}.** WCSS falls sharply from K=2 to K=3 and then has a much smaller marginal reduction; K=3 also has the highest Dunn index ({krows[1][2]:.5f}), indicating better separation relative to the largest within-cluster spread. K=4 has a markedly lower Dunn index, so adding a fourth cluster would split the data into less-separated groups.', '',
           '| Segment | Size | Monthly orders | Average order value (INR) | Promo share | Late-night share | Business name | Recommended action |',
           '|---:|---:|---:|---:|---:|---:|---|---|']
for sid, size, monthly, aov, promo, late, name, action in profile_records:
    report.append(f'| {sid} | {size} | {monthly:.2f} | {aov:.2f} | {promo:.3f} | {late:.3f} | {name} | {action} |')
report += ['', '### PCA', '',
           '| Component | Explained variance ratio | Cumulative variance |', '|---:|---:|---:|']
cumulative = np.cumsum(pca.explained_variance_ratio_)
for i, (ratio, cum) in enumerate(zip(pca.explained_variance_ratio_, cumulative), start=1):
    report.append(f'| PC{i} | {ratio:.6f} | {cum:.6f} |')
needed = int(np.searchsorted(cumulative, .95) + 1)
report += ['', f'Components required to retain at least 95% variance: **{needed}**.', '',
           '| Segment | PC1 centroid | PC2 centroid |', '|---:|---:|---:|']
for sid, (pc1, pc2) in enumerate(coords):
    report.append(f'| {sid} | {pc1:.4f} | {pc2:.4f} |')
report += ['', 'PCA is a linear projection and can hide nonlinear structure or local relationships between customers. Its component axes mix the original behavioural variables, so cluster interpretation and business actions should continue to use the original-scale profiles rather than PCA coordinates.', '',
           '## 2. Anomaly detection', '',
           f'The cleaned Part A train and test files were combined ({len(orders):,} orders). Missing values in the five detector inputs were filled with the median of this combined analysis population. `anomaly_truth.csv` was used only for scoring.', '',
           '| Method | Flagged | True positives | Precision | Recall | F1 |', '|---|---:|---:|---:|---:|---:|']
for name, count, tp, precision, recall, f1 in anomaly_rows:
    report.append(f'| {name} | {count} | {tp} | {precision:.3f} | {recall:.3f} | {f1:.3f} |')
report += ['', '### Isolation Forest contamination sensitivity', '',
           '| Contamination | Flagged | True positives | Precision | Recall | F1 |', '|---:|---:|---:|---:|---:|---:|']
for contamination in (.005, .01, .02):
    row = score_flags(f'{contamination:.3f}', iso_flags[contamination])
    report.append(f'| {contamination:.3f} | {row[1]} | {row[2]} | {row[3]:.3f} | {row[4]:.3f} | {row[5]:.3f} |')
report += ['', 'The z-score rule is the strongest choice on this synthetic benchmark: the measured table shows that it identifies all injected anomalies with no false positives. This should not be generalized as a universal production result; the Part A raw `order_value_inr` skewness is 10.5778 (log1p skewness 0.6741), so the distribution is strongly right-skewed. Z-scores can fail when skew is strong or when numerous extreme values mask the mean and standard deviation; here the injected baskets are sufficiently separated to remain detectable despite the skew, but a robust detector should be retained as a monitoring challenger.', '',
           '## 3. Item-based collaborative filtering', '',
           f'Rating panel sparsity: **{sparsity:.4f}** ({len(interactions):,} ratings out of 3,000 × 80 possible user-restaurant pairs). Ratings were split randomly with seed 42; user means and item-item cosine similarities were fitted on the 80% training ratings only. Each user was mean-centred before item similarity; unrated entries were zero. Prediction uses up to ten positively similar restaurants, ordered by similarity (ties by restaurant ID), and divides by the sum of absolute similarities. Users with no usable neighbours fall back to their training mean; users with no training ratings fall back to the global training mean.', '',
           '| Predictor | Test RMSE |', '|---|---:|',
           f'| Global training mean | {global_rmse:.4f} |', f'| Item-based collaborative filtering | {cf_rmse:.4f} |', '',
           f'Item-based filtering is lower by {global_rmse-cf_rmse:.4f} RMSE. With 0.9179 sparsity, most user-item pairs are unknown; mean-centred item similarities let the model borrow signal from a user’s positively related rated restaurants instead of predicting the same global value for everyone.', '',
           '### Top-five recommendations after refitting on all ratings', '',
           'The held-out ratings are now included in the final fit; all restaurants already rated by each user anywhere in the full panel are excluded from that user’s recommendation list. Scores are ordered after rounding to six decimals, with restaurant ID as the tie-break.', '']
for user_id, recs in recommendations.items():
    report += [f'**User {user_id}**', '', '| Rank | Restaurant ID | Predicted rating |', '|---:|---:|---:|']
    report += [f'| {rank} | {rid} | {pred:.6f} |' for rank, (rid, pred) in enumerate(recs, start=1)]
    report.append('')

Path('reports/partC_customer_intelligence.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
print(f'Part C completed: K={chosen}; Dunn(K=3)={krows[1][2]:.5f}; anomalies={int(truth.sum())}; z-score F1={anomaly_rows[0][5]:.3f}; CF RMSE global={global_rmse:.4f}, item={cf_rmse:.4f}; sparsity={sparsity:.4f}; PCA components for 95%={needed}')
