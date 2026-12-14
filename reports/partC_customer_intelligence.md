# Part C — Customer intelligence

## 1. Customer segmentation

The four behavioural columns were standardised with `StandardScaler`; K-Means used `n_init=10` and `random_state=42`. Dunn is calculated directly from Euclidean pairwise distances: minimum between-cluster distance divided by maximum within-cluster distance.

| K | WCSS | Dunn index |
|---:|---:|---:|
| 2 | 3587.04 | 0.17405 |
| 3 | 900.64 | 0.33418 |
| 4 | 811.79 | 0.01084 |
| 5 | 741.75 | 0.01377 |
| 6 | 702.15 | 0.02817 |
| 7 | 667.21 | 0.02817 |

**Chosen K = 3.** WCSS falls sharply from K=2 to K=3 and then has a much smaller marginal reduction; K=3 also has the highest Dunn index (0.33418), indicating better separation relative to the largest within-cluster spread. K=4 has a markedly lower Dunn index, so adding a fourth cluster would split the data into less-separated groups.

| Segment | Size | Monthly orders | Average order value (INR) | Promo share | Late-night share | Business name | Recommended action |
|---:|---:|---:|---:|---:|---:|---|---|
| 0 | 338 | 5.08 | 647.27 | 0.150 | 0.402 | Premium night customers | Offer late-night reliability benefits and curated premium bundles. |
| 1 | 842 | 3.06 | 280.62 | 0.101 | 0.054 | Steady mid-frequency customers | Promote convenience, repeat ordering and relevant cuisine discovery. |
| 2 | 620 | 9.01 | 421.31 | 0.451 | 0.097 | Frequent promotion seekers | Use targeted, margin-capped loyalty offers rather than blanket discounts. |

### PCA

| Component | Explained variance ratio | Cumulative variance |
|---:|---:|---:|
| PC1 | 0.534105 | 0.534105 |
| PC2 | 0.404573 | 0.938679 |
| PC3 | 0.033699 | 0.972378 |
| PC4 | 0.027622 | 1.000000 |

Components required to retain at least 95% variance: **3**.

| Segment | PC1 centroid | PC2 centroid |
|---:|---:|---:|
| 0 | 1.4340 | 2.2305 |
| 1 | -1.5106 | 0.0398 |
| 2 | 1.2697 | -1.2700 |

PCA is a linear projection and can hide nonlinear structure or local relationships between customers. Its component axes mix the original behavioural variables, so cluster interpretation and business actions should continue to use the original-scale profiles rather than PCA coordinates.

## 2. Anomaly detection

The cleaned Part A train and test files were combined (11,960 orders). Missing values in the five detector inputs were filled with the median of this combined analysis population. `anomaly_truth.csv` was used only for scoring.

| Method | Flagged | True positives | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Z-score abs(z) > 3 | 120 | 120 | 1.000 | 1.000 | 1.000 |
| IQR 1.5×IQR | 156 | 120 | 0.769 | 1.000 | 0.870 |
| Isolation Forest 0.005 | 60 | 60 | 1.000 | 0.500 | 0.667 |
| Isolation Forest 0.010 | 120 | 117 | 0.975 | 0.975 | 0.975 |
| Isolation Forest 0.020 | 240 | 120 | 0.500 | 1.000 | 0.667 |

### Isolation Forest contamination sensitivity

| Contamination | Flagged | True positives | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|
| 0.005 | 60 | 60 | 1.000 | 0.500 | 0.667 |
| 0.010 | 120 | 117 | 0.975 | 0.975 | 0.975 |
| 0.020 | 240 | 120 | 0.500 | 1.000 | 0.667 |

The z-score rule is the strongest choice on this synthetic benchmark: the measured table shows that it identifies all injected anomalies with no false positives. This should not be generalized as a universal production result; the Part A raw `order_value_inr` skewness is 10.5778 (log1p skewness 0.6741), so the distribution is strongly right-skewed. Z-scores can fail when skew is strong or when numerous extreme values mask the mean and standard deviation; here the injected baskets are sufficiently separated to remain detectable despite the skew, but a robust detector should be retained as a monitoring challenger.

## 3. Item-based collaborative filtering

Rating panel sparsity: **0.9179** (19,694 ratings out of 3,000 × 80 possible user-restaurant pairs). Ratings were split randomly with seed 42; user means and item-item cosine similarities were fitted on the 80% training ratings only. Each user was mean-centred before item similarity; unrated entries were zero. Prediction uses up to ten positively similar restaurants, ordered by similarity (ties by restaurant ID), and divides by the sum of absolute similarities. Users with no usable neighbours fall back to their training mean; users with no training ratings fall back to the global training mean.

| Predictor | Test RMSE |
|---|---:|
| Global training mean | 1.1771 |
| Item-based collaborative filtering | 0.9694 |

Item-based filtering is lower by 0.2078 RMSE. With 0.9179 sparsity, most user-item pairs are unknown; mean-centred item similarities let the model borrow signal from a user’s positively related rated restaurants instead of predicting the same global value for everyone.

### Top-five recommendations after refitting on all ratings

The held-out ratings are now included in the final fit; all restaurants already rated by each user anywhere in the full panel are excluded from that user’s recommendation list. Scores are ordered after rounding to six decimals, with restaurant ID as the tie-break.

**User 1**

| Rank | Restaurant ID | Predicted rating |
|---:|---:|---:|
| 1 | 71 | 2.469076 |
| 2 | 58 | 2.343936 |
| 3 | 56 | 2.288605 |
| 4 | 46 | 2.282392 |
| 5 | 6 | 2.278685 |

**User 2**

| Rank | Restaurant ID | Predicted rating |
|---:|---:|---:|
| 1 | 42 | 4.781524 |
| 2 | 68 | 4.723649 |
| 3 | 10 | 4.698831 |
| 4 | 8 | 4.680101 |
| 5 | 59 | 4.644614 |

**User 3**

| Rank | Restaurant ID | Predicted rating |
|---:|---:|---:|
| 1 | 1 | 4.000000 |
| 2 | 11 | 4.000000 |
| 3 | 12 | 4.000000 |
| 4 | 13 | 4.000000 |
| 5 | 14 | 4.000000 |

