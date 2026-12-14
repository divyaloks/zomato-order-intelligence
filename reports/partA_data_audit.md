| Step                                       |   Rows |   Missing cells (distance/prep/load/weather) |
|:-------------------------------------------|-------:|---------------------------------------------:|
| Raw                                        |  12400 |                                         1245 |
| 1. Remove exact duplicates                 |  12000 |                                         1200 |
| 2. Standardise strings and missing weather |  12000 |                                         1440 |
| 3. Correct types and parse timestamps      |  12000 |                                         1440 |
| 4. Remove impossible values                |  11960 |                                         1437 |
| 5. Training-IQR outlier flags (train + test) | 11960 | 1437 |
| 6. Training-only median/mode imputation (train + test) | 11960 | 0 |

## Split, outliers and imputation


- Cleaned rows: **11,960**
- Train/test: **9,568 / 2,392**
- Training IQR fences for order value: **-589.00 to 2059.00 INR**
- Outliers flagged: train **124**, test **30**
- Missing cells after imputation: train **0**, test **0**

## Training-only exploratory analysis

### Skewness

| Feature | Raw skewness | log1p skewness |
|---|---:|---:|
| delivery_time_min | 0.7173 | -0.0730 |
| order_value_inr | 10.5778 | 0.6741 |

### Three strongest numeric correlations with delivery time

| Feature | Pearson r |
|---|---:|
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| rider_load | 0.1915 |

### City/weather aggregation

| city      | weather    |   mean_delivery |   orders |   cancel_rate |
|:----------|:-----------|----------------:|---------:|--------------:|
| Bengaluru | clear      |         51.683  |     1332 |     0.0593093 |
| Bengaluru | heavy_rain |         65.6164 |      140 |     0.164286  |
| Bengaluru | rain       |         57.9879 |      420 |     0.052381  |
| Delhi     | clear      |         51.3877 |     1304 |     0.0521472 |
| Delhi     | heavy_rain |         64.7141 |      149 |     0.134228  |
| Delhi     | rain       |         57.2132 |      409 |     0.0464548 |
| Hyderabad | clear      |         51.418  |     1249 |     0.0568455 |
| Hyderabad | heavy_rain |         65.8387 |      119 |     0.117647  |
| Hyderabad | rain       |         56.6504 |      365 |     0.0630137 |
| Mumbai    | clear      |         51.4955 |     1502 |     0.0732357 |
| Mumbai    | heavy_rain |         64.6113 |      186 |     0.134409  |
| Mumbai    | rain       |         58.1499 |      431 |     0.0742459 |
| Pune      | clear      |         51.6214 |     1372 |     0.0510204 |
| Pune      | heavy_rain |         67.6938 |      162 |     0.160494  |
| Pune      | rain       |         57.2152 |      428 |     0.0560748 |

### Percentage over 60 minutes by city

| City | Percent |
|---|---:|
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

NumPy/Pandas maximum matrix difference: **0.000000000000**.

### Hypothesis tests

- **Weather normality:** Shapiro clear W=0.96582, p=2.1747e-09; rain W=0.98234, p=9.2317e-06. Both normal at 0.05: **False**. Used **Mann–Whitney U**; statistic=89128.50000, p=3.996e-15. H0: clear and rain delivery-time distributions/means are equal. H1: they differ. Decision: **reject H0**; weather-related delivery times are statistically distinguishable in this training sample.
- **City comparison:** Used **Kruskal–Wallis**; statistic=2.99359, p=0.5589. H0: all five city groups have equal central delivery time; H1: at least one differs. Decision: **fail to reject H0**.
- **Payment/cancellation independence:** chi-square=182.22491, p=2.9172e-39, dof=3. H0: payment mode and cancellation are independent; H1: associated. Decision: **reject H0**. Association does not establish causation because confounding variables and selection effects may explain it.

Observed payment/cancel table:

| payment_mode   |    0 |   1 |
|:---------------|-----:|----:|
| card           | 1841 |  96 |
| cod            | 1574 | 247 |
| upi            | 4653 | 245 |
| wallet         |  874 |  38 |

Expected frequencies:

| payment_mode   |        0 |        1 |
|:---------------|---------:|---------:|
| card           | 1810.27  | 126.731  |
| cod            | 1701.86  | 119.142  |
| upi            | 4577.54  | 320.459  |
| wallet         |  852.331 |  59.6689 |

- **95% confidence interval:** n=9568, mean=53.9166, sample SD=14.5575; interval **[53.6249, 54.2083] minutes**. In repeated samples, 95% of intervals constructed this way would contain the true population mean. A Type I error for test 1 is declaring a weather difference when none exists; a Type II error is missing a real difference.

### NumPy 5 × 3 mean-delivery matrix (city × weather)

|           |   clear |    rain |   heavy_rain |
|:----------|--------:|--------:|-------------:|
| Bengaluru | 51.6830 | 57.9879 |      65.6164 |
| Mumbai    | 51.4955 | 58.1499 |      64.6113 |
| Delhi     | 51.3877 | 57.2132 |      64.7141 |
| Hyderabad | 51.4180 | 56.6504 |      65.8387 |
| Pune      | 51.6214 | 57.2152 |      67.6938 |

### Data-quality dimensions

| Dimension | Defect found | Affected rows | Cleaning step |
|---|---|---:|---|
| Accuracy | Zero items or negative distance | 40 | Step 4 |
| Completeness | Missing distance/prep/load plus 240 weather values encoded as text NA | 1,382 rows affected after step 2 (1,440 missing cells; 240 weather NA values) | Step 2; remaining values imputed after split |
| Consistency | Mixed timestamp formats, city spelling/case/spacing, INR-formatted text values | 2,400 day-first timestamps; 1,800 city-format variants; 1,200 INR-text values (defect-specific counts) | Steps 2 and 3 |
| Timeliness | Timestamp outside 2026-01-01 through 2026-04-30 23:59 | 0 | None required |
