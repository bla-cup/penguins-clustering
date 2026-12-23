# Clustering Antarctic Penguin Species

**Course:** Machine Learning  
**Project:** Clustering Antarctic Penguin Species  

**Team:**

| Name | Student ID |
|---|---|
| رحمه سامى محمد حسن | 931240121 |
| داليا محمد احمد توفيق | 931240117 |
| ملك محمد عبد العليم متولي | 931240369 |
| منة مجدي عمر سيد | 931250673 |
| حبيبه محمد أبراهيم | 931260209 |
| ندا شعبان ربيع عبدالله | 931230333 |

---

## 1. Data and EDA

The raw dataset `penguins.csv` has **344 rows × 9 columns**:
`id`, `species`, `island`, `bill_length_mm`, `bill_depth_mm`,
`flipper_length_mm`, `body_mass_g`, `sex`, `year`.

**Data types:** four numerical measurements (`float64`), two integer
columns (`id`, `year`), and three categorical/text columns
(`species`, `island`, `sex`).

**Missing values (raw):**
- `bill_length_mm`, `bill_depth_mm`, `flipper_length_mm`, `body_mass_g`:
  2 missing each (the same two rows have all four measurements missing).
- `sex`: 11 missing.
- `species`, `island`, `year`: 0 missing.

**Descriptive statistics (raw, before cleaning):**

| Feature | Mean | Std | Min | Median | Max |
|---|---:|---:|---:|---:|---:|
| bill_length_mm | 43.92 | 5.46 | 32.1 | 44.45 | 59.6 |
| bill_depth_mm | 17.15 | 1.97 | 13.1 | 17.30 | 21.5 |
| flipper_length_mm | 200.92 | 14.06 | 172.0 | 197.0 | 231.0 |
| body_mass_g | 4201.75 | 801.95 | 2700.0 | 4050.0 | 6300.0 |

`year` covers 2007–2009.

**Visual EDA (in `01_eda.ipynb`):** pairplot and correlation heatmap
were generated. The heatmap shows a strong positive association between
flipper length and body mass, and a negative association between bill
depth and flipper length. Exact correlation coefficients are in the
notebook output.

The 2 rows with all four measurements missing are removed in the
cleaning step; `sex` missing is encoded as an extra category rather
than imputed.

## 2. Cleaning

The cleaning notebook `Palmer_Penguins_Data_Cleaning.ipynb` performs:

- Standardize column names (`culmen_*` → `bill_*`) and text labels for
  `species`, `island`, `sex`; convert placeholders (`.`, `NA`, `N/A`, …)
  to proper `NaN`.
- Convert the four measurements to numeric; treat non-positive values as
  invalid (none found).
- Drop rows where all four measurements are missing: 2 rows removed
  (ids 3 and 271), leaving 342 rows.
- Impute partially missing measurements with the overall feature median
  (not species-specific, to avoid label leakage). In this dataset no row
  has a partially missing measurement, so 0 values were imputed.
- Check exact duplicate rows: 0 duplicates found, none removed.
- IQR (1.5 × IQR) outlier check applied to each measurement; outliers are
  flagged but kept, since they are plausible biological extremes rather
  than measurement errors.
- Final validation: the four measurements are numeric, positive, and
  complete; 342 rows × 8 columns.

## 3. Preprocessing

The main feature set is the 4 measurements scaled with StandardScaler.
A second set adds one-hot encoded `sex` and `island`; it is not the main
one because `island` is strongly tied to species. PCA to 2 components
keeps 88.2% of the variance and is used for plots.

## 4. Models

- **K-Means:** k from 2 to 10. Silhouette is highest at k=2 (0.532),
  then k=3 (0.447).
- **K-Means tuning:** hyperparameters were tuned with `GridSearchCV`
  over `n_clusters` and `init` (`n_init=10`); the best configuration was
  `k=2` with `init='k-means++'`.
- **Agglomerative:** ward, complete and average linkage at k=3, and
  ward at k=2.
- **DBSCAN:** k-distance plot, then a search over `eps` and `min_samples`,
  rejecting settings with more than 10% noise. Best: eps=0.65, min_samples=8.
- **Gaussian Mixture:** Silhouette picks 2 components; BIC picks 4
  (tied covariance).
- **Bonus:** HDBSCAN (min_cluster_size=5, min_samples=5) and Spectral
  (2 clusters).
- **Class balancing:** not applied, because this is unsupervised
  clustering and the true species labels are never used as input.

## 5. Evaluation

All models are scored on the same scaled measurements. Species is used
only for ARI.

| Model | Clusters | Noise | Silhouette | Davies-Bouldin | Calinski-Harabasz | ARI (species) |
|---|---|---|---|---|---|---|
| DBSCAN | 2 | 8.2% | 0.558 | 0.669 | 525.5 | 0.615 |
| HDBSCAN | 2 | 0.6% | 0.534 | 0.708 | 489.1 | 0.653 |
| K-Means k=2 | 2 | 0% | 0.532 | 0.714 | 482.2 | 0.655 |
| GMM n=2 | 2 | 0% | 0.532 | 0.714 | 482.2 | 0.655 |
| Spectral k=2 | 2 | 0% | 0.532 | 0.714 | 482.2 | 0.655 |
| Agglomerative ward k=2 | 2 | 0% | 0.532 | 0.714 | 482.2 | 0.655 |
| Agglomerative ward k=3 | 3 | 0% | 0.454 | 0.846 | 420.7 | 0.916 |
| Agglomerative complete k=3 | 3 | 0% | 0.452 | 0.866 | 411.7 | 0.895 |
| K-Means k=3 | 3 | 0% | 0.447 | 0.944 | 441.7 | 0.793 |
| Agglomerative average k=3 | 3 | 0% | 0.442 | 0.687 | 254.9 | 0.637 |
| GMM n=4 (BIC) | 4 | 0% | 0.351 | 1.354 | 316.8 | 0.753 |

## 6. Best Model

**Unsupervised choice: K-Means with k = 2.**

- Internal validation metrics favour a two-cluster solution
  (Silhouette 0.532, Davies–Bouldin 0.714).
- DBSCAN has the best internal scores, but they are computed without its
  8.2% noise points. When each noise point is given the cluster of its
  nearest clustered neighbour, the result is the same as K-Means k=2
  (Silhouette 0.532).
- K-Means, GMM and Spectral give identical scores with 2 clusters, and
  HDBSCAN is very close. K-Means is the simplest and keeps every point.
- The two clusters are Gentoo, and Adelie together with Chinstrap.

**If the goal is to recover the three species:** Ward with k=3 matches
them best (ARI 0.916). This choice uses knowledge of the species, so it
is not the unsupervised winner.

**Limitations:** Adelie and Chinstrap overlap in these four measurements,
and the data set is small.
