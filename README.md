# Penguins Clustering

Unsupervised clustering of the Palmer Penguins dataset. Machine Learning course project, Helwan National University, FCI, Fall 2026/2027.

## Idea

Clustering Antarctic Penguin Species. The species label is never used as an input; it is kept only to evaluate the clusters.

## Models

- K-Means
- Agglomerative (ward, complete, average)
- DBSCAN
- Gaussian Mixture
- HDBSCAN (bonus)
- Spectral Clustering (bonus)

## Structure

- Notebooks live at the repository root, one `.ipynb` per member task
- `Palmer_Penguins_Data_Cleaning (1).ipynb`: data acquisition and cleaning
- `part3_preprocessing`: preprocessing, scaling, PCA and demo app (`app.py`)
- `kmeans_hierarchical.ipynb`: K-Means and Agglomerative clustering
- `05_dbscan_gmm (1).ipynb`: DBSCAN and GMM
- `06_evaluation (1).ipynb`: evaluation and model comparison
- `report.md`: full project report

## Run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter gradio
