"""
preprocessing.py  (Member 3)
Input : clean_data.csv  (from Member 2)
Output: X_numeric_scaled.csv, X_full_scaled.csv, X_pca_2d.csv, labels.csv
"""
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

NUM_COLS = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
CAT_COLS = ["sex", "island"]
DROP_COLS = ["id", "Unnamed: 0", "year"]  # not real features, must not enter clustering


def load_clean_data(path="clean_data.csv"):
    """Load the cleaned data and reset the index so labels stay aligned."""
    return pd.read_csv(path).reset_index(drop=True)


def split_labels(df):
    """Separate species (used ONLY for evaluation) from the features."""
    labels = df[["species"]].copy() if "species" in df.columns else None
    features = df.drop(columns=["species"] + DROP_COLS, errors="ignore")
    return features, labels


def encode_features(df):
    """One-Hot encode sex and island (drop_first avoids redundant columns)."""
    cats = [c for c in CAT_COLS if c in df.columns]
    return pd.get_dummies(df, columns=cats, drop_first=True, dtype=int)


def scale_features(df, num_cols=NUM_COLS):
    """Standardize numeric columns only. Returns (scaled_df, fitted_scaler)."""
    scaler = StandardScaler()
    out = df.copy()
    out[num_cols] = scaler.fit_transform(df[num_cols])
    return out, scaler


def apply_pca(X, n_components=2):
    """Return (PCA dataframe, fitted pca) so explained variance is available."""
    pca = PCA(n_components=n_components, random_state=42)
    comps = pca.fit_transform(X)
    cols = [f"PC{i + 1}" for i in range(comps.shape[1])]
    return pd.DataFrame(comps, columns=cols, index=X.index), pca


def main():
    df = load_clean_data()
    features, labels = split_labels(df)

    # Version A: numeric only, scaled
    X_a, scaler = scale_features(features[NUM_COLS])

    # Version B: numeric scaled + encoded sex/island
    X_b, _ = scale_features(encode_features(features))

    # PCA 2D (on version A)
    X_pca, pca = apply_pca(X_a, n_components=2)
    print("Explained variance (2D):", pca.explained_variance_ratio_.round(3))

    # How many components cover ~95% variance?
    _, pca_full = apply_pca(X_a, n_components=len(NUM_COLS))
    print("Cumulative variance:", pca_full.explained_variance_ratio_.cumsum().round(3))

    X_a.to_csv("X_numeric_scaled.csv", index=False)
    X_b.to_csv("X_full_scaled.csv", index=False)
    X_pca.to_csv("X_pca_2d.csv", index=False)
    if labels is not None:
        labels.to_csv("labels.csv", index=False)
    print("Saved all files.")


if __name__ == "__main__":
    main()
