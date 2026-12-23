"""
app.py  (Bonus: simple GUI)
Type a penguin's measurements -> see which cluster it belongs to.

Run in Colab:  !pip install gradio   then   !python app.py
Needs clean_data.csv (or penguins.csv) in the same folder.
"""
import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

NUM_COLS = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
N_CLUSTERS = 3
DATA_FILE = "clean_data.csv" if os.path.exists("clean_data.csv") else "penguins.csv"


def build_model(path=DATA_FILE, k=N_CLUSTERS):
    """Fit the scaler + K-Means on the data, same steps as the project."""
    df = pd.read_csv(path).dropna(subset=NUM_COLS).reset_index(drop=True)
    scaler = StandardScaler()
    X = scaler.fit_transform(df[NUM_COLS])
    model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    df["cluster"] = model.labels_

    # Describe each cluster (average measurements + most common species).
    # species is used ONLY to name clusters, never for training.
    profile = df.groupby("cluster")[NUM_COLS].mean().round(1)
    if "species" in df.columns:
        profile["mostly"] = df.groupby("cluster")["species"].agg(lambda s: s.mode()[0])
    return scaler, model, profile


SCALER, MODEL, PROFILE = build_model()


def predict(bill_length, bill_depth, flipper, mass):
    """Scale the new input with the SAME scaler, then ask K-Means."""
    row = pd.DataFrame([[bill_length, bill_depth, flipper, mass]], columns=NUM_COLS)
    c = int(MODEL.predict(SCALER.transform(row))[0])
    info = PROFILE.loc[c]
    text = f"Cluster {c}"
    if "mostly" in PROFILE.columns:
        text += f"  (mostly {info['mostly']})"
    text += "\n\nAverage of this cluster:\n" + info[NUM_COLS].to_string()
    return text


if __name__ == "__main__":
    import gradio as gr

    demo = gr.Interface(
        fn=predict,
        inputs=[
            gr.Number(value=44.0, label="Bill length (mm)"),
            gr.Number(value=17.0, label="Bill depth (mm)"),
            gr.Number(value=200.0, label="Flipper length (mm)"),
            gr.Number(value=4200.0, label="Body mass (g)"),
        ],
        outputs=gr.Textbox(label="Predicted cluster", lines=8),
        title="Penguin Cluster Finder",
        description="Enter a penguin's measurements to see which cluster it falls into.",
    )
    demo.launch(share=True)
