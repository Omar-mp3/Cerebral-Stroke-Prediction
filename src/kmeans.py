import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

N_CLUSTERS = 4
N_INIT = 10
RANDOM_STATE = 42
NUM_FEATURES = ["age", "avg_glucose_level", "bmi"]

X_TRAIN_PATH = "data/processed/X_train_scaled.csv"
Y_TRAIN_PATH = "data/processed/y_train.csv"
MODEL_PATH = Path("models/kmeans.joblib")
METRICS_PATH = Path("reports/metricas_kmeans.json")


def main():
    X_train_scaled = pd.read_csv(X_TRAIN_PATH)[NUM_FEATURES]
    y_train = pd.read_csv(Y_TRAIN_PATH).squeeze()
    assert len(X_train_scaled) == len(y_train)

    print(f"Training shape: {X_train_scaled.shape}")

    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=N_INIT)
    clusters = kmeans.fit_predict(X_train_scaled)

    # Métricas globales y por cluster (tasa de stroke)
    y_1d = np.asarray(y_train).ravel()
    df = pd.DataFrame({"cluster": clusters, "cve": y_1d})
    g = df.groupby("cluster")["cve"]

    per_cluster = {
        str(c): {
            "n": int(g.size()[c]),
            "cases": int(g.sum()[c]),
            "rate_%": round(float(g.mean()[c] * 100), 2),
        }
        for c in sorted(df["cluster"].unique())
    }

    metrics = {
        "k": N_CLUSTERS,
        "inertia": round(float(kmeans.inertia_), 1),
        "silhouette": round(float(silhouette_score(X_train_scaled, clusters)), 4),
        "clusters": per_cluster,
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(kmeans, MODEL_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()