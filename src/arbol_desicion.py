import os
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score
)

def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    X_train = pd.read_csv("data/processed/X_train_clean.csv")
    y_train = pd.read_csv("data/processed/y_train.csv")["stroke"]
    X_test = pd.read_csv("data/processed/X_test_clean.csv")
    y_test = pd.read_csv("data/processed/y_test.csv")["stroke"]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    param_grid = {
        "max_depth": [3, 4, 5, 6, 8],
        "min_samples_leaf": [15, 25, 50],
        "criterion": ["gini", "entropy"]
    }

    base_dt = DecisionTreeClassifier(class_weight="balanced", random_state=42)
    grid = GridSearchCV(
        estimator=base_dt,
        param_grid=param_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1
    )
    grid.fit(X_train, y_train)
    best_dt = grid.best_estimator_

    y_pred = best_dt.predict(X_test)
    y_proba = best_dt.predict_proba(X_test)[:, 1]

    # 1. Guardar matriz de confusión
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax, cmap="Blues")
    ax.set_title("Matriz de Confusión - Árbol de Decisión")
    plt.tight_layout()
    plt.savefig("reports/matriz_confusion_dt.png", dpi=150)
    plt.close()

    # 2. Guardar importancia de variables
    fig, ax = plt.subplots(figsize=(8, 5))
    importances = pd.Series(best_dt.feature_importances_, index=X_train.columns)
    importances = importances[importances > 0].sort_values(ascending=True)
    importances.plot(kind="barh", ax=ax, edgecolor="black")
    ax.set_title("Importancia de Variables (Árbol de Decisión)")
    ax.set_xlabel("Reducción de impureza")
    plt.tight_layout()
    plt.savefig("reports/importancia_variables_dt.png", dpi=150)
    plt.close()

    # 3. Guardar visualización del árbol
    plt.figure(figsize=(18, 8))
    plot_tree(
        best_dt,
        max_depth=3,
        feature_names=X_train.columns,
        class_names=["No Stroke", "Stroke"],
        filled=True,
        rounded=True,
        fontsize=9
    )
    plt.title("Reglas principales del Árbol de Decisión (Primeros 3 niveles)")
    plt.tight_layout()
    plt.savefig("reports/arbol_decision.png", dpi=150)
    plt.close()

    # 4. Guardar modelo y métricas
    joblib.dump(best_dt, "models/decision_tree.joblib")

    metricas = {
        "best_params": grid.best_params_,
        "cv_f1": round(float(grid.best_score_), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "test_pr_auc": round(float(average_precision_score(y_test, y_proba)), 4),
        "test_f1": round(float(f1_score(y_test, y_pred)), 4),
        "test_precision": round(float(precision_score(y_test, y_pred)), 4),
        "test_recall": round(float(recall_score(y_test, y_pred)), 4)
    }
    with open("reports/metricas_dt.json", "w", encoding="utf-8") as f:
        json.dump(metricas, f, indent=4)

if __name__ == "__main__":
    main()