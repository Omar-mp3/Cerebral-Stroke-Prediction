import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import roc_auc_score, average_precision_score

RUTA_X_ENTRENAMIENTO = "data/processed/X_train_scaled.csv"
RUTA_X_PRUEBA = "data/processed/X_test_scaled.csv"
RUTA_Y_ENTRENAMIENTO = "data/processed/y_train.csv"
RUTA_Y_PRUEBA = "data/processed/y_test.csv"
COLUMNA_OBJETIVO = "stroke"

RUTA_CONFIG = Path("reports/metricas_regresion_logistica.json")
RUTA_MODELO = Path("models/regresion_logistica.joblib")
RUTA_MATRIZ = Path("reports/matriz_confusion_regresion_logistica.png")


def main():
    # El json define todo: parametros del modelo, umbral y columnas a quitar
    with open(RUTA_CONFIG, encoding="utf-8") as archivo:
        config = json.load(archivo)

    columnas_quitar = config["columnas_referencia_eliminadas"]
    umbral = config["umbral"]

    X_entrenamiento = pd.read_csv(RUTA_X_ENTRENAMIENTO).drop(columns=columnas_quitar)
    y_entrenamiento = pd.read_csv(RUTA_Y_ENTRENAMIENTO)[COLUMNA_OBJETIVO]
    X_prueba = pd.read_csv(RUTA_X_PRUEBA).drop(columns=columnas_quitar)
    y_prueba = pd.read_csv(RUTA_Y_PRUEBA)[COLUMNA_OBJETIVO]

    modelo = LogisticRegression(**config["parametros"])
    modelo.fit(X_entrenamiento, y_entrenamiento)

    # La regresion logistica no guarda el umbral, se aplica sobre la probabilidad
    probabilidades = modelo.predict_proba(X_prueba)[:, 1]
    predicciones = (probabilidades >= umbral).astype(int)

    metricas = {
        "roc_auc": float(roc_auc_score(y_prueba, probabilidades)),
        "pr_auc": float(average_precision_score(y_prueba, probabilidades)),
        "accuracy": float(accuracy_score(y_prueba, predicciones)),
        "precision": float(precision_score(y_prueba, predicciones)),
        "recall": float(recall_score(y_prueba, predicciones)),
        "f1": float(f1_score(y_prueba, predicciones)),
    }
    print("Umbral:", umbral)
    print(json.dumps(metricas, indent=2))

    # Revisar que coincidan con las metricas guardadas en el json
    for nombre in ["roc_auc", "pr_auc", "precision", "recall", "f1"]:
        esperado = config["metricas_test"][nombre]
        if abs(metricas[nombre] - esperado) > 0.001:
            print(f"AVISO: {nombre} = {metricas[nombre]:.4f}, el json dice {esperado}")

    RUTA_MODELO.parent.mkdir(parents=True, exist_ok=True)
    RUTA_MATRIZ.parent.mkdir(parents=True, exist_ok=True)

    # Se guarda el modelo junto con su umbral y columnas, para poder predecir despues
    joblib.dump(
        {"modelo": modelo, "umbral": umbral, "columnas": list(X_entrenamiento.columns)},
        RUTA_MODELO,
    )

    ConfusionMatrixDisplay.from_predictions(y_prueba, predicciones)
    plt.title(f"Matriz de confusion - Regresion logistica (umbral {umbral})")
    plt.savefig(RUTA_MATRIZ)
    plt.close()


if __name__ == "__main__":
    main()
