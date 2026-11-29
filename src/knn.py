import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import ConfusionMatrixDisplay
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

# ---------------------------------------------------------------------------
# CONFIGURACION: esto es lo unico que puede haber que cambiar segun el
# preprocesamiento final del equipo. El resto del script no se toca.
# ---------------------------------------------------------------------------
# Archivos que genera src/preprocess.py (datos ya limpios y normalizados)
RUTA_X_ENTRENAMIENTO = "data/processed/X_train_scaled.csv"
RUTA_X_PRUEBA = "data/processed/X_test_scaled.csv"
RUTA_Y_ENTRENAMIENTO = "data/processed/y_train.csv"
RUTA_Y_PRUEBA = "data/processed/y_test.csv"
COLUMNA_OBJETIVO = "stroke"
COLUMNAS_NUMERICAS = ["age", "avg_glucose_level", "bmi"]

ESCALAR_AQUI = False  # True solo si los datos NO vienen ya normalizados
USAR_SMOTE = True     # False si el equipo ya balanceo el entrenamiento antes
# ---------------------------------------------------------------------------


def crear_modelo(k):
    pasos = []
    if ESCALAR_AQUI:
        # Normaliza solo las columnas numericas (KNN usa distancias)
        pasos.append(("escalador", ColumnTransformer(
            [("numericas", StandardScaler(), COLUMNAS_NUMERICAS)], remainder="passthrough"
        )))
    if USAR_SMOTE:
        # SMOTE va dentro del pipeline para que solo se aplique a datos de entrenamiento
        pasos.append(("smote", SMOTE(random_state=42)))
    pasos.append(("knn", KNeighborsClassifier(n_neighbors=k)))
    return Pipeline(pasos)


def main():
    X_entrenamiento = pd.read_csv(RUTA_X_ENTRENAMIENTO)
    y_entrenamiento = pd.read_csv(RUTA_Y_ENTRENAMIENTO)[COLUMNA_OBJETIVO]
    X_prueba = pd.read_csv(RUTA_X_PRUEBA)
    y_prueba = pd.read_csv(RUTA_Y_PRUEBA)[COLUMNA_OBJETIVO]

    # Probamos varios valores de k y nos quedamos con el mejor (segun f1)
    validacion = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    mejor_k = 5
    mejor_puntaje = 0
    for k in [5, 11, 21, 31, 41]:
        puntaje = cross_val_score(
            crear_modelo(k), X_entrenamiento, y_entrenamiento, cv=validacion, scoring="f1"
        ).mean()
        print("k =", k, "-> f1 =", round(puntaje, 4))
        if puntaje > mejor_puntaje:
            mejor_puntaje = puntaje
            mejor_k = k

    print("Mejor k:", mejor_k)

    # Entrenamos el modelo final con el mejor k
    modelo = crear_modelo(mejor_k)
    modelo.fit(X_entrenamiento, y_entrenamiento)

    # Evaluamos con los datos de prueba
    predicciones = modelo.predict(X_prueba)
    metricas = {
        "mejor_k": mejor_k,
        "accuracy": float(accuracy_score(y_prueba, predicciones)),
        "precision": float(precision_score(y_prueba, predicciones)),
        "recall": float(recall_score(y_prueba, predicciones)),
        "f1": float(f1_score(y_prueba, predicciones)),
    }
    print(metricas)

    with open("reports/metricas_knn.json", "w") as archivo:
        json.dump(metricas, archivo, indent=2)

    # Matriz de confusion (sirve para la visualizacion del dashboard)
    ConfusionMatrixDisplay.from_predictions(y_prueba, predicciones)
    plt.title("Matriz de confusion - KNN")
    plt.savefig("reports/matriz_confusion_knn.png")

    joblib.dump(modelo, "models/knn.joblib")


if __name__ == "__main__":
    main()
