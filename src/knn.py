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

RUTA_X_ENTRENAMIENTO = "data/processed/X_train_scaled.csv"
RUTA_X_PRUEBA = "data/processed/X_test_scaled.csv"
RUTA_Y_ENTRENAMIENTO = "data/processed/y_train.csv"
RUTA_Y_PRUEBA = "data/processed/y_test.csv"
COLUMNA_OBJETIVO = "stroke"
COLUMNAS_NUMERICAS = ["age", "avg_glucose_level", "bmi"]

# Top 14 variables seleccionadas en feature_selection.ipynb
COLUMNAS_SELECCIONADAS = [
    "age", "avg_glucose_level", "bmi", "heart_disease", "bmi_missing",
    "ever_married", "child", "hypertension", "self_employed",
    "no_smoking_info", "quit_smoking", "never_smoked", "smokes", "urban"
]

ESCALAR_AQUI = False
USAR_SMOTE = True


def crear_modelo(k):
    pasos = []
    if ESCALAR_AQUI:
        pasos.append(("escalador", ColumnTransformer(
            [("numericas", StandardScaler(), COLUMNAS_NUMERICAS)], remainder="passthrough"
        )))
    if USAR_SMOTE:
        pasos.append(("smote", SMOTE(random_state=42)))
    pasos.append(("knn", KNeighborsClassifier(n_neighbors=k)))
    return Pipeline(pasos)


def main():
    # Filtramos ambos conjuntos con COLUMNAS_SELECCIONADAS
    X_entrenamiento = pd.read_csv(RUTA_X_ENTRENAMIENTO)[COLUMNAS_SELECCIONADAS]
    y_entrenamiento = pd.read_csv(RUTA_Y_ENTRENAMIENTO)[COLUMNA_OBJETIVO]
    X_prueba = pd.read_csv(RUTA_X_PRUEBA)[COLUMNAS_SELECCIONADAS]
    y_prueba = pd.read_csv(RUTA_Y_PRUEBA)[COLUMNA_OBJETIVO]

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

    modelo = crear_modelo(mejor_k)
    modelo.fit(X_entrenamiento, y_entrenamiento)

    predicciones = modelo.predict(X_prueba)
    metricas = {
        "mejor_k": mejor_k,
        "num_features": len(COLUMNAS_SELECCIONADAS),  
        "accuracy": float(accuracy_score(y_prueba, predicciones)),
        "precision": float(precision_score(y_prueba, predicciones)),
        "recall": float(recall_score(y_prueba, predicciones)),
        "f1": float(f1_score(y_prueba, predicciones)),
    }
    print(metricas)

    with open("reports/metricas_knn.json", "w") as archivo:
        json.dump(metricas, archivo, indent=2)

    ConfusionMatrixDisplay.from_predictions(y_prueba, predicciones)
    plt.title("Matriz de confusion - KNN (14 features)")
    plt.savefig("reports/matriz_confusion_knn.png")
    plt.close()

    joblib.dump(modelo, "models/knn.joblib")


if __name__ == "__main__":
    main()