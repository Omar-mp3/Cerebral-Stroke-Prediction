import glob
import json
import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Predicción de Stroke", layout="centered")
st.title("Predicción de Riesgo de Stroke")
st.caption(
    "Dashboard conectado a KNN, Regresión Logística, Árbol de Decisión y K-Means."
)

COLUMNAS_3 = ["age", "avg_glucose_level", "bmi"]

COLUMNAS_14 = [
    "age",
    "avg_glucose_level",
    "bmi",
    "heart_disease",
    "bmi_missing",
    "ever_married",
    "child",
    "hypertension",
    "self_employed",
    "no_smoking_info",
    "quit_smoking",
    "never_smoked",
    "smokes",
    "urban",
]

COLUMNAS_21 = [
    "age",
    "hypertension",
    "heart_disease",
    "ever_married",
    "avg_glucose_level",
    "bmi",
    "bmi_missing",
    "female",
    "male",
    "other",
    "govt_job",
    "never_worked",
    "private_job",
    "self_employed",
    "child",
    "rural",
    "urban",
    "quit_smoking",
    "never_smoked",
    "no_smoking_info",
    "smokes",
]

NOMBRES_MODELOS = {
    "knn": "KNN (14 variables | Umbral 0.05)",
    "regresion_logistica": "Regresión Logística (Umbral 0.02)",
    "decision_tree": "Árbol de Decisión",
    "arbol_decision": "Árbol de Decisión",
    "kmeans": "K-Means (Clustering - 3 variables)",
}

INFO_CLUSTERS_DEFAULT = {
    "0": {"rate_%": 5.27, "nivel": "Riesgo Alto (~3x el promedio base)"},
    "1": {"rate_%": 0.06, "nivel": "Riesgo Muy Bajo"},
    "2": {"rate_%": 2.95, "nivel": "Riesgo Moderado-Alto"},
    "3": {"rate_%": 0.66, "nivel": "Riesgo Bajo"},
}


def escalar_numericas(edad, glucosa, bmi):
    if os.path.exists("models/scaler.joblib"):
        scaler = joblib.load("models/scaler.joblib")
        df_num = pd.DataFrame([[edad, glucosa, bmi]], columns=COLUMNAS_3)
        return scaler.transform(df_num)[0]
    return [
        (edad - 42.26) / 22.51,
        (glucosa - 104.30) / 42.91,
        (bmi - 27.98) / 7.16,
    ]


def cargar_artefacto(ruta):
    obj = joblib.load(ruta)
    umbral = None
    columnas = None
    if isinstance(obj, dict):
        umbral = obj.get("threshold", obj.get("umbral"))
        columnas = obj.get("features", obj.get("columns", obj.get("columnas")))
        obj = obj.get("model", obj.get("modelo", obj))
    return obj, umbral, columnas


def preparar_fila(modelo, base_dict, columnas_dict=None):
    df = pd.DataFrame([base_dict])
    if columnas_dict is not None:
        cols = list(columnas_dict)
    elif hasattr(modelo, "feature_names_in_"):
        cols = list(modelo.feature_names_in_)
    else:
        n_features = getattr(modelo, "n_features_in_", 21)
        if n_features == 3:
            cols = COLUMNAS_3
        elif n_features == 14:
            cols = COLUMNAS_14
        else:
            cols = COLUMNAS_21

    for col in cols:
        if col not in df.columns:
            df[col] = 0
    return df[cols]


# --- 1. PREDICCIÓN EN VIVO ---
st.header("1. Predicción en vivo")

modelos_disponibles = [
    m
    for m in sorted(glob.glob("models/*.joblib"))
    if "scaler" not in os.path.basename(m).lower()
]

ruta_modelo = st.selectbox(
    "Selecciona el modelo:",
    modelos_disponibles,
    format_func=lambda x: NOMBRES_MODELOS.get(
        os.path.basename(x).replace(".joblib", "").lower(),
        os.path.basename(x).replace(".joblib", "").upper(),
    ),
)

with st.form("form_prediccion"):
    c1, c2, c3 = st.columns(3)
    with c1:
        edad = st.number_input("Edad", min_value=0, max_value=110, value=55)
        glucosa = st.number_input(
            "Glucosa promedio", min_value=40.0, max_value=350.0, value=110.0
        )
        bmi = st.number_input(
            "IMC (BMI)", min_value=10.0, max_value=70.0, value=27.5
        )
        genero = st.selectbox("Género", ["Femenino", "Masculino", "Otro"])
    with c2:
        hipertension = st.selectbox("Hipertensión", ["No", "Sí"])
        cardiopatia = st.selectbox("Enfermedad cardíaca", ["No", "Sí"])
        casado = st.selectbox("¿Ha estado casado/a?", ["Sí", "No"])
        zona = st.selectbox("Zona", ["Urbana", "Rural"])
    with c3:
        empleo = st.selectbox(
            "Tipo de empleo",
            [
                "Privado",
                "Por cuenta propia",
                "Gobierno",
                "Nunca ha trabajado",
                "Menor / Niño",
            ],
        )
        tabaco = st.selectbox(
            "Tabaquismo", ["Nunca fumó", "Dejó de fumar", "Fuma", "Sin info"]
        )

    predecir = st.form_submit_button("Predecir", use_container_width=True)

if predecir and ruta_modelo:
    modelo, umbral_guardado, columnas_dict = cargar_artefacto(ruta_modelo)

    usa_sin_escalar = False
    if hasattr(modelo, "tree_") and len(modelo.tree_.threshold) > 0:
        usa_sin_escalar = float(modelo.tree_.threshold[0]) > 10.0

    if usa_sin_escalar:
        edad_in, glucosa_in, bmi_in = float(edad), float(glucosa), float(bmi)
    else:
        edad_in, glucosa_in, bmi_in = escalar_numericas(edad, glucosa, bmi)

    base = {
        "age": edad_in,
        "avg_glucose_level": glucosa_in,
        "bmi": bmi_in,
        "hypertension": 1 if hipertension == "Sí" else 0,
        "heart_disease": 1 if cardiopatia == "Sí" else 0,
        "ever_married": 1 if casado == "Sí" else 0,
        "bmi_missing": 0,
        "female": 1 if genero == "Femenino" else 0,
        "male": 1 if genero == "Masculino" else 0,
        "other": 1 if genero == "Otro" else 0,
        "private_job": 1 if empleo == "Privado" else 0,
        "self_employed": 1 if empleo == "Por cuenta propia" else 0,
        "govt_job": 1 if empleo == "Gobierno" else 0,
        "never_worked": 1 if empleo == "Nunca ha trabajado" else 0,
        "child": 1 if (empleo == "Menor / Niño" or edad < 18) else 0,
        "urban": 1 if zona == "Urbana" else 0,
        "rural": 1 if zona == "Rural" else 0,
        "no_smoking_info": 1 if tabaco == "Sin info" else 0,
        "quit_smoking": 1 if tabaco == "Dejó de fumar" else 0,
        "never_smoked": 1 if tabaco == "Nunca fumó" else 0,
        "smokes": 1 if tabaco == "Fuma" else 0,
    }

    datos = preparar_fila(modelo, base, columnas_dict)
    nombre_archivo = os.path.basename(ruta_modelo).lower()

    if hasattr(modelo, "predict_proba"):
        prob = float(modelo.predict_proba(datos)[0][1])

        if umbral_guardado is not None:
            umbral = umbral_guardado
        elif "regresion" in nombre_archivo or "logistic" in nombre_archivo:
            umbral = 0.02
        elif "knn" in nombre_archivo:
            umbral = 0.05
        else:
            umbral = 0.50

        pred = 1 if prob >= umbral else 0

        if pred == 1:
            st.error(
                f"Resultado: **Riesgo de Stroke detectado** (Probabilidad: {prob:.2%}"
                f" | Umbral: {umbral})"
            )
        else:
            st.success(
                "Resultado: **Sin riesgo inmediato de Stroke** (Probabilidad:"
                f" {prob:.2%} | Umbral: {umbral})"
            )
    else:
        cluster = str(int(modelo.predict(datos)[0]))
        info_c = INFO_CLUSTERS_DEFAULT.get(cluster, {})
        tasa = info_c.get("rate_%", "N/D")
        nivel = info_c.get("nivel", "")
        st.info(
            f"Segmentación K-Means: **Cluster {cluster}** — {nivel} (Tasa histórica"
            f" de stroke en este grupo: **{tasa}%**)"
        )

st.divider()

# --- 2. MÉTRICAS Y GRÁFICAS DE EVALUACIÓN ---
st.header("2. Comparación y evaluación de modelos")

filas_supervisados = []
datos_kmeans = None

for ruta in sorted(glob.glob("reports/metricas_*.json")):
    with open(ruta, "r", encoding="utf-8") as f:
        d = json.load(f)
    clave = (
        os.path.basename(ruta)
        .replace("metricas_", "")
        .replace(".json", "")
        .lower()
    )
    if "kmeans" in clave:
        datos_kmeans = d
    else:
        fila = {"Modelo": NOMBRES_MODELOS.get(clave, clave.upper())}
        for metrica in [
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "pr_auc",
        ]:
            if metrica in d:
                fila[metrica.upper()] = round(float(d[metrica]), 4)
        filas_supervisados.append(fila)

if filas_supervisados:
    st.subheader("Modelos Supervisados (Clasificación)")
    st.dataframe(
        pd.DataFrame(filas_supervisados).set_index("Modelo"),
        use_container_width=True,
    )

if datos_kmeans:
    st.subheader("Modelo No Supervisado (K-Means)")
    c1, c2, c3 = st.columns(3)
    c1.metric("Clusters (k)", datos_kmeans.get("k", 4))
    c2.metric("Silhouette Score", datos_kmeans.get("silhouette", 0.3673))
    c3.metric("Inercia", datos_kmeans.get("inertia", 34046.2))

    if "clusters" in datos_kmeans:
        df_clusters = pd.DataFrame.from_dict(
            datos_kmeans["clusters"], orient="index"
        )
        df_clusters.index.name = "Cluster"
        df_clusters.columns = ["Pacientes (n)", "Casos Stroke", "Tasa Stroke (%)"]
        st.dataframe(df_clusters, use_container_width=True)

imagenes = sorted(glob.glob("reports/*.png"))
if imagenes:
    st.subheader("Gráficas y Matrices de Confusión")
    cols = st.columns(min(len(imagenes), 3))
    for i, img in enumerate(imagenes):
        with cols[i % 3]:
            st.image(img, caption=os.path.basename(img), use_container_width=True)