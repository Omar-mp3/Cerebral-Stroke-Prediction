import os
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.ensemble import ExtraTreesRegressor

RENAME_MAP = {
    "gender_Female": "female",
    "gender_Male": "male",
    "gender_Other": "other",
    "work_type_Govt_job": "govt_job",
    "work_type_Never_worked": "never_worked",
    "work_type_Private": "private_job",
    "work_type_Self-employed": "self_employed",
    "work_type_children": "child",
    "Residence_type_Rural": "rural",
    "Residence_type_Urban": "urban",
    "smoking_status_formerly smoked": "quit_smoking",
    "smoking_status_never smoked": "never_smoked",
    "smoking_status_smokes": "smokes",
    "smoking_status_no_smoking_info": "no_smoking_info"
}

NUM_FEATURES = ["age", "avg_glucose_level", "bmi"]

CATEGORICAL_COLS = ["gender", "work_type", "Residence_type", "smoking_status"]

def main():
    # leer datos 
    raw = pd.read_csv("data/raw/dataset.csv")

    #agregar categoría de bmi faltante
    raw["bmi_missing"] = raw["bmi"].isna().astype(int)

    #mapear estatus marital a binario
    raw["ever_married"] = raw["ever_married"].map({"Yes": 1, "No": 0})

    #agregar categoría para NaN de smoking status
    raw["smoking_status"] = raw["smoking_status"].fillna("no_smoking_info")

    #Separar features (X) y target (y), eliminando 'id'
    X = raw.drop(columns=["id", "stroke"])
    y = raw["stroke"]

    #Train / Test Split estratificado (antes de cualquier fit)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    X_train_cat = pd.DataFrame(
        encoder.fit_transform(X_train[CATEGORICAL_COLS]),
        columns=encoder.get_feature_names_out(CATEGORICAL_COLS),
        index=X_train.index
    )
    X_test_cat = pd.DataFrame(
        encoder.transform(X_test[CATEGORICAL_COLS]),
        columns=encoder.get_feature_names_out(CATEGORICAL_COLS),
        index=X_test.index
    )

    X_train_prep = pd.concat([X_train.drop(columns=CATEGORICAL_COLS), X_train_cat], axis=1)
    X_test_prep = pd.concat([X_test.drop(columns=CATEGORICAL_COLS), X_test_cat], axis=1)

    imputer = IterativeImputer(
        estimator=ExtraTreesRegressor(n_estimators=50, random_state=42, n_jobs=-1),
        min_value=10,
        max_value=100,
        random_state=42
    )

    X_train_imputed = pd.DataFrame(
        imputer.fit_transform(X_train_prep),
        columns=X_train_prep.columns,
        index=X_train_prep.index
    )
    
    X_test_imputed = pd.DataFrame(
        imputer.transform(X_test_prep),
        columns=X_test_prep.columns,
        index=X_test_prep.index
    )

    X_train_imputed = X_train_imputed.rename(columns=RENAME_MAP)
    X_test_imputed = X_test_imputed.rename(columns=RENAME_MAP)


    # Tratamiento de Outliers en BMI
    # Justificación: Evitamos perder registros positivos de 'stroke' y acota valores extremos (>60) mientras conserva los niveles altos de glucosa por ser clínicamente relevantes (diabetes).
    bmi_upper_cap = X_train_imputed["bmi"].quantile(0.99)
    bmi_lower_cap = X_train_imputed["bmi"].quantile(0.01)

    X_train_clean = X_train_imputed.copy()
    X_test_clean = X_test_imputed.copy()

    X_train_clean["bmi"] = X_train_clean["bmi"].clip(lower=bmi_lower_cap, upper=bmi_upper_cap)
    X_test_clean["bmi"] = X_test_clean["bmi"].clip(lower=bmi_lower_cap, upper=bmi_upper_cap)


    # Estandarización (Z-score)
    # Justificación: Necesario para algoritmos basados en distancias o gradiente que utilizaremos mas adelante
    scaler = StandardScaler()

    X_train_scaled = X_train_clean.copy()
    X_test_scaled = X_test_clean.copy()

    X_train_scaled[NUM_FEATURES] = scaler.fit_transform(X_train_clean[NUM_FEATURES])
    X_test_scaled[NUM_FEATURES] = scaler.transform(X_test_clean[NUM_FEATURES])

    os.makedirs("data/processed", exist_ok=True)

    X_train_clean.to_csv("data/processed/X_train_clean.csv", index=False)
    X_test_clean.to_csv("data/processed/X_test_clean.csv", index=False)
    X_train_scaled.to_csv("data/processed/X_train_scaled.csv", index=False)
    X_test_scaled.to_csv("data/processed/X_test_scaled.csv", index=False)
    y_train.to_csv("data/processed/y_train.csv", index=False)
    y_test.to_csv("data/processed/y_test.csv", index=False)

    joblib.dump(scaler, "models/scaler.joblib")

if __name__ == '__main__':
    main()