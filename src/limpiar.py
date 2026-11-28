import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

COLUMNS = [
    "id",
    "age",
    "hypertension",
    "heart_disease",
    "ever_married",
    "avg_glucose_level",
    "bmi",
    "stroke",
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
    "smokes",
    "no_smoking_info"
]


CATEGORICAL_COLS = ["gender", "work_type", "Residence_type", "smoking_status"]

IMPUTATION_COLS = ['age', 'avg_glucose_level', 'bmi']


def main():
    raw = pd.read_csv("data/raw/dataset.csv")

    oneHot = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    encoded = oneHot.fit_transform(raw[CATEGORICAL_COLS])
    encoded_df = pd.DataFrame(encoded, columns=oneHot.get_feature_names_out(), index=raw.index)

    data = pd.concat([raw.drop(columns=CATEGORICAL_COLS), encoded_df], axis=1)

    data["ever_married"] = data["ever_married"].map({"Yes": 1, "No": 0})

    data.columns = COLUMNS

    data["bmi_missing"] = data["bmi"].isna().astype(int)

    imputer = IterativeImputer(random_state=42, min_value=10, max_value=100)
    data[IMPUTATION_COLS] = imputer.fit_transform(data[IMPUTATION_COLS])

    data = data.drop(columns=["id"])
    data.to_csv("data/processed/clean.csv", index=False)




if __name__ == '__main__':
    main()