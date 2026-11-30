# Cerebral-Stroke-Prediction

## Reproducir el proyecto

```bash
# Hacer dvc repro desde la raíz del proyecto para preprocesar los datos
dvc repro preprocess

# Entrenar los modelos
dvc repro knn
dvc repro arbol_desicion
dvc repro regresion_logistica
dvc repro kmeans

```

## Estructura del proyecto
```text
Cerebral-Stroke-Prediction/
├── data/
│   ├── processed/
|   └── raw/       
├── models/         
├── notebooks/
│   └── exploracion.ipynb         
├── reports/                
├── src/
|   └── preprocess.py
├── .dvcignore         
├── dvc.yaml               
└── README.md
```
