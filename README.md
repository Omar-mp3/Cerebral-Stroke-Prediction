# Cerebral-Stroke-Prediction

## Introducción

Un Accidente Cerebrovascular (en inglés Cerebral Stroke), es una emergencia médica que ocurre cuando el flujo de sangre hacia una parte del cerebro se ve reducido o bloqueado, o cuando se revienta un vaso sanguíneo. 
Nuestra investigación se centra en averiguar si es posible predecir con precisión mediante distintos algoritmos de análisis de datos la probabilidad de que una persona sufra de un Accidente Cerebrovascular. 

Para esto, se rescató desde Kaggle el dataset ‘Cerebral Stroke Prediction-Imbalanced Dataset’. Este dataset funge como suplemento de datos del artículo *A hybrid machine learning approach to cerebral stroke prediction based on imbalance medical dataset*, el cual indica que los datos provienen de HealthData.gov y tienen una naturaleza desbalanceada, con 11 columnas y tan solo 783 ocurrencias de EVCs de un total de 43000 líneas, lo que representa tan sólo el 1.18% del total.

## Análisis Ético

El conjunto de datos (~43,000 registros) proviene de Kaggle y su origen se remonta al estudio de Liu, Fan y Wu (2019), aunque no se especifica el hospital, país ni protocolo clínico original de recolección. Esta limitación implica que los patrones aprendidos reflejan únicamente esa cohorte y no deben generalizarse directamente a otras poblaciones locales.

### Principios de Bioética (Beauchamp y Childress)

* **Autonomía:** Aunque no se dispone de los registros directos del consentimiento informado original, se asume que la recolección cumplió con los estándares éticos correspondientes al provenir de una publicación científica arbitrada.
* **Beneficencia:** El proyecto tiene un enfoque estrictamente académico orientado a la prevención primaria y evaluación temprana del riesgo de Accidente Cerebrovascular (ACV). Queda descartado cualquier uso destinado a discriminar pacientes, negar coberturas o encarecer seguros médicos.
* **No maleficencia:** Los modelos desarrollados no sustituyen el criterio médico ni constituyen diagnósticos definitivos; se busca evitar falsas alarmas, estrés innecesario, estudios invasivos injustificados o la omisión de casos de riesgo real.
* **Justicia:** El análisis se centra exclusivamente en variables clínicas relevantes, excluyendo factores socioeconómicos o de origen geográfico para evitar sesgos discriminatorios en las predicciones.

### Marco Ético de Investigación Clínica (Ezequiel Emanuel)

| Principio | Aplicación en el proyecto |
| :--- | :--- |
| **Valor social y científico** | Aporta evidencia académica sobre patrones asociados a la prevención temprana de ACV. |
| **Validez científica** | Emplea metodologías de análisis y modelado adecuadas para explorar la estructura y patrones de los datos. |
| **Selección justa** | Utiliza un repositorio público y trazable (Kaggle / Liu et al., 2019), reconociendo la falta de contexto demográfico de origen. |
| **Riesgo-beneficio favorable** | Mitiga el riesgo de malinterpretación clínica delimitando claramente el alcance exploratorio y no diagnóstico del modelo. |
| **Revisión independiente** | Sujeto a evaluación y retroalimentación académica por parte del docente de la asignatura. |
| **Consentimiento informado** | Se respalda en la trazabilidad científica de la fuente original, evitando datos de procedencia ilícita o no verificada. |
| **Respeto a los participantes** | Prioriza la privacidad, integridad y bienestar de los sujetos representados en el estudio. |


## Reproducir el proyecto

```bash
# Desde la carpeta raíz
dvc repro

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

## Referencias
- Liu, Tianyu; Fan, Wenhui; Wu, Cheng (2019), “Data for: A hybrid machine learning approach to cerebral stroke prediction based on imbalanced medical-datasets”, Mendeley Data, V1, doi: 10.17632/x8ygrw87jw.1
- https://www.kaggle.com/datasets/shashwatwork/cerebral-stroke-predictionimbalaced-dataset/data
