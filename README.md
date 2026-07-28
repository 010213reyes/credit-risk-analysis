Análisis de Riesgo Crediticio


1. Descripción general del proyecto
Título: Predicción de incumplimiento de pago en tarjetas de crédito
Objetivo: Desarrollar un modelo de clasificación que prediga si un cliente incumplirá su pago el próximo mes, utilizando datos históricos de clientes de una entidad financiera taiwanesa.
Alcance: Análisis exploratorio, preprocesamiento, entrenamiento y comparación de tres algoritmos de machine learning, con entrega de un informe final y recomendaciones de negocio.

2. Contexto y problema de negocio
Las instituciones financieras enfrentan pérdidas significativas por clientes que no cumplen con sus obligaciones de pago. Una evaluación precisa del riesgo crediticio permite:

Aprobar créditos de manera más segura.

Ajustar tasas de interés según el perfil de riesgo.

Optimizar la gestión de cobranza.

Reducir la morosidad y el capital en riesgo.

El dataset proviene de un estudio real publicado en el UCI Machine Learning Repository, y contiene información de 30.000 clientes con 23 variables predictoras.

3. Fuente de datos
Nombre: Default of Credit Card Clients Dataset

URL: UCI ML Repository

Formato: Archivo Excel (.xls) con dos hojas, usaremos la primera.

Tamaño: 30.000 registros, 24 columnas (incluida la variable objetivo).

Variables principales:

Variable	Descripción
ID	Identificador único del cliente
LIMIT_BAL	Monto del crédito otorgado (en dólares taiwaneses)
SEX	1 = masculino, 2 = femenino
EDUCATION	1 = posgrado, 2 = universitario, 3 = secundaria, 4 = otros
MARRIAGE	1 = casado, 2 = soltero, 3 = otros
AGE	Edad en años
PAY_0 a PAY_6	Estado de pago de los últimos 6 meses (0 = pago puntual, 1 = retraso 1 mes, 2 = retraso 2 meses, ..., 8 = retraso 8 meses, 9 = retraso ≥ 9 meses)
BILL_AMT1 a BILL_AMT6	Monto facturado en cada uno de los últimos 6 meses
PAY_AMT1 a PAY_AMT6	Monto pagado en cada uno de los últimos 6 meses
default.payment.next.month	Variable objetivo: 1 = incumplió el próximo mes, 0 = no incumplió
4. Hipótesis de investigación
H0 (Hipótesis nula): No existe relación significativa entre las características de los clientes y la probabilidad de incumplimiento de pago; un modelo predictivo no superará el rendimiento de un clasificador aleatorio (AUC-ROC ≈ 0.5).

H1 (Hipótesis alternativa): Existe una relación significativa; al menos un modelo de machine learning podrá predecir el incumplimiento con un AUC-ROC > 0.7, lo que demostraría utilidad práctica.


5- Objetivos
5.1- Objetivo general
Construir y comparar tres modelos de clasificación para predecir el incumplimiento de pago, seleccionando el mejor en función de métricas de rendimiento y su interpretabilidad para el negocio.

5.2. Objetivos específicos
Realizar un análisis exploratorio de datos (EDA) que incluya:

Estadísticas descriptivas de todas las variables.

Visualización de distribuciones y relaciones.

Detección de valores atípicos y datos faltantes.

Análisis de correlación entre variables y con la variable objetivo.

Preprocesar los datos:

Renombrar columnas para mayor claridad.

Codificar variables categóricas (si es necesario).

Escalar variables numéricas.

Dividir en conjuntos de entrenamiento (80 %) y prueba (20 %) con estratificación.

Entrenar tres algoritmos:

Regresión Logística (baseline interpretable).

Random Forest (ensemble robusto).

XGBoost (gradient boosting de alto rendimiento).

Optimizar hiperparámetros mediante búsqueda en cuadrícula con validación cruzada de 5 folds.

Evaluar los modelos con las métricas: Accuracy, Precision, Recall, F1-Score, AUC-ROC y matriz de confusión.

Analizar la importancia de características en los modelos basados en árboles.

Extraer conclusiones, contrastar hipótesis y generar recomendaciones de negocio.

6. Metodología (adaptación de CRISP-DM)
Fase	Descripción
1. Comprensión del negocio	Definición del problema, identificación de métricas de éxito (AUC, Recall).
2. Comprensión de los datos	Exploración inicial, análisis de calidad, formulación de hipótesis.
3. Preparación de datos	Limpieza, transformaciones, escalado, división train/test.
4. Modelado	Entrenamiento con validación cruzada y ajuste de hiperparámetros.
5. Evaluación	Comparación de métricas, curvas ROC, importancia de variables.
6. Despliegue (conclusiones)	Interpretación de resultados y recomendaciones para la toma de decisiones.
7. Estructura de carpetas y archivos del proyecto

credit-risk-analysis/
├── .gitignore
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_EDA_and_Preprocessing.ipynb
│   ├── 02_Modeling_and_Evaluation.ipynb
│   └── 03_Results_and_Conclusions.ipynb
├── data/
│   └── default_of_credit_card_clients.xls
├── models/               (opcional, para guardar modelos entrenados)
└── docs/                 (documentación adicional)



8. Instrucciones detalladas por notebook
8.1. Notebook 1: 01_EDA_and_Preprocessing.ipynb
8.1.1. Contenido narrativo (Markdown)
Título: Análisis Exploratorio y Preprocesamiento

Contexto: Presentación del problema, fuentes, variables y objetivos de este notebook.

Hipótesis: Repetir H0 y H1.

Plan de trabajo: Pasos a seguir.

8.1.2. Celdas de código esperadas
Importación de librerías:

python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
%matplotlib inline
Carga de datos:

python
df = pd.read_excel('../data/default_of_credit_card_clients.xls', header=1)
df.head()
Descripción del dataset:

df.info(), df.describe(), df.shape.

Verificar valores nulos (df.isnull().sum()).

Análisis de la variable objetivo:

Conteo y porcentaje de clases (value_counts(normalize=True)).

Gráfico de barras.

Análisis univariante:

Histogramas para todas las variables numéricas.

Boxplots para detectar outliers (p.ej., LIMIT_BAL, AGE, montos de pago).

Análisis bivariante:

Matriz de correlación con mapa de calor.

Relación entre variables clave y la variable objetivo (usar boxplots o violin plots).

Preprocesamiento:

Renombrar columnas: 'default payment next month' → 'default'.

Codificación de variables categóricas: SEX, EDUCATION, MARRIAGE (usar one-hot o label encoding, según decisión).

Escalado de características numéricas con StandardScaler.

División en X (predictores) e y (objetivo).

Separación en entrenamiento y prueba con train_test_split (test_size=0.2, random_state=42, stratify=y).

Guardado de datos procesados:

python
import joblib
joblib.dump((X_train, X_test, y_train, y_test), '../data/processed_data.pkl')
joblib.dump(scaler, '../data/scaler.pkl')
8.1.3. Visualizaciones requeridas
Histogramas generales.

Boxplots de variables con posibles outliers.

Mapa de calor de correlaciones.

Gráfico de barras de la variable objetivo.

(Opcional) Pairplot de variables más relevantes.

8.2. Notebook 2: 02_Modeling_and_Evaluation.ipynb
8.2.1. Contenido narrativo (Markdown)
Título: Entrenamiento y Evaluación de Modelos

Contexto: Se cargan los datos preprocesados y se procede a entrenar los tres modelos.

Explicación de cada algoritmo: Ventajas y desventajas en este contexto.

8.2.2. Celdas de código esperadas
Importaciones:

python
import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
Carga de datos procesados:

python
X_train, X_test, y_train, y_test = joblib.load('../data/processed_data.pkl')
Entrenamiento de Regresión Logística:

Modelo base sin ajuste o con ajuste simple.

Predicción y cálculo de métricas.

Mostrar AUC, Accuracy, Precision, Recall, F1.

Entrenamiento de Random Forest:

Definir grilla de hiperparámetros (ej. n_estimators, max_depth, min_samples_split).

GridSearchCV con scoring='roc_auc' y cv=5.

Mejor modelo, predicción y métricas.

Mostrar los mejores parámetros.

Entrenamiento de XGBoost:

Grilla similar (ej. n_estimators, max_depth, learning_rate, subsample).

GridSearchCV con los mismos criterios.

Mejor modelo, predicción y métricas.

Mostrar parámetros óptimos.

Comparación de métricas en tabla:

Crear DataFrame con los valores de cada modelo.

Incluir Accuracy, Precision, Recall, F1, AUC.

Visualizaciones comparativas:

Gráfico de barras de AUC por modelo.

Matrices de confusión para los tres modelos (subplots).

Guardar modelos (opcional):

python
joblib.dump(lr, '../models/logistic_regression.pkl')
joblib.dump(best_rf, '../models/random_forest.pkl')
joblib.dump(best_xgb, '../models/xgboost.pkl')
8.2.3. Visualizaciones requeridas
Barra de comparación de AUC.

Tres matrices de confusión lado a lado.

(Opcional) Curvas de aprendizaje o validación cruzada.

8.3. Notebook 3: 03_Results_and_Conclusions.ipynb
8.3.1. Contenido narrativo (Markdown)
Título: Resultados Finales y Conclusiones

Contexto: Se consolidan los hallazgos, se analiza la importancia de variables, se contrastan hipótesis y se ofrecen recomendaciones.

8.3.2. Celdas de código esperadas
Carga de modelos y datos:

Cargar los modelos guardados (o reentrenar si no se guardaron).

Cargar X_test, y_test.

Curvas ROC:

Para cada modelo, calcular falso positivo y verdadero positivo.

Graficar todas en una misma figura con la línea de referencia.

Importancia de características (Random Forest y XGBoost):

Obtener feature_importances_ de ambos.

Mostrar top 10 en gráficos de barras.

Comparar las variables más influyentes.

Análisis de errores:

Examinar los falsos positivos y falsos negativos (opcional).

Discutir posibles causas.

Contraste de hipótesis:

Concluir si se rechaza H0 (AUC > 0.7) y se acepta H1.

Justificar con resultados.

Conclusiones y recomendaciones:

Resumen de los resultados.

Identificación de las variables más relevantes.

Implicaciones para el negocio (ej. política de crédito, cobranza).

Limitaciones del estudio.

Trabajo futuro (más datos, ingeniería de atributos, redes neuronales, etc.).

8.3.3. Visualizaciones requeridas
Curvas ROC superpuestas.

Gráfico de importancia de variables (dos gráficos o uno combinado).

Tabla resumen de métricas finales.

9. Evaluación de los algoritmos
Se compararán los siguientes modelos:

Algoritmo	Tipo	Hiperparámetros a ajustar
Regresión Logística	Lineal	C (regularización), penalty (l1/l2), solver
Random Forest	Bagging	n_estimators, max_depth, min_samples_split, min_samples_leaf
XGBoost	Boosting	n_estimators, max_depth, learning_rate, subsample, colsample_bytree
Métricas principales:

AUC-ROC: Principal métrica para problemas desbalanceados.

Recall: Sensibilidad, importante para minimizar falsos negativos (clientes que incumplen y no se detectan).

Precision y F1: Equilibrio.

Accuracy: Solo como referencia.

10. Resultados esperados (hipótesis)
Escenario optimista: XGBoost supera AUC 0.78, Random Forest ~0.76, Logística ~0.72.

Variable más importante: Se espera que PAY_0 (estado de pago del mes más reciente) sea la más relevante.

Rechazo de H0: Se confirmará la relación entre las variables y el default.

11. Resultados obtenidos 
Esta sección se completará con los valores numéricos reales después de correr los notebooks.

## 📉 Resultados obtenidos

Después de entrenar y evaluar los tres modelos, se obtuvieron las siguientes métricas sobre el conjunto de prueba:

| Modelo | Accuracy | Precision | Recall | F1-Score | AUC-ROC |
|--------|----------|-----------|--------|----------|---------|
| **Regresión Logística** | 0.8078 | 0.6883 | 0.2396 | 0.3555 | **0.7076** |
| **Random Forest** | 0.8173 | 0.6667 | 0.3482 | 0.4574 | **0.7750** |
| **XGBoost** | 0.8188 | 0.6600 | 0.3730 | 0.4766 | **0.7779** |

### Análisis de resultados
- **Mejor modelo:** XGBoost alcanzó el AUC más alto (0.7779), superando a Random Forest (0.7750) y a la Regresión Logística (0.7076). Esto confirma que las relaciones entre las variables y el default no son completamente lineales, y que los métodos de ensemble capturan mejor la complejidad.
- **Recall:** XGBoost también obtuvo el mejor recall (0.3730), lo que significa que es el más sensible para detectar casos de default (importante para minimizar falsos negativos).
- **Precision:** La Regresión Logística tuvo la mejor precisión (0.6883), pero a costa de un recall mucho más bajo.
- **Desbalanceo de clases:** Los valores de recall son relativamente bajos (todos < 0.4) debido al desbalanceo inherente del dataset (~22% de default). Esto sugiere que se podría mejorar con técnicas de balanceo (SMOTE, sobremuestreo) en trabajos futuros.

### Conclusión principal
El modelo **XGBoost** es el más recomendado para este problema, ya que equilibra mejor la detección de incumplimientos (Recall) y la precisión general (AUC). Se sugiere implementarlo en un entorno productivo, monitoreando su desempeño y actualizándolo periódicamente.


12. Conclusiones finales (borrador)
El modelo XGBoost demostró ser el más efectivo para predecir el incumplimiento, con un AUC de X.XX.

Las variables de historial de pagos recientes son las que más influyen en el riesgo.

Se recomienda implementar el modelo en producción, monitoreando su desempeño y actualizándolo periódicamente.

El uso de este modelo podría reducir la tasa de morosidad en un Y% si se aplica en la aprobación de créditos.



13. Instalación y requisitos
Crear un entorno virtual e instalar:

bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost openpyxl joblib jupyter
Guardar en requirements.txt con pip freeze > requirements.txt.

14. Anexos
Enlace al dataset: UCI

Referencia bibliográfica: Yeh, I. C., & Lien, C. H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. Expert Systems with Applications, 36(2), 2473-2480.

15. Notas adicionales
El proyecto está diseñado para ejecutarse en un entorno local con Jupyter Lab.

Se recomienda mantener el control de versiones con Git y actualizar el README con los resultados finales.

Cualquier duda o desviación del plan debe documentarse en los propios notebooks.