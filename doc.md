# CREDIT RISK ANALISYS

## Predicción del Riesgo de Incumplimiento Crediticio mediante Machine Learning

**Proyecto de Ciencia de Datos**

**Versión:** 1.0

**Estado:** Planeación y Diseño

---

# Resumen Ejecutivo

La evaluación del riesgo crediticio es una de las actividades más importantes dentro de las instituciones financieras. Una decisión incorrecta puede generar pérdidas económicas significativas debido al incumplimiento de pagos por parte de los clientes.

El objetivo de este proyecto es desarrollar un modelo de clasificación capaz de estimar la probabilidad de incumplimiento crediticio utilizando información histórica de clientes. Para ello, se emplearán técnicas de Ciencia de Datos y Machine Learning siguiendo una metodología estructurada inspirada en CRISP-DM.

El proyecto contempla el análisis exploratorio de datos, la preparación del conjunto de datos, el entrenamiento de múltiples algoritmos de clasificación, la comparación de resultados, la interpretación de los hallazgos y el despliegue del modelo mediante una aplicación interactiva.

---

# 1. Introducción

El crecimiento de los servicios financieros ha incrementado la necesidad de mecanismos más precisos para evaluar el riesgo asociado a la concesión de créditos.

Tradicionalmente, muchas instituciones utilizan reglas de negocio y criterios estadísticos para determinar si un cliente es apto para recibir financiamiento. Sin embargo, el aumento en la disponibilidad de datos históricos permite utilizar algoritmos de Machine Learning para mejorar la capacidad predictiva y apoyar la toma de decisiones.

Este proyecto busca demostrar cómo un modelo supervisado puede identificar patrones asociados al incumplimiento crediticio y generar predicciones útiles para la evaluación de riesgo.

---

# 2. Motivación

La principal motivación de este proyecto es reproducir un caso de uso real dentro del sector financiero.

Desde la perspectiva de negocio, una predicción temprana del riesgo permite:

* Reducir pérdidas económicas.
* Mejorar la calidad de la cartera de crédito.
* Disminuir el riesgo de incumplimiento.
* Optimizar los procesos de aprobación.
* Apoyar la toma de decisiones basada en datos.

Desde la perspectiva técnica, el proyecto permite aplicar conocimientos de:

* Estadística.
* Análisis exploratorio de datos.
* Ingeniería de características.
* Aprendizaje supervisado.
* Evaluación de modelos.
* Interpretabilidad.
* Despliegue de soluciones analíticas.

---

# 3. Contexto de Negocio

Supongamos una institución financiera que recibe miles de solicitudes de crédito cada mes.

La organización desea responder la siguiente pregunta:

> ¿Existe evidencia suficiente en los datos históricos para identificar clientes con alta probabilidad de incumplimiento antes de otorgar un crédito?

Responder esta pregunta permitiría mejorar la gestión del riesgo y optimizar la asignación de recursos financieros.

---

# 4. Problema de Negocio

El incumplimiento crediticio representa una fuente importante de pérdidas para las entidades financieras.

Las decisiones incorrectas pueden ocasionar:

* Incremento de cartera vencida.
* Pérdidas económicas.
* Incremento del riesgo financiero.
* Deterioro de indicadores operativos.

Por ello, se requiere un mecanismo automatizado capaz de identificar patrones de riesgo utilizando información histórica de clientes.

---

# 5. Pregunta de Investigación

¿Es posible predecir el incumplimiento crediticio utilizando variables financieras y demográficas mediante algoritmos de Machine Learning?

---

# 6. Objetivo General

Desarrollar un modelo predictivo capaz de estimar la probabilidad de incumplimiento crediticio utilizando técnicas de clasificación supervisada.

---

# 7. Objetivos Específicos

* Comprender la estructura y calidad del conjunto de datos.
* Realizar análisis exploratorio de datos.
* Preparar y transformar las variables.
* Construir múltiples modelos de clasificación.
* Comparar el desempeño de los algoritmos.
* Interpretar los factores más relevantes.
* Implementar una aplicación para realizar predicciones.
* Documentar los resultados obtenidos.

---

# 8. Hipótesis

## Hipótesis Nula (H₀)

Las variables disponibles en el conjunto de datos no contienen información suficiente para predecir significativamente el incumplimiento crediticio.

## Hipótesis Alternativa (H₁)

Las variables disponibles contienen información suficiente para construir un modelo capaz de predecir el incumplimiento crediticio con un desempeño superior al azar.

---

# 9. Alcance

El proyecto contempla:

* Análisis exploratorio.
* Limpieza de datos.
* Construcción de modelos.
* Comparación de algoritmos.
* Interpretación de resultados.
* Aplicación en Streamlit.

El proyecto no contempla:

* Deep Learning.
* MLOps.
* Kubernetes.
* Sistemas distribuidos.
* Integración con sistemas bancarios reales.
* Monitoreo en producción.

---

# 10. Dataset

## Fuente

Give Me Some Credit Dataset.

Dataset ampliamente utilizado para problemas de clasificación relacionados con riesgo crediticio.

## Tipo de problema

Clasificación binaria.

## Variable objetivo

### SeriousDlqin2yrs

* 0 = Cliente sin incumplimiento.
* 1 = Cliente con incumplimiento.

---

# 11. Descripción General de Variables

El conjunto de datos contiene variables relacionadas con:

### Información demográfica

* Edad.

### Información financiera

* Ingreso mensual.
* Razón deuda-ingreso.
* Líneas de crédito.

### Historial crediticio

* Retrasos de pago.
* Número de créditos.
* Número de dependientes.

---

# 12. Herramientas Tecnológicas

## Lenguaje

Python 3

## Librerías

* pandas
* NumPy
* matplotlib
* scikit-learn
* XGBoost
* joblib
* Streamlit

## Entorno

* Jupyter Notebook
* Visual Studio Code
* Git
* GitHub

---

# 13. Metodología

Se seguirá una metodología inspirada en CRISP-DM.

El proyecto será desarrollado en tres fases principales.

---

# FASE 1

# Comprensión y Preparación de Datos

## Objetivo

Comprender el dataset y generar un conjunto de datos listo para modelado.

---

## Actividades

### Carga de datos

* Lectura del dataset.
* Inspección inicial.

### Calidad de datos

* Valores faltantes.
* Duplicados.
* Tipos de datos.

### Análisis exploratorio

* Distribuciones.
* Correlaciones.
* Outliers.
* Balance de clases.

### Preparación

* Limpieza.
* Transformaciones.
* División Train/Test.

---

## Entregables

* Dataset limpio.
* Notebook EDA.
* Informe exploratorio.

---

# FASE 2

# Modelado y Evaluación

## Objetivo

Entrenar y comparar distintos modelos de clasificación.

---

# Selección de Algoritmos

Para evitar sesgos derivados de utilizar un único algoritmo, se entrenarán tres modelos con características distintas.

---

## Modelo 1

### Regresión Logística

Se utilizará como modelo base.

Ventajas:

* Interpretabilidad.
* Simplicidad.
* Rapidez.

---

## Modelo 2

### Random Forest

Modelo basado en árboles de decisión.

Ventajas:

* Captura relaciones no lineales.
* Menor sensibilidad al ruido.
* Interpretación mediante importancia de variables.

---

## Modelo 3

### XGBoost

Modelo basado en Gradient Boosting.

Ventajas:

* Alto desempeño predictivo.
* Capacidad para modelar patrones complejos.
* Amplio uso industrial.

---

# Estrategia Experimental

Todos los algoritmos serán entrenados utilizando:

* Mismo dataset.
* Mismo conjunto de entrenamiento.
* Mismo conjunto de prueba.
* Mismas variables predictoras.

Esto permitirá una comparación justa y reproducible.

---

# Métricas de Evaluación

Se utilizarán múltiples métricas para analizar el comportamiento de cada algoritmo.

## Accuracy

Porcentaje de predicciones correctas.

## Precision

Capacidad de evitar falsos positivos.

## Recall

Capacidad de detectar clientes realmente riesgosos.

## F1 Score

Balance entre Precision y Recall.

## ROC-AUC

Capacidad discriminatoria global.

## Matriz de Confusión

Distribución de errores y aciertos.

---

# Comparación de Modelos

Los resultados serán organizados en:

* Tablas comparativas.
* Curvas ROC.
* Matrices de confusión.
* Ranking de desempeño.

---

# Selección del Modelo Final

La selección considerará:

* Desempeño predictivo.
* Robustez.
* Interpretabilidad.
* Facilidad de implementación.

No necesariamente se elegirá el algoritmo con mayor Accuracy.

---

# FASE 3

# Interpretación y Despliegue

## Objetivo

Transformar el modelo en una herramienta utilizable.

---

# Interpretación

Se analizará:

* Importancia de variables.
* Variables más influyentes.
* Relación entre variables y riesgo.

---

# Aplicación

Se desarrollará una aplicación utilizando Streamlit.

La aplicación permitirá:

* Ingresar datos de un cliente.
* Obtener una probabilidad de incumplimiento.
* Visualizar el nivel de riesgo.

---

# Estructura del Repositorio

credit-default-predictor/

data/

notebooks/

src/

models/

app/

images/

README.md

requirements.txt

---

# Resultados Esperados

Se espera obtener:

* Un modelo funcional.
* Comparación objetiva de algoritmos.
* Identificación de factores de riesgo.
* Aplicación desplegable.
* Repositorio profesional documentado.

---

# Hallazgos

Esta sección será completada durante el desarrollo.

Se documentarán:

* Patrones encontrados.
* Variables relevantes.
* Comportamiento de los algoritmos.
* Limitaciones observadas.

---

# Riesgos y Limitaciones

* Posible desbalance entre clases.
* Calidad limitada del dataset.
* Variables ausentes respecto a escenarios reales.
* Riesgo de sobreajuste.
* Generalización limitada a otros contextos financieros.

---

# Consideraciones Éticas

Los modelos predictivos de riesgo deben utilizarse como herramientas de apoyo y no como sustitutos absolutos de la toma de decisiones humanas.

Es importante considerar:

* Sesgos presentes en los datos.
* Transparencia de las predicciones.
* Interpretabilidad del modelo.
* Uso responsable de la información financiera.

---

# Conclusiones

Al finalizar el proyecto se evaluará si la evidencia obtenida permite rechazar la hipótesis nula y confirmar que los datos disponibles contienen información suficiente para predecir el incumplimiento crediticio.

Asimismo, se analizará cuál de los algoritmos evaluados ofrece el mejor equilibrio entre desempeño, interpretabilidad y viabilidad de implementación.

Los resultados servirán como evidencia del potencial de las técnicas de Machine Learning para apoyar procesos de evaluación de riesgo en entornos financieros.
