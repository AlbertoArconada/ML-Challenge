# ML Challenge: Spaceship Titanic

Trabajo de la actividad 1 («ML challenge») del módulo de Machine Learning del Máster Universitario en Inteligencia Artificial de la Universidad Europea de Valencia. Grupo 6.

Resolvemos el reto [Spaceship Titanic](https://www.kaggle.com/competitions/spaceship-titanic) de Kaggle: a partir de los datos de los pasajeros de una nave, hay que predecir cuáles fueron transportados a otra dimensión. Es un problema de clasificación binaria.

## Resultado

El modelo final es un Gradient Boosting (`HistGradientBoostingClassifier`):

- **81,1 % de accuracy** en nuestro test local (ROC-AUC de 0,909).
- **0,8071** en la clasificación de Kaggle.

## Estructura

```
data/        train.csv y test.csv de Kaggle
notebooks/   los cuatro notebooks del trabajo
results/     figuras, métricas, datos preparados, modelos y envío a Kaggle
```

## Notebooks

Se ejecutan en orden, porque cada uno usa lo que guarda el anterior en `results/`:

1. `01_eda.ipynb`: el problema y la exploración de los datos.
2. `02_modelos.ipynb`: preprocesamiento, comparación de modelos y K-means.
3. `03_optimizacion.ipynb`: búsqueda de hiperparámetros, comprobación de fuga por grupos y curva de aprendizaje.
4. `04_evaluacion.ipynb`: evaluación final, análisis de errores y conclusiones. En un anexo genera el envío a Kaggle (`results/submission.csv`).

## Cómo ejecutarlo

1. Instalar las librerías: `pip install -r requirements.txt`
2. Abrir los notebooks de la carpeta `notebooks/` y ejecutarlos del 01 al 04.

Usamos la semilla 42 en todo lo que tiene azar. Los resultados se obtuvieron con Python 3.14, pandas 3.1, numpy 2.5, scikit-learn 1.9, matplotlib 3.11 y seaborn 0.13. Con otras versiones las cifras pueden variar ligeramente.
