# Resultados experimentales

## 1. Objetivo

Evaluar la capacidad de un modelo de aprendizaje profundo
para generar embeddings que permitan recuperar imágenes
de identidades no observadas durante el entrenamiento.

Se realizaron experimentos sobre dos datasets: uno
sintético y otro de fotografías de automóviles (Carvana).

En ambos casos se compararon los embeddings aprendidos
contra una línea base de comparación directa de píxeles.

## 2. Datos y protocolo experimental

Se utilizó un esquema de evaluación open-set, en el cual
las identidades del conjunto de prueba no aparecen en
los conjuntos de entrenamiento y validación.

La validación utiliza identidades conocidas, pero imágenes
diferentes de las utilizadas para entrenar.

Las identidades de prueba se dividen en gallery y query.

| Característica | Synthetic | Carvana |
|---|---:|---:|
| Identidades totales | 200 | 318 |
| Imágenes totales | 4000 | 5088 |
| Identidades de entrenamiento | 160 | 254 |
| Imágenes de entrenamiento | 2880 | 3556 |
| Imágenes de validación | 320 | 508 |
| Identidades de prueba | 40 | 64 |
| Imágenes de gallery | 400 | 512 |
| Imágenes de query | 400 | 512 |
| Resolución | 32 x 32 | 96 x 96 |
| Canales | 1 | 3 |

Para Carvana, cada automóvil se consideró una identidad
y cada perspectiva una observación de dicha identidad.

Las fotografías se redimensionaron conservando su
proporción mediante padding negro. Se utilizaron las
16 perspectivas disponibles por automóvil y se
excluyeron las máscaras de segmentación.

## 3. Configuración del modelo

Se utilizó la arquitectura small_cnn proporcionada
en el repositorio original del curso.

La arquitectura contiene tres bloques convolucionales,
una capa de Adaptive Average Pooling y un head de
proyección que genera embeddings normalizados mediante
norma L2.

Ambos modelos fueron entrenados desde cero.

| Parámetro | Synthetic | Carvana |
|---|---:|---:|
| Backbone | small_cnn | small_cnn |
| Embedding dimension | 64 | 64 |
| ArcFace scale | 30.0 | 30.0 |
| ArcFace margin | 0.4 | 0.4 |
| Epochs | 15 | 10 |
| Batch size | 64 | 16 |
| Learning rate | 0.001 | 0.001 |
| Weight decay | 0.0005 | 0.0005 |
| Seed | 0 | 0 |
| Device | CPU | CPU |

Se utilizó AdamW como optimizador y una programación
cosenoidal de la tasa de aprendizaje.

La selección del checkpoint se realizó exclusivamente
mediante las métricas de validación, priorizando la
exactitud y utilizando la pérdida como criterio de
desempate.

El conjunto de prueba no se utilizó para seleccionar
épocas ni ajustar hiperparámetros.

## 4. Línea base

La línea base consiste en aplanar y normalizar las
imágenes para compararlas mediante similitud coseno,
sin utilizar representaciones aprendidas.

Se mantuvieron el mismo split, preprocesamiento de
evaluación y protocolo de métricas que en los modelos
entrenados.

## 5. Resultados cuantitativos

Los resultados se expresan como porcentajes.

| Métrica | Synthetic baseline | Synthetic embeddings | Carvana baseline | Carvana embeddings |
|---|---:|---:|---:|---:|
| Recall@1 | 76.5 | 96.5 | 64.8 | 99.2 |
| Recall@5 | 93.3 | 100.0 | 94.1 | 100.0 |
| mAP | 39.7 | 80.9 | 45.9 | 94.3 |
| TAR@FAR=1e-2 | 27.7 | 75.6 | 37.4 | 95.5 |

![Metrics comparison](figures/metrics_comparison.png)

Los embeddings aprendidos superaron a la línea base
en las cuatro métricas para ambos datasets.

La mayor mejora se observó en TAR@FAR=1e-2, con
aproximadamente 47.9 puntos porcentuales en Synthetic
y 58.1 puntos porcentuales en Carvana.

Esto sugiere que los embeddings aprendidos permiten
una mejor separación entre pares de imágenes de la
misma identidad y pares de identidades diferentes.

![Metrics improvement](figures/metrics_improvement.png)

Recall@1, Recall@5 y mAP se calculan comparando query
contra gallery. TAR@FAR se calcula sobre pares de
imágenes del conjunto query, siguiendo la implementación
oficial del curso.

Los valores de la línea base se registraron con tres
decimales a partir de la salida de la terminal, por
lo que las mejoras reportadas son aproximadas.

## 6. Comportamiento del entrenamiento

### Synthetic

![Synthetic training](figures/synthetic_training.png)

La pérdida de entrenamiento y validación disminuyó
progresivamente durante las 15 épocas.

La exactitud de validación alcanzó aproximadamente
93.1%. El checkpoint seleccionado corresponde a la
época 15.

### Carvana

![Carvana training](figures/carvana_training.png)

Durante las primeras épocas se observaron fluctuaciones
en las métricas de validación.

A partir de la época 7 se presentó una mejora importante
en la exactitud de validación, alcanzando un máximo de
85.4% en la época 9.

El checkpoint seleccionado corresponde a dicha época.

La exactitud de validación corresponde a la clasificación
de identidades conocidas, mientras que las métricas de
recuperación corresponden a identidades desconocidas.
Por tanto, no son métricas directamente comparables.

## 7. Análisis cualitativo de recuperación

Se reconstruyeron los modelos a partir de sus checkpoints
y se generaron nuevamente los embeddings exclusivamente
para analizar los resultados de recuperación.

Los valores de Recall@1 y Recall@5 obtenidos en este
análisis coincidieron con los resultados oficiales.

No se realizaron ajustes posteriores a los modelos.

### 7.1. Consultas exitosas

Se seleccionaron cinco consultas exitosas de identidades
diferentes por dataset, siguiendo un criterio determinista.

Cada fila muestra la consulta y las cinco imágenes de
gallery con mayor similitud coseno.

Los bordes verdes representan identidades correctas y
los bordes rojos representan identidades diferentes.

![Synthetic successes](figures/synthetic_successes.png)

![Carvana successes](figures/carvana_successes.png)

### 7.2. Errores en Synthetic

Se identificaron 14 errores de recuperación en primera
posición, correspondientes a 11 identidades consultadas.

Las identidades id_00070 e id_00039 concentraron cinco
de los 14 errores.

![Synthetic failures](figures/synthetic_failures.png)

Visualmente se observan confusiones entre figuras con
estructuras geométricas similares, variaciones de
orientación y diferencias en la distribución de trazos.

El ruido presente en las imágenes y su resolución
limitada podrían contribuir a estas confusiones.

### 7.3. Errores en Carvana

Se identificaron cuatro errores de recuperación en
primera posición entre las 512 consultas.

Todos los errores corresponden a confusiones entre
las identidades 4fc2470c0f7b y d61b6bfeabb2.

![Carvana failures](figures/carvana_failures.png)

Ambos vehículos presentan características visuales
similares, particularmente en color y forma general.

En tres de los cuatro errores, la diferencia entre la
similitud coseno de la primera recuperación incorrecta
y la primera recuperación correcta fue inferior a 0.02.

La similitud visual entre los automóviles, las diferencias
de perspectiva y la pérdida de detalles finos durante
el redimensionamiento podrían explicar estos errores.

Estas explicaciones constituyen hipótesis derivadas
del análisis visual, no causas verificadas experimentalmente.

### 7.4. Posición de la primera recuperación correcta

La siguiente tabla considera exclusivamente las
consultas incorrectas en primera posición.

| Primera posición correcta | Synthetic | Carvana |
|---|---:|---:|
| 2 | 6 | 2 |
| 3 | 5 | 1 |
| 4 | 1 | 1 |
| 5 | 2 | 0 |
| Total | 14 | 4 |

En ambos datasets, todas las consultas recuperaron
al menos una imagen de la identidad correcta entre
las primeras cinco posiciones.

## 8. Limitaciones

- Se utilizó una sola semilla y una sola partición
  por dataset, por lo que no se estimó la variabilidad
  de los resultados entre diferentes ejecuciones.

- La resolución reducida de las imágenes podría
  eliminar información relevante para distinguir
  identidades visualmente similares.

- Se evaluó una sola arquitectura, por lo que no
  se pueden establecer conclusiones sobre la
  superioridad de small_cnn frente a otros backbones.

- Las fotografías de Carvana fueron tomadas bajo
  condiciones controladas. No se evaluó la capacidad
  de generalización a fotografías de automóviles
  tomadas en ambientes diferentes.

- Las configuraciones de entrenamiento y las
  características de los datasets son distintas.
  Las diferencias de desempeño no pueden atribuirse
  exclusivamente a la dificultad de cada dataset.

- Las posibles causas de los errores se identificaron
  mediante observación cualitativa y no mediante
  experimentos de ablación.

## 9. Conclusiones

Los resultados muestran que el aprendizaje de
embeddings mediante ArcFace mejora considerablemente
la recuperación de imágenes de identidades no
observadas durante el entrenamiento.

La arquitectura small_cnn fue suficiente para superar
la comparación directa de píxeles en ambos datasets,
utilizando recursos computacionales limitados.

En Synthetic se obtuvo un Recall@1 de 96.5%, mientras
que en Carvana se alcanzó 99.2%.

En ambos experimentos se obtuvo un Recall@5 de 100%.

El análisis cualitativo permitió identificar que los
errores restantes se relacionan con confusiones entre
identidades visualmente similares.

Los resultados respaldan la utilidad del aprendizaje
de representaciones para tareas de recuperación
open-set bajo las condiciones experimentales evaluadas.

## 10. Reproducción de resultados

Las configuraciones efectivas, métricas de entrenamiento,
resultados de prueba y detalles de recuperación se
encuentran en los directorios synthetic/ y carvana/.

La tabla consolidada se encuentra en comparison.csv.

Para regenerar las gráficas cuantitativas:

    python scripts/plot_results.py

Para reproducir los entrenamientos:

    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python scripts/run_train.py --config results/synthetic/config.yaml --device cpu

    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python scripts/run_train.py --config results/carvana/config.yaml --device cpu

Para realizar el análisis de recuperación:

    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python scripts/analyze_retrieval.py --checkpoint RUTA_AL_CHECKPOINT/best.pt

La reproducción de los entrenamientos requiere contar
con los datasets correspondientes.

El análisis de recuperación requiere adicionalmente
los checkpoints entrenados, almacenados localmente
en runs/ y no incluidos en el repositorio.

Las gráficas cuantitativas pueden regenerarse sin
los datasets ni los checkpoints.
