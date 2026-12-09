# Recuperación de imágenes mediante embeddings

**Paulo Escalante · Maestría en Ciencia de Datos · ITAM**  
Aprendizaje Profundo — Proyecto individual para comparación dentro del equipo  
Rama `paulo` · Diciembre de 2026

> **Idea central:** aprender una representación de 64 dimensiones que permita recuperar imágenes de una misma identidad, incluso cuando esa identidad nunca apareció durante el entrenamiento.

## Índice

1. [Resumen ejecutivo](#1-resumen-ejecutivo)
2. [Problema y conceptos](#2-problema-y-conceptos)
3. [Aportaciones y alcance](#3-aportaciones-y-alcance)
4. [Datos y partición](#4-datos-y-partición)
5. [Implementación de datos](#5-implementación-de-datos)
6. [Arquitectura](#6-aritectura)
7. [ArcFace](#7-arcface)
8. [Entrenamiento](#8-entrenamiento)
9. [Evaluación](#9-evaluación)
10. [Resultados](#10-resultados)
11. [Análisis de errores](#11-análisis-de-errores)
12. [Limitaciones](#12-limitaciones)
13. [Comparación entre compañeros](#13-comparación-entre-compañeros)
14. [Guion y preguntas](#14-guion-y-preguntas)
15. [Reproducibilidad y transparencia](#15-reproducibilidad-y-transparencia)

## 1. Resumen ejecutivo

| Indicador | Synthetic | Carvana |
|---|---:|---:|
| Identidades totales | 200 | 318 |
| Identidades desconocidas en prueba | 40 | 64 |
| Recall@1 de píxeles | 76.5% | 64.8% |
| **Recall@1 de embeddings** | **96.50%** | **99.22%** |
| Recall@5 de embeddings | 100% | 100% |
| Consultas correctas en primera posición | 386/400 | 508/512 |
| Tiempo aproximado de entrenamiento CPU | 5 min 16 s | 7 min 10 s |

![Comparación de métricas](results/figures/metrics_comparison.png)

**Mensaje para exponer:** no entrené un clasificador para reconocer los nombres de los automóviles de prueba. Entrené una representación usando identidades conocidas y evalué si esa representación permite recuperar otras identidades. El modelo superó a la comparación de píxeles en las cuatro métricas, bajo el protocolo evaluado.

## 2. Problema y conceptos

Un embedding es un vector numérico que representa una imagen. Buscamos que imágenes de la misma identidad queden próximas y que imágenes de identidades distintas queden separadas. En Carvana, identidad significa un automóvil individual, no una marca, color o categoría de vehículo.

```mermaid
flowchart LR
 A[Imagen query] --> B[Red neuronal]
 B --> C[Vector de 64 dimensiones]
 D[Imágenes gallery] --> E[Misma red neuronal]
 E --> F[Vectores gallery]
 C --> G[Similitud coseno]
 F --> G
 G --> H[Ranking de imágenes]
```

En clasificación cerrada, el modelo predice entre clases conocidas. Aquí la clasificación de identidades conocidas es un medio de entrenamiento; el objetivo final es recuperación open-set. No se evalúa detección de desconocidos sin coincidencia en gallery: cada identidad query tiene una coincidencia disponible.

## 3. Aportaciones y alcance

| Proporcionado por el profesor | Trabajo desarrollado en mi rama, con apoyo de IA |
|---|---|
| Arquitecturas, ArcFace, entrenamiento y evaluación | Implementación de `make_open_set_split`, `IdentityImageDataset`, `build_transforms` |
| Generador y configuración del sintético común | Ejecución y análisis del experimento sintético |
| Baseline de píxeles y pruebas unitarias | Adaptación de Carvana, configuración y ejecución de ambos baselines |
| Estructura del proyecto | Scripts de gráficas y análisis de recuperación, documentación y respaldo |

No modifiqué `evaluate.py`, `models.py`, `losses.py`, `train.py`, el generador sintético ni las pruebas originales. No diseñé una nueva arquitectura ni una nueva función de pérdida. La aportación se concentra en el manejo de datos, la experimentación y la interpretación.

## 4. Datos y partición

### Synthetic

Dataset común obligatorio: 200 glifos, 20 imágenes por identidad, resolución 32 × 32, escala de grises. Se respetaron el generador y la configuración original para permitir la comparación entre equipos.

### Carvana

Fuente utilizada: [Carvana Image Masking PNG, Kaggle](https://www.kaggle.com/datasets/ipythonx/carvana-image-masking-png). Se utilizaron 318 automóviles y 16 perspectivas por automóvil, sin muestreo adicional. El script `scripts/export_carvana.py` convierte las fotografías a carpetas por identidad, excluye máscaras, conserva la proporción mediante padding negro y redimensiona a 96 × 96 RGB (LANCZOS, JPEG calidad 90). La reducción de resolución fue una decisión de viabilidad en CPU, no el resultado de una búsqueda de hiperparámetros.

```mermaid
flowchart TD
 A[Identidades totales: 200 / 318] --> B[Identidades conocidas: 160 / 254]
 A --> C[Identidades de prueba: 40 / 64]
 B --> D[Train: 2880 / 3556 imágenes]
 B --> E[Validation: 320 / 508 imágenes]
 C --> F[Gallery: 400 / 512 imágenes]
 C --> G[Query: 400 / 512 imágenes]
```

Los números del diagrama corresponden a Synthetic / Carvana, respectivamente.

| Conjunto | Synthetic: IDs / imágenes | Carvana: IDs / imágenes | Función |
|---|---:|---:|---|
| Train | 160 / 2880 | 254 / 3556 | Aprender parámetros |
| Validation | 160 / 320 | 254 / 508 | Seleccionar checkpoint |
| Gallery | 40 / 400 | 64 / 512 | Referencias de búsqueda |
| Query | 40 / 400 | 64 / 512 | Consultas de prueba |

Se reserva aproximadamente 20% de identidades para prueba; el 50% de las imágenes de cada identidad de prueba se asigna a gallery. La fracción de validación es 0.1, aplicada dentro de identidades conocidas, con redondeo por identidad. Train y validation comparten identidades pero no fotografías. Gallery y query comparten identidades pero no fotografías. Las identidades de prueba son disjuntas de las conocidas.

**Para exponer:** separar imágenes aleatoriamente sin separar identidades permitiría que el modelo ya conociera los automóviles de prueba. Eso respondería una pregunta diferente y podría inflar la estimación de generalización.

## 5. Implementación de datos

| Componente | Responsabilidad |
|---|---|
| `make_open_set_split` | Partición reproducible por identidad, filtros de mínimo de imágenes, separación de fotos y soporte de IDs explícitos |
| `IdentityImageDataset` | Carga imágenes, asigna etiquetas enteras y expone rutas e identidades para la evaluación |
| `build_transforms` | Transformaciones de entrenamiento y preprocesamiento determinista para evaluación; soporte gris/RGB |

```mermaid
flowchart LR
 A[Carpetas por identidad] --> B[Split open-set]
 B --> C[Dataset train]
 B --> D[Dataset validation / gallery / query]
 C --> E[Transformaciones train]
 D --> F[Transformaciones deterministas]
 E --> G[DataLoader]
 F --> H[DataLoader de evaluación]
```

El DataLoader agrupa observaciones en batches; el dataset carga y transforma una observación. Las etiquetas de clasificación son enteros asociados a identidades; en recuperación importa la identidad original, no que el entero coincida entre datasets. Para RGB se empleó normalización ImageNet; ello no implica usar pesos preentrenados.

**Validación:** 30/30 pruebas originales aprobadas, incluidas 14 de split, 7 de dataset, 6 de modelos y 3 de evaluación. Smoke test: pérdida 17.399 → 0.001 y embeddings de norma unitaria. El smoke test verifica funcionamiento, no generalización.

## 6. Arquitectura

Se utilizó `small_cnn`, proporcionada por el profesor, entrenada desde cero. El campo `pretrained: true` de la configuración no activa pesos preentrenados para este backbone.

```mermaid
flowchart TD
 A[Imagen: 1x32x32 o 3x96x96] --> B[Conv 3x3: 32 canales + BN + ReLU + MaxPool]
 B --> C[Conv 3x3: 64 canales + BN + ReLU + MaxPool]
 C --> D[Conv 3x3: 128 canales + BN + ReLU + MaxPool]
 D --> E[Adaptive Average Pooling 1x1 + Flatten]
 E --> F[Linear 128 a 512 + BN + ReLU]
 F --> G[Linear 512 a 64]
 G --> H[Normalización L2]
 H --> I[Embedding unitario de 64 dimensiones]
 I --> J[ArcFace: solo entrenamiento]
 I --> K[Similitud coseno: recuperación]
```

| Etapa | Synthetic (C × H × W) | Carvana (C × H × W) |
|---|---|---|
| Entrada | 1 × 32 × 32 | 3 × 96 × 96 |
| Bloque 1 | 32 × 16 × 16 | 32 × 48 × 48 |
| Bloque 2 | 64 × 8 × 8 | 64 × 24 × 24 |
| Bloque 3 | 128 × 4 × 4 | 128 × 12 × 12 |
| Pooling global | 128 × 1 × 1 | 128 × 1 × 1 |
| Head | 128 → 512 → 64 | 128 → 512 → 64 |

Las convoluciones aprenden patrones locales; ReLU introduce no linealidad, BatchNorm estabiliza activaciones y MaxPool reduce resolución espacial. El pooling global permite una salida de tamaño fijo, pero puede perder información espacial fina. El head proyecta a 64 dimensiones. No se probó que 64 sea la dimensión óptima.

Para un vector no nulo $h$, se obtiene $z=h/\|h\|_2$. Con vectores unitarios, $z_q^Tz_g=\cos(\theta)$ y $\|z_q-z_g\|_2^2=2-2z_q^Tz_g$. Por tanto, ordenar por mayor coseno equivale a ordenar por menor distancia euclidiana en este espacio.

## 7. ArcFace

ArcFace usa una clasificación angular supervisada para aprender embeddings discriminativos. Normaliza embeddings y pesos de clase, aplica un margen angular a la clase correcta y escala los logits antes de la entropía cruzada.

Para una muestra de clase $y$, con ángulo $\theta_j$ entre embedding y peso normalizado de clase $j$:

$$\ell_y=s\cos(\theta_y+m),\qquad \ell_j=s\cos(\theta_j),\quad j\ne y$$

$$L=-\log\frac{\exp(\ell_y)}{\sum_j\exp(\ell_j)}$$

Esta es la formulación conceptual de ArcFace; la implementación del curso incorpora sus propios detalles de estabilidad numérica. Se usaron $s=30$ y $m=0.4$ radianes (aproximadamente 22.9 grados).

Ejemplo ilustrativo, no resultado experimental: si el ángulo correcto es 30°, su coseno es 0.866. Con margen de 22.9°, pasa a aproximadamente 0.603 antes de escalar. En ese rango, la clase correcta tiene una tarea más exigente y el entrenamiento incentiva mayor separación angular.

```mermaid
flowchart LR
 A[Embedding normalizado] --> B[Coseno con pesos de clase]
 B --> C[Margen angular solo a clase verdadera]
 C --> D[Escala s = 30]
 D --> E[Cross entropy]
 E --> F[Backpropagation]
```

**Para exponer:** ArcFace no se utiliza para asignar etiquetas de automóviles desconocidos durante la búsqueda. En inferencia se conserva el extractor de embeddings y se compara directamente query con gallery. No se realizó una ablación contra cross entropy sin margen; por tanto, no puedo atribuir toda la mejora exclusivamente a ArcFace.

## 8. Entrenamiento

| Parámetro | Synthetic | Carvana |
|---|---:|---:|
| Backbone | small_cnn | small_cnn |
| Embedding | 64 | 64 |
| Épocas | 15 | 10 |
| Batch size | 64 | 16 |
| Learning rate inicial | 0.001 | 0.001 |
| Weight decay | 0.0005 | 0.0005 |
| ArcFace s / m | 30 / 0.4 | 30 / 0.4 |
| Semilla | 0 | 0 |
| Workers | 0 | 0 |
| Dispositivo | CPU | CPU |
| Mejor época | 15 | 9 |
| Mejor exactitud validation | 93.125% | 85.433% |

Se utilizó el entrenamiento proporcionado por el curso, con AdamW y programación cosenoidal de learning rate. El checkpoint se selecciona por exactitud de validación, usando pérdida como desempate. No se eligió la época por métricas de prueba. El piloto de Carvana de una época se utilizó para estimar viabilidad computacional, no como resultado final. En Carvana, batch size 16 y `drop_last` producen 222 batches completos por época, dejando cuatro observaciones fuera de cada época.

### Synthetic

![Curvas Synthetic](results/figures/synthetic_training.png)

El checkpoint de la época 15 obtuvo 93.125% de exactitud en validation. La gráfica permite discutir la evolución de pérdida y exactitud, sin asumir que entrenar más habría mejorado la prueba.

### Carvana

![Curvas Carvana](results/figures/carvana_training.png)

La exactitud de validation fluctuó al inicio: 5.9% en época 1, 50.4% en época 7, 80.3% en época 8, 85.4% en época 9 y 84.6% en época 10. La pérdida de entrenamiento descendió de 17.138 a 7.016. Aunque la pérdida de validation fue menor en época 10, el criterio principal seleccionó época 9.

**Pregunta importante:** ¿cómo puede ser Recall@1 de prueba mayor que la exactitud de validation? Son tareas distintas: validation clasifica identidades conocidas entre las clases de entrenamiento; prueba recupera imágenes de 64 identidades desconocidas en gallery. No son directamente comparables y la diferencia no prueba por sí sola ausencia de sobreajuste.

## 9. Evaluación

La línea base aplana las imágenes preprocesadas, normaliza los vectores de píxeles y calcula similitud coseno. No aprende parámetros. Se usa el mismo split y preprocesamiento de evaluación que con embeddings.

```mermaid
flowchart LR
 Q[Query] --> S[Matriz de similitudes coseno]
 G[Gallery] --> S
 S --> R[Orden descendente por consulta]
 R --> M[Recall@1 / Recall@5 / mAP]
 Q --> V[Pares query-query]
 V --> T[TAR a FAR 1%]
```

- **Recall@K:** proporción de consultas con al menos una imagen de la identidad correcta entre las primeras K posiciones. No exige recuperar todas las fotos correctas.
- **AP:** promedio de las precisiones en las posiciones donde aparece una imagen relevante, dividido por el número total de imágenes relevantes. **mAP:** promedio de AP entre consultas válidas; premia recuperar todas las coincidencias temprano.
- **FAR:** proporción de pares de identidades distintas aceptados erróneamente como iguales.
- **TAR:** proporción de pares de la misma identidad aceptados correctamente. La implementación oficial fija el umbral mediante el percentil 99 de las similitudes de impostores y acepta similitudes estrictamente superiores al umbral. El FAR objetivo es 1%; empates y tamaño finito pueden hacer que el FAR empírico no sea exactamente 1%.

Ejemplo didáctico: una consulta con tres coincidencias relevantes en posiciones 1, 3 y 5 tiene Recall@1 = 1, Recall@5 = 1 y AP = (1 + 2/3 + 3/5)/3 = 0.756 aproximadamente. Si solo aparece una coincidencia en las primeras cinco posiciones, Recall@5 sigue siendo 1, pero AP puede ser menor.

La evaluación oficial excluye coincidencias consigo misma por ruta y consultas sin coincidencias válidas en gallery. TAR se calcula sobre pares query-query, no sobre el ranking query-gallery. Es una evaluación de verificación en ese conjunto, no un umbral operativo validado externamente.

## 10. Resultados

| Métrica | Synthetic píxeles | Synthetic embeddings | Mejora (pp) | Carvana píxeles | Carvana embeddings | Mejora (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Recall@1 | 76.5% | 96.50% | +20.00 | 64.8% | 99.22% | +34.42 |
| Recall@5 | 93.3% | 100% | +6.70 | 94.1% | 100% | +5.90 |
| mAP | 39.7% | 80.88% | +41.18 | 45.9% | 94.35% | +48.45 |
| TAR@FAR=0.01 | 27.7% | 75.56% | +47.86 | 37.4% | 95.54% | +58.14 |

Los baselines se registraron con tres decimales en escala 0–1; las mejoras son aproximadas. pp significa puntos porcentuales, no crecimiento porcentual relativo.

![Mejoras sobre baseline](results/figures/metrics_improvement.png)

La mejora en mAP indica que no solo encontramos alguna imagen correcta, sino que las coincidencias relevantes tienden a quedar mejor posicionadas. TAR también mejora sustancialmente, consistente con una mejor separación de pares genuinos e impostores bajo el protocolo. No implica una separación perfecta.

## 11. Análisis de errores

Se reconstruyeron los embeddings a partir de los checkpoints definitivos sin actualizar pesos. Se verificó que Recall@1 y Recall@5 coincidieran con la evaluación oficial. Se visualizaron cinco consultas exitosas de identidades distintas por dataset, seleccionadas determinísticamente, y todas las consultas fallidas en Top 1.

### Ejemplos exitosos

![Synthetic successes](results/figures/synthetic_successes.png)

![Carvana successes](results/figures/carvana_successes.png)

Cada fila contiene la consulta y las cinco recuperaciones con mayor coseno. Verde indica misma identidad; rojo, identidad distinta. Los ejemplos exitosos son ilustrativos, no una muestra aleatoria representativa.

### Synthetic: 14 errores de 400 consultas

![Synthetic failures](results/figures/synthetic_failures.png)

Once identidades consultadas presentan errores. `id_00070` concentra tres, `id_00039` dos y nueve identidades uno cada una. Hay confusión recíproca entre `id_00039` e `id_00094`. Las similitudes geométricas, orientación, ruido y resolución son hipótesis visuales, no causas demostradas.

### Carvana: 4 errores de 512 consultas

![Carvana failures](results/figures/carvana_failures.png)

Los cuatro errores se concentran en dos identidades: `d61b6bfeabb2` → `4fc2470c0f7b` tres veces y en sentido inverso una vez. Los vehículos tienen apariencia oscura y proporciones similares. En tres casos la diferencia de coseno entre la primera coincidencia incorrecta y la primera correcta fue inferior a 0.02 (según valores visualizados redondeados). La resolución, perspectiva, fondo controlado y pooling global son posibles factores, no conclusiones causales.

| Primera posición correcta entre fallos Top 1 | Synthetic | Carvana |
|---|---:|---:|
| 2 | 6 | 2 |
| 3 | 5 | 1 |
| 4 | 1 | 1 |
| 5 | 2 | 0 |
| Total | 14 | 4 |

En 14 de los 18 fallos combinados, la primera coincidencia correcta apareció en posición 2 o 3. En ambos datasets todas las consultas tuvieron alguna coincidencia correcta en Top 5. Esto no significa que el ranking completo sea perfecto: mAP permanece por debajo de 100%.

## 12. Limitaciones

| Limitación | Qué no puedo concluir | Posible trabajo futuro (no realizado) |
|---|---|---|
| Una semilla y un split | Estabilidad entre ejecuciones | Repetir semillas y reportar dispersión |
| Un backbone y dimensión | Que small_cnn o 64 dimensiones sean óptimos | Comparar arquitecturas y dimensiones |
| Sin ablación de pérdida | Efecto aislado de ArcFace | Comparar con cross entropy sin margen |
| Resolución reducida | Que conservar más detalle mejore resultados | Comparar resoluciones |
| Fotos Carvana controladas | Generalización a calle, iluminación o cámaras nuevas | Evaluación externa |
| Diferentes datasets y configuraciones | Que Carvana sea intrínsecamente más fácil | Comparación controlada |
| Umbral TAR estimado en query | Rendimiento de un umbral desplegado en producción | Calibración independiente |

No se realizaron extras del curso ni se optimizó mirando prueba. Los resultados corresponden a los experimentos ejecutados, no a una garantía de rendimiento futuro.

## 13. Comparación entre compañeros

Cada integrante trabajó independientemente en su rama. La selección del modelo para presentar debe considerar que los protocolos sean comparables, no únicamente el mayor Recall@1.

| Criterio | Mi rama | Otros integrantes (llenar en reunión) |
|---|---|---|
| Sintético común y split | Original, seed 0 | |
| Carvana: identidades / imágenes | 318 / 5088 | |
| Carvana: query / gallery | 512 / 512 | |
| Arquitectura / dimensión | small_cnn / 64 | |
| Baseline y evaluación oficial | Ambos datasets | |
| Recall@1 Synthetic / Carvana | 96.50% / 99.22% | |
| mAP Synthetic / Carvana | 80.88% / 94.35% | |
| TAR Synthetic / Carvana | 75.56% / 95.54% | |
| Recursos | CPU | |
| Pruebas | 30/30 | |
| Análisis de errores | Todos los fallos Top 1 | |

Si las particiones, identidades o preprocesamientos difieren, explicitarlo antes de comparar. No seleccionar hiperparámetros usando el test ni presentar la selección entre múltiples modelos por test como una estimación independiente del ganador. Si el equipo elige por métricas de prueba, reconocer ese criterio y la posible selección optimista.

## 14. Guion y preguntas

### Ruta rápida para la reunión (5–7 minutos)

| Tiempo | Qué mostrar | Mensaje |
|---|---|---|
| 0–1 min | Resumen y gráfica comparativa | Recuperación open-set y mejora sobre píxeles |
| 1–2 min | Diagrama de split | No hay fuga de identidades |
| 2–3 min | Arquitectura y ArcFace | Representación compacta y separación angular |
| 3–4 min | Curvas y tabla de métricas | Selección por validation y resultados de prueba |
| 4–6 min | Fallos Carvana y Synthetic | Qué confunde el modelo y qué no sabemos |
| 6–7 min | Limitaciones y comparación | Evidencia para decidir como equipo |

### Ruta de 20 minutos si se selecciona mi modelo

Problema y aportaciones (2 min), datos y split (4), arquitectura y ArcFace (4), entrenamiento y evaluación (3), resultados y errores (5), limitaciones y conclusión (2). Adaptar al acuerdo del equipo; no es aún la presentación definitiva.

### Preguntas probables y respuestas

**¿Por qué Carvana?** Permite definir una identidad individual con múltiples perspectivas y probar recuperación de vehículos desconocidos. No estamos resolviendo la tarea original de segmentación.

**¿Por qué no ResNet?** Priorizamos un experimento viable en CPU y una arquitectura proporcionada por el curso. No demostramos que sea superior a ResNet.

**¿Por qué 96 × 96?** Para reducir costo computacional manteniendo la proporción de la fotografía. No se hizo búsqueda de resolución óptima.

**¿Qué evita la fuga?** La separación de identidades antes de dividir fotos; validation se deriva de las conocidas y query/gallery de las desconocidas. Las pruebas verifican disjunción y uso único de imágenes.

**¿Qué aprende ArcFace?** Incentiva que embeddings de una identidad estén angularmente próximos a su peso de clase y separados de otras clases. En prueba se usa el embedding, no el clasificador.

**¿Por qué el baseline ya es bueno?** La apariencia y las condiciones controladas permiten que los píxeles contengan información de identidad. Precisamente por eso es importante medir el incremento sobre esa referencia.

**¿Por qué Recall@5 = 100% y mAP no?** Basta una coincidencia en Top 5 para Recall@5; mAP considera el orden de todas las coincidencias relevantes.

**¿Por qué falla Carvana?** Observamos confusión entre dos vehículos similares. No aislamos experimentalmente la causa; la resolución y perspectiva son hipótesis.

**¿Es mejor Carvana que Synthetic?** Los números observados son mayores en Carvana, pero no puedo atribuirlo exclusivamente a la dificultad del dataset porque cambian datos y configuraciones.

**¿Qué hiciste tú y qué hizo el profesor?** El profesor proporcionó el marco de entrenamiento, arquitecturas, pérdida y evaluación. Mi rama implementa la parte de datos, adapta Carvana, ejecuta experimentos y añade análisis y documentación, con asistencia de ChatGPT.

**¿Qué harías con más tiempo?** Repetir semillas y splits, comparar resolución y pérdida, y evaluar fotografías externas. No presentaría estas extensiones como experimentos ya realizados.

**Cierre sugerido:** Bajo el protocolo open-set del curso, los embeddings de 64 dimensiones mejoraron las cuatro métricas frente a píxeles en ambos datasets. El análisis de errores muestra que todavía existen confusiones visuales y que los resultados deben interpretarse dentro de las condiciones evaluadas.

## 15. Reproducibilidad y transparencia

### Evidencia en la rama

- [Documentación experimental](results/README.md) y [tabla consolidada](results/comparison.csv).
- [Configuración Synthetic](results/synthetic/config.yaml) y [configuración Carvana](results/carvana/config.yaml).
- [Métricas Synthetic](results/synthetic/test.json) y [métricas Carvana](results/carvana/test.json).
- [Fallos Synthetic](results/synthetic/failures.csv) y [fallos Carvana](results/carvana/failures.csv).
- [Implementación de datos](src/embeddings/data.py), [conversión Carvana](scripts/export_carvana.py), [gráficas](scripts/plot_results.py) y [análisis](scripts/analyze_retrieval.py).

```bash
pip install -e ".[analysis]"
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m pytest -v
python scripts/plot_results.py
```

Las gráficas cuantitativas se regeneraron sin cambios en Git. El entorno local usó Python 3.12.3, PyTorch 2.15.0+cpu, Torchvision 0.29.2+cpu, Pandas 3.0.2 y Matplotlib 3.10.9. No se verificó instalación en una máquina independiente. Los datos y checkpoints no están en Git; los dos checkpoints definitivos y sus archivos asociados están respaldados localmente y se verificaron ocho hashes SHA-256. No se confirmó sincronización efectiva con la nube. Las condiciones de redistribución de fotografías Carvana en las figuras requieren revisión; mantener el repositorio privado no sustituye esa revisión.

### Declaración de uso de inteligencia artificial

Durante el desarrollo utilicé ChatGPT como herramienta de apoyo técnico y académico. Su participación incluyó la planeación del trabajo, propuestas y generación de fragmentos de código y scripts, explicación de conceptos, diagnóstico de problemas, interpretación de resultados y redacción de documentación, incluida esta guía. Ejecuté los comandos y experimentos en mi entorno, revisé las salidas, comprobé las pruebas y registré los cambios en mi rama. Los resultados cuantitativos provienen de las ejecuciones realizadas, no de cifras generadas por la IA. Reconozco que la asistencia fue sustantiva y que debo poder explicar y defender el código, las decisiones y las conclusiones que presento. Esta declaración debe ajustarse a las reglas de uso de IA del curso y a mi revisión personal del documento.

---

**Referencia:** repositorio original del curso, [felipegerard/intro-to-embeddings](https://github.com/felipegerard/intro-to-embeddings). Código y material didáctico conservan sus licencias originales. Los resultados aquí corresponden a la rama individual `paulo`, no a una comparación ya realizada con los demás integrantes.
