# Embeddings para imágenes — ejercicio

Curso de embeddings, Maestría en Ciencia de Datos, ITAM.

## Proyecto final: recuperación de imágenes mediante embeddings

El proyecto evalúa el aprendizaje de representaciones
para recuperar imágenes de identidades no observadas
durante el entrenamiento, utilizando una arquitectura
convolucional y la función de pérdida ArcFace.

### Datasets utilizados

- **Synthetic:** 200 identidades y 4000 imágenes de figuras sintéticas.
- **Carvana:** 318 identidades de automóviles y 5088 fotografías.

En ambos experimentos se utilizó un protocolo open-set,
embeddings de 64 dimensiones y entrenamiento en CPU.

### Resultados principales

| Dataset | Método | Recall@1 | Recall@5 | mAP | TAR@FAR=1e-2 |
|---|---|---:|---:|---:|---:|
| Synthetic | Píxeles crudos | 76.5% | 93.3% | 39.7% | 27.7% |
| Synthetic | Embeddings | 96.5% | 100% | 80.9% | 75.6% |
| Carvana | Píxeles crudos | 64.8% | 94.1% | 45.9% | 37.4% |
| Carvana | Embeddings | 99.2% | 100% | 94.3% | 95.5% |

![Comparación de resultados](results/figures/metrics_comparison.png)

Los embeddings aprendidos superaron a la línea base
en todas las métricas evaluadas.

El análisis cualitativo identificó 14 errores de
recuperación en primera posición para Synthetic y
cuatro para Carvana. En este último dataset, todos
los errores se concentraron en un único par de
automóviles visualmente similares.

### Documentación experimental

La documentación detallada se encuentra en
[results/README.md](results/README.md), incluyendo:

- Protocolo experimental y configuración de los modelos.
- Comparación contra la línea base.
- Curvas de entrenamiento.
- Consultas exitosas y análisis de errores.
- Limitaciones y conclusiones.
- Instrucciones de reproducción.

### Validación técnica

Las 30 pruebas unitarias originales fueron superadas.
Se conservó intacta la implementación oficial de
evaluación proporcionada por el profesor.

### Dependencias adicionales

Para ejecutar los scripts de análisis y visualización:

    pip install -e ".[analysis]"

Para regenerar las gráficas cuantitativas:

    python scripts/plot_results.py

Las instrucciones originales del ejercicio se
conservan a continuación.

---



Casi todo el código ya está hecho. Lo que falta es lo que toca los datos, y ahí
es donde se gana el ejercicio.

## Instalación

Python 3.10 o más reciente.

```bash
git clone git@github.com:felipegerard/intro-to-embeddings.git
cd intro-to-embeddings
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

Primero validen el entorno. No necesita datos y tarda segundos:

```bash
python scripts/smoke_test.py
```

Tiene que terminar con `✓ Todo en orden`. Si van a usar un backbone
preentrenado, corran también `python scripts/smoke_test.py --backbone resnet18`,
que además descarga los pesos.

## Qué implementan

Todo está en `src/embeddings/data.py`. Lean los docstrings: dicen exactamente
qué hace cada pieza y dónde están las trampas.

| Pieza | Qué hace |
|---|---|
| `make_open_set_split` | Reparte **identidades** entre entrenamiento y prueba; dentro de prueba reparte imágenes entre galería y queries, y aparta unas fotos de entrenamiento para validación |
| `IdentityImageDataset` | Carga cada imagen, le asigna su entero de clase y expone `paths`, `identities` y `num_classes` |
| `build_transforms` | Augmentations de entrenamiento y un preprocesamiento determinista para evaluar |

Los tests son su lista de pendientes:

```bash
pytest
```

Hoy fallan `tests/test_split.py` y `tests/test_dataset.py`. Cuando pasen todos,
esta parte está lista. El resto de los tests ya pasa: cubre el código que se les
da.

Lo que **no** se toca: `src/embeddings/evaluate.py`. Es idéntico para todos los
equipos, para que los números se puedan comparar. Si creen que tiene un bug,
avisen.

## Los datos

Una carpeta por identidad. El nombre de la carpeta es la identidad:

```
data/<dataset>/<identidad>/<imagen>.png
```

**Todos corren el sintético común**: 200 glifos generados con semilla fija,
idénticos en todas las máquinas. Es la única columna comparable entre equipos,
así que no cambien los argumentos de `make_synthetic.py` ni la parte de datos de
`configs/synthetic.yaml`.

```bash
python scripts/make_synthetic.py
python scripts/run_train.py --config configs/synthetic.yaml
```

**Y un segundo dataset, a su elección:**

| Dataset | Cómo se parte en open-set |
|---|---|
| Omniglot | Se reservan alfabetos completos para prueba |
| MNIST (`export_mnist.py`) | 0–7 para entrenar, 8 y 9 para evaluar (`configs/mnist.yaml`) |
| Sintético propio | El mismo generador con otros argumentos: cuántas identidades, cuánta variación, cuánto ruido |
| Fashion-MNIST | Unas prendas para entrenar, otras para evaluar |
| CIFAR-100 | 80 clases para entrenar, 20 para evaluar |
| CUB-200-2011 | Aves 1–100 para entrenar, 101–200 para evaluar. Pide GPU |

Pueden traer otro si pueden definir un split por identidad sin fuga. El script
que convierte su dataset a carpeta-por-identidad es parte del entregable.

MNIST viene listo, pero ojo: es tan fácil que el vecino más cercano en píxeles
crudos ya da un Recall@1 de 0.97. Si lo eligen, su análisis tiene que explicar
qué aporta su modelo sobre eso.

```bash
python scripts/export_mnist.py
python scripts/run_train.py --config configs/mnist.yaml
```

## Entrenar

```bash
python scripts/run_train.py --config configs/synthetic.yaml
python scripts/run_train.py --config configs/synthetic.yaml --set backbone=resnet18 --set epochs=5
```

- `--set CLAVE=VALOR` sobreescribe cualquier clave del YAML; las opciones están
  en `src/embeddings/config.py`.
- `--device` fuerza `cpu`, `mps` o `cuda`. Por defecto se detecta solo.
- Backbones: `small_cnn` (desde cero, corre en CPU), `resnet18` y
  `mobilenet_v3_small` (preentrenados).

Cada corrida escribe en `runs/<nombre>/` la configuración, `metrics.csv` con la
pérdida y la validación por época, `best.pt` con la época que eligió la
validación, y `test.json` con la evaluación de prueba.

Prueba se evalúa **una sola vez**, al final, con esa época. No elijan épocas ni
hiperparámetros mirando prueba: eso la convierte en parte del entrenamiento y
el número que reportan sale inflado.

## La línea base: píxeles crudos

Antes de presumir un número, midan el piso: el vecino más cercano comparando las
imágenes píxel a píxel, sin ningún modelo. Mismo split, misma evaluación.

```bash
python scripts/baseline_pixels.py --config configs/synthetic.yaml
```

Si su modelo no le gana con holgura, no aprendió nada que sirva. Es obligatorio
reportarla para sus dos datasets.

## Puntos extra

Máximo 2, uno por cada cosa:

- Triplet loss con batch-hard (`TripletLoss` en `losses.py`), comparada contra ArcFace
- ArcFace sin `acos`, con la identidad trigonométrica de cos(θ + m)
- CosFace
- Sampler balanceado por clase
- Fine-tuning por capas
- Ablación del head y de la dimensión del embedding
- Baseline DINOv2 congelado, sin entrenar nada

## Entregables

- El repo con `data.py` completo y el script que convierte su dataset.
- La salida de la evaluación y de la línea base de píxeles, para el sintético
  común y para su dataset.
- Una presentación de 20 minutos en la sesión 3.

Suban el repo la noche anterior a la sesión 3.

## Calificación

- **50% resultado técnico**: que corra, que el split sea correcto, que los
  números sean creíbles.
- **50% presentación**: qué probaron, qué falló y qué concluyen.
- Hasta **+2** por extras.

Un modelo con malos números y un buen análisis saca 8. Lo que se evalúa es el
criterio, no el recall.

## Licencia

Código bajo MIT ([LICENSE](LICENSE)). Material didáctico bajo CC BY-NC-ND 4.0
([LICENSE-MATERIAL.md](LICENSE-MATERIAL.md)).

## Dataset seleccionado por el equipo

### Carvana Image Masking (PNG)

- **Fuente:** Kaggle.
- **Autor de la publicación:** ipythonx.
- **Enlace:** https://www.kaggle.com/datasets/ipythonx/carvana-image-masking-png
- **Identidad propuesta:** identificador único de cada automóvil.
- **Objetivo:** generar embeddings visuales que permitan identificar un mismo automóvil a partir de imágenes tomadas desde diferentes ángulos.

### Descarga y preparación

Cada integrante deberá descargar el dataset desde Kaggle y almacenarlo localmente en la carpeta `data/`.

Los datos originales y procesados no se versionarán en GitHub.

Se desarrollará un script de conversión para organizar las imágenes en carpetas por identidad, siguiendo la estructura establecida por el profesor.