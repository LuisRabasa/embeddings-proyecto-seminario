"""Los datos. ESTE ARCHIVO LO IMPLEMENTAN USTEDES.

Tres piezas:

1. `make_open_set_split` — decide qué imágenes van a entrenamiento, a galería
   y a queries. Es donde se gana o se pierde el ejercicio.
2. `IdentityImageDataset` — carga una imagen y le pone su etiqueta.
3. `build_transforms` — las augmentations de entrenamiento y el
   preprocesamiento de evaluación.

Los tests de `tests/test_split.py` y `tests/test_dataset.py` son su lista de
pendientes: hoy fallan todos, y cuando pasen todos esta parte está lista.

Formato esperado en disco, una carpeta por identidad:

    data/<dataset>/<identidad>/<imagen>.png

El nombre de la carpeta ES la identidad. No hace falta ningún CSV.
"""

from dataclasses import dataclass
from pathlib import Path
import random
from typing import Callable

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T

# (ruta de la imagen, nombre de su identidad)
Item = tuple[Path, str]

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


@dataclass
class Split:
    train: list[Item]
    val: list[Item]
    gallery: list[Item]
    query: list[Item]


def make_open_set_split(
    root: Path,
    test_frac: float = 0.2,
    test_ids: list[str] | None = None,
    gallery_frac: float = 0.5,
    val_frac: float = 0.1,
    min_images: int = 2,
    seed: int = 0,
) -> Split:
    """Reparte IDENTIDADES entre entrenamiento y prueba; luego, dentro de
    prueba, reparte IMÁGENES entre galería y queries.

    Pasos:

    1. Recorrer `root`: cada subcarpeta es una identidad, y sus archivos con
       extensión en `IMAGE_EXTENSIONS` son sus imágenes.
    2. Descartar las identidades con menos de `min_images` imágenes. Con una
       sola imagen no hay par positivo que aprender, y en prueba no se puede
       poner a la vez en galería y en queries.
    3. Elegir las identidades de prueba:
       - si `test_ids` viene dado, son exactamente esas (MNIST usa `["8", "9"]`).
         Compárenlas como texto: el YAML puede entregar `8` como entero;
       - si no, una fracción `test_frac` de las identidades, al azar con `seed`.
       Todas las imágenes de una identidad de entrenamiento van a `train`.
    4. Para cada identidad de prueba, mandar ~`gallery_frac` de sus imágenes a
       `gallery` y el resto a `query`, dejando al menos una de cada lado.
    5. Validación: de cada identidad de entrenamiento con al menos 3 imágenes,
       apartar ~`val_frac` de ellas (al menos 1) a `val`, dejando 2 o más en
       `train`. Con `val_frac = 0`, `val` queda vacía.

    Para qué sirve `val`: `train.py` la compara contra los centros de ArcFace
    al final de cada época y se queda con la mejor. Son identidades que el
    modelo ya conoce, así que ese número sale optimista; no importa, porque
    solo se usa para ordenar épocas. Prueba se evalúa una sola vez, al final.
    Háganla después de armar prueba: cambiar `val_frac` no debe mover el split
    de prueba.

    La regla que no se puede romper: **ninguna identidad aparece en
    entrenamiento y en prueba a la vez.** Repartir imágenes primero e
    identidades después es exactamente la fuga que vimos en la sesión 1.

    Tiene que ser determinista: la misma `seed` produce el mismo split. Ordenen
    carpetas y archivos antes de barajar, porque el orden de `iterdir()` depende
    del sistema operativo.

    Devuelve un `Split` con cuatro listas de `(ruta, identidad)`.
    """
    root = Path(root)

    # a) recorrer: {identidad: [rutas]}, ordenado para que sea igual en cualquier sistema
    images = {}
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        files = sorted(
            f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS
        )
        if len(files) >= min_images:
            images[folder.name] = files
    names = sorted(images)

    # b) identidades de prueba
    rng = random.Random(seed)
    if test_ids is not None:
        # el YAML puede entregar 8 como entero, pero la carpeta se llama "8"
        test_names = {str(t) for t in test_ids}
    else:
        shuffled = names.copy()
        rng.shuffle(shuffled)
        test_names = set(shuffled[:round(test_frac * len(names))])

    # c) dentro de prueba se reparten imágenes: al menos una en galería y una en queries
    gallery, query = [], []
    for name in names:
        if name not in test_names:
            continue
        items = [(path, name) for path in images[name]]
        rng.shuffle(items)
        k = min(max(round(gallery_frac * len(items)), 1), len(items) - 1)
        gallery += items[:k]
        query += items[k:]

    # d) validación con generador aparte: cambiar val_frac no mueve el split de prueba
    val_rng = random.Random(seed + 1)
    train, val = [], []
    for name in names:
        if name in test_names:
            continue
        items = [(path, name) for path in images[name]]
        k = 0
        if val_frac > 0 and len(items) >= 3:
            val_rng.shuffle(items)
            k = min(max(round(val_frac * len(items)), 1), len(items) - 2)
        val += items[:k]
        train += items[k:]

    return Split(train=train, val=val, gallery=gallery, query=query)


class IdentityImageDataset(Dataset):
    """Dataset de imágenes etiquetadas por identidad.

    Recibe una lista de `(ruta, identidad)`, como las de `Split`, y una
    transformación. Tiene que:

    - asignar a cada identidad un entero de clase: su posición en la lista
      ordenada de nombres, de 0 a `num_classes - 1`. ArcFace necesita esos
      enteros, y `train.py` usa la misma regla para etiquetar la validación;
    - en `__getitem__(i)`: abrir la imagen con PIL, convertirla a `"L"` (gris)
      o `"RGB"` según `grayscale`, aplicarle `transform` y devolver
      `(tensor, entero_de_clase)`;
    - exponer tres atributos que usa `evaluate.py`:
        `paths`        lista de rutas como texto, una por imagen, en orden;
        `identities`   lista de nombres de identidad, una por imagen, en orden;
        `num_classes`  número de identidades distintas.

    La evaluación compara `identities` y no los enteros de clase: la galería y
    las queries son datasets separados y cada uno numera a su manera.
    """

    def __init__(
        self,
        items: list[Item],
        transform: Callable,
        grayscale: bool = True,
    ):
        self.transform = transform
        # "L" es escala de grises (1 canal); "RGB" es color (3 canales)
        self.mode = "L" if grayscale else "RGB"
        self.paths = [str(path) for path, _ in items]
        self.identities = [identity for _, identity in items]

        # cada nombre recibe su posición en la lista ordenada: "ana" → 0, "beto" → 1…
        names = sorted(set(self.identities))
        self.num_classes = len(names)
        name_to_label = {name: label for label, name in enumerate(names)}
        self.labels = [name_to_label[identity] for identity in self.identities]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        # la imagen se abre aquí y no en __init__: así no se cargan miles a memoria de golpe
        image = Image.open(self.paths[i]).convert(self.mode)
        return self.transform(image), self.labels[i] 

def build_transforms(
    image_size: int,
    grayscale: bool = True,
) -> tuple[Callable, Callable]:
    """Devuelve `(transform_de_entrenamiento, transform_de_evaluación)`.

    Las dos reciben una imagen PIL y devuelven un tensor
    `(C, image_size, image_size)`, con C = 1 si `grayscale` y 3 si no.

    - **Entrenamiento**: augmentations que preserven la identidad. Piensen en
      su dominio: voltear horizontalmente una «b» la convierte en «d», y pasar a
      gris un producto cuyo color es su identidad la destruye.
    - **Evaluación**: nada aleatorio. Solo redimensionar y convertir a tensor (y
      normalizar, si normalizan en entrenamiento). La misma imagen tiene que dar
      siempre el mismo tensor, o los números no son reproducibles.

    Con un backbone preentrenado (`resnet18`, `mobilenet_v3_small`) y en color,
    conviene normalizar con la media y la desviación estándar de ImageNet:
    `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`.
    """
    # la normalización de ImageNet solo aplica en color, con backbone preentrenado
    to_tensor = [T.ToTensor()]
    if not grayscale:
        to_tensor.append(
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        )

    # sin volteos: voltear un glifo (o una «b») lo convierte en otra identidad
    train_transform = T.Compose([
        T.Resize((image_size, image_size)),
        T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
        *to_tensor,
    ])
    # nada aleatorio: la misma imagen siempre da el mismo tensor
    eval_transform = T.Compose([
        T.Resize((image_size, image_size)),
        *to_tensor,
    ])
    return train_transform, eval_transform
