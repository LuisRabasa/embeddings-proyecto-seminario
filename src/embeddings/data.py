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

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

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

    # crear un generador aleatorio reproducible
    root = Path(root)
    rng = random.Random(seed)

    # validar los parámetros de entrada
    if not root.is_dir():
        raise ValueError(f"la carpeta del dataset no existe: {root}")

    if min_images < 2:
        raise ValueError(
            "se requieren al menos dos imágenes por identidad"
        )

    if not all(
        0 <= frac <= 1
        for frac in (test_frac, gallery_frac, val_frac)
    ):
        raise ValueError(
            "las fracciones deben estar entre cero y uno"
        )

    # almacenar las rutas de las imágenes por identidad
    images_by_identity = {}

    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue

        # conservar únicamente archivos con extensiones de imagen válidas
        images = sorted(
            path
            for path in folder.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        # descartar identidades con un número insuficiente de imágenes
        if len(images) >= min_images:
            images_by_identity[folder.name] = images

    identities = sorted(images_by_identity)

    if not identities:
        raise ValueError("no se encontraron identidades válidas")

    # seleccionar las identidades destinadas a prueba
    if test_ids is not None:

        # convertir las etiquetas a texto para compararlas con las carpetas
        test_identities = {
            str(identity) for identity in test_ids
        }

        missing = test_identities - set(identities)

        if missing:
            raise ValueError(
                f"identidades de prueba no disponibles: {sorted(missing)}"
            )

    else:

        # barajar las identidades antes de realizar la división
        shuffled_identities = identities.copy()
        rng.shuffle(shuffled_identities)

        n_test = round(len(identities) * test_frac)

        # garantizar identidades en ambos conjuntos cuando se solicita una división
        if 0 < test_frac < 1:
            if len(identities) < 2:
                raise ValueError(
                    "se requieren al menos dos identidades para el split"
                )

            n_test = max(
                1,
                min(n_test, len(identities) - 1)
            )

        test_identities = set(shuffled_identities[:n_test])

    # asignar las identidades restantes al entrenamiento
    train_identities = [
        identity
        for identity in identities
        if identity not in test_identities
    ]

    # inicializar los cuatro conjuntos de datos
    train = []
    val = []
    gallery = []
    query = []

    # repartir las imágenes de prueba entre galería y consultas
    for identity in sorted(test_identities):

        images = images_by_identity[identity].copy()
        rng.shuffle(images)

        n_gallery = round(len(images) * gallery_frac)

        # dejar al menos una imagen en galería y otra en consultas
        n_gallery = max(
            1,
            min(n_gallery, len(images) - 1)
        )

        gallery.extend(
            (path, identity)
            for path in images[:n_gallery]
        )

        query.extend(
            (path, identity)
            for path in images[n_gallery:]
        )

    # construir la validación después de terminar el conjunto de prueba
    for identity in train_identities:

        images = images_by_identity[identity].copy()
        rng.shuffle(images)

        n_val = 0

        # reservar imágenes para validación sin dejar menos de dos en entrenamiento
        if val_frac > 0 and len(images) >= 3:

            n_val = round(len(images) * val_frac)

            n_val = max(
                1,
                min(n_val, len(images) - 2)
            )

        val.extend(
            (path, identity)
            for path in images[:n_val]
        )

        train.extend(
            (path, identity)
            for path in images[n_val:]
        )

    # devolver los conjuntos manteniendo separadas las identidades de prueba
    return Split(
        train=train,
        val=val,
        gallery=gallery,
        query=query,
    )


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

        super().__init__()

        # almacenar las observaciones y la configuración del dataset
        self.items = list(items)
        self.transform = transform
        self.grayscale = grayscale

        # conservar las rutas y las identidades en su orden original
        self.paths = [
            str(path)
            for path, identity in self.items
        ]

        self.identities = [
            identity
            for path, identity in self.items
        ]

        # obtener las identidades únicas en orden alfabético
        unique_identities = sorted(set(self.identities))

        self.num_classes = len(unique_identities)

        # asignar una etiqueta numérica consecutiva a cada identidad
        self.class_to_idx = {
            identity: index
            for index, identity in enumerate(unique_identities)
        }

        # almacenar las etiquetas correspondientes a cada imagen
        self.labels = [
            self.class_to_idx[identity]
            for identity in self.identities
        ]

    def __len__(self) -> int:

        # devolver el número de imágenes del dataset
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:

        # recuperar la ruta y la etiqueta de la observación solicitada
        path, identity = self.items[i]
        label = self.class_to_idx[identity]

        # seleccionar el modo de color de acuerdo con la configuración
        mode = "L" if self.grayscale else "RGB"

        # cargar únicamente la imagen solicitada y aplicar las transformaciones
        with Image.open(path) as image:
            image = image.convert(mode)
            tensor = self.transform(image)

        return tensor, label


# asegurar tres canales de color cuando la transformación se utiliza directamente
def _convert_rgb(image: Image.Image) -> Image.Image:
    return image.convert("RGB")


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

    # validar el tamaño solicitado para las imágenes
    if image_size <= 0:
        raise ValueError("el tamaño de la imagen debe ser positivo")

    # garantizar el número de canales esperado
    if grayscale:
        color_transform = transforms.Grayscale(
            num_output_channels=1
        )
    else:
        color_transform = transforms.Lambda(_convert_rgb)

    # definir el redimensionamiento común a todos los conjuntos
    resize = transforms.Resize(
        (image_size, image_size),
        interpolation=transforms.InterpolationMode.BILINEAR,
    )

    # aplicar modificaciones moderadas que preserven la identidad
    train_operations = [
        color_transform,
        resize,
        transforms.RandomAffine(
            degrees=8,
            translate=(0.05, 0.05),
            scale=(0.95, 1.05),
            interpolation=transforms.InterpolationMode.BILINEAR,
        ),
        transforms.ToTensor(),
    ]

    # utilizar únicamente transformaciones deterministas en evaluación
    eval_operations = [
        color_transform,
        resize,
        transforms.ToTensor(),
    ]

    # normalizar las imágenes en color con las estadísticas de imagenet
    if not grayscale:

        normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )

        train_operations.append(normalize)
        eval_operations.append(normalize)

    # construir los pipelines de transformación
    train_transform = transforms.Compose(train_operations)
    eval_transform = transforms.Compose(eval_operations)

    return train_transform, eval_transform