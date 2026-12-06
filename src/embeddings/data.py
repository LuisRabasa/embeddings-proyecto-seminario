
"""Carga, separación y transformación de imágenes por identidad."""

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image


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
    """Separa identidades de entrenamiento y prueba sin fuga."""

    root = Path(root)
    rng = random.Random(seed)

    # 1. Identificar imágenes válidas por identidad.
    images_by_id = {}

    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue

        images = sorted(
            path for path in folder.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        # Cada identidad debe tener al menos dos imágenes.
        if len(images) >= max(2, min_images):
            images_by_id[folder.name] = images

    identities = sorted(images_by_id)

    # 2. Seleccionar las identidades de prueba.
    if test_ids is not None:
        test_set = {str(identity) for identity in test_ids}
    else:
        shuffled_ids = identities.copy()
        rng.shuffle(shuffled_ids)

        n_test = round(len(identities) * test_frac)

        if test_frac > 0 and len(identities) >= 2:
            n_test = max(1, min(n_test, len(identities) - 1))

        test_set = set(shuffled_ids[:n_test])

    train = []
    val = []
    gallery = []
    query = []

    # 3. Construir primero los conjuntos de prueba.
    for identity in identities:
        if identity not in test_set:
            continue

        images = images_by_id[identity].copy()
        rng.shuffle(images)

        n_gallery = round(len(images) * gallery_frac)
        n_gallery = max(1, min(n_gallery, len(images) - 1))

        gallery.extend(
            (path, identity) for path in images[:n_gallery]
        )

        query.extend(
            (path, identity) for path in images[n_gallery:]
        )

    # 4. Construir entrenamiento y validación.
    for identity in identities:
        if identity in test_set:
            continue

        images = images_by_id[identity].copy()
        rng.shuffle(images)

        n_val = 0

        if val_frac > 0 and len(images) >= 3:
            n_val = round(len(images) * val_frac)
            n_val = max(1, min(n_val, len(images) - 2))

        val.extend(
            (path, identity) for path in images[:n_val]
        )

        train.extend(
            (path, identity) for path in images[n_val:]
        )

    return Split(
        train=train,
        val=val,
        gallery=gallery,
        query=query,
    )


class IdentityImageDataset(Dataset):
    """Carga imágenes bajo demanda y asigna etiquetas por identidad."""

    def __init__(
        self,
        items: list[Item],
        transform: Callable,
        grayscale: bool = True,
    ):
        self.paths = [str(path) for path, _ in items]
        self.identities = [identity for _, identity in items]

        self.transform = transform
        self.grayscale = grayscale

        # Etiquetas enteras según el orden de las identidades.
        unique_ids = sorted(set(self.identities))

        self.class_to_idx = {
            identity: idx
            for idx, identity in enumerate(unique_ids)
        }

        self.num_classes = len(unique_ids)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:

        # Abrir únicamente la imagen solicitada.
        with Image.open(self.paths[i]) as image:
            mode = "L" if self.grayscale else "RGB"
            image = image.convert(mode)
            tensor = self.transform(image)

        label = self.class_to_idx[self.identities[i]]

        return tensor, label


def build_transforms(
    image_size: int,
    grayscale: bool = True,
) -> tuple[Callable, Callable]:
    """Construye transformaciones de entrenamiento y evaluación."""

    mode = "L" if grayscale else "RGB"

    train_steps = [
        transforms.Lambda(lambda image: image.convert(mode)),
        transforms.Resize((image_size, image_size)),
        transforms.RandomAffine(
            degrees=5,
            translate=(0.05, 0.05),
            scale=(0.95, 1.05),
        ),
        transforms.ToTensor(),
    ]

    eval_steps = [
        transforms.Lambda(lambda image: image.convert(mode)),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ]

    # Normalización para imágenes RGB y modelos preentrenados.
    if not grayscale:
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]

        train_steps.append(
            transforms.Normalize(mean=mean, std=std)
        )

        eval_steps.append(
            transforms.Normalize(mean=mean, std=std)
        )

    return (
        transforms.Compose(train_steps),
        transforms.Compose(eval_steps),
    )
