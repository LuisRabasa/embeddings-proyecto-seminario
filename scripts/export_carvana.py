"""Exporta Carvana al formato de identidades del curso."""

from pathlib import Path
from collections import Counter
import shutil


def main() -> None:

    source = Path("data/carvana_raw/train_images")
    destination = Path("data/carvana")

    if not source.is_dir():
        raise FileNotFoundError(source)

    counts = Counter()

    # agrupar las imágenes por identidad
    for image in sorted(source.rglob("*.jpg")):

        identity, view = image.stem.rsplit("_", 1)

        folder = destination / identity
        folder.mkdir(parents=True, exist_ok=True)

        # copiar la imagen conservando los datos originales
        shutil.copy2(image, folder / f"{view}.jpg")

        counts[identity] += 1

    # resumir las identidades y las imágenes exportadas
    print(f"Identidades: {len(counts)}")
    print(f"Imagenes: {sum(counts.values())}")
    print(f"Imagenes por identidad: {dict(Counter(counts.values()))}")
    print(f"Destino: {destination}")


if __name__ == "__main__":
    main()