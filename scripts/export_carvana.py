"""Convierte Carvana al formato del curso: una carpeta por auto.

El original trae las 16 fotos de cada auto juntas en una sola carpeta, con el
auto y la vista en el nombre:

    data/carvana_raw/train_images/<auto>_<vista>.jpg

y aquí quedan con la vista como nombre de archivo:

    data/carvana/<auto>/<vista>.jpg

Las originales miden 1918×1280. Se guardan reducidas a `--size` píxeles de
ancho, sin deformarlas: el modelo nunca las usa más grandes, y decodificar la
original completa en cada época es lo que hace lento el entrenamiento.

    python scripts/export_carvana.py
    python scripts/export_carvana.py --src data/carvana_muestra --out data/carvana_prueba
"""

import argparse
from collections import Counter
from pathlib import Path

from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, default=Path("data/carvana_raw"))
    parser.add_argument("--out", type=Path, default=Path("data/carvana"))
    parser.add_argument("--size", type=int, default=384, help="ancho final en píxeles")
    args = parser.parse_args()

    counts = Counter()
    for path in sorted((args.src / "train_images").glob("*.jpg")):
        # "00087a6bd4dc_05" → auto "00087a6bd4dc", vista "05"
        car, view = path.stem.rsplit("_", 1)
        folder = args.out / car
        folder.mkdir(parents=True, exist_ok=True)

        image = Image.open(path).convert("RGB")
        height = round(image.height * args.size / image.width)
        image = image.resize((args.size, height), Image.LANCZOS)
        image.save(folder / f"{view}.jpg", quality=95)
        counts[car] += 1

    print(f"{len(counts)} autos · {sum(counts.values())} imágenes en {args.out}")
    # si algún auto no tiene sus 16 vistas, aquí se nota
    print(f"fotos por auto: {dict(Counter(counts.values()))}")


if __name__ == "__main__":
    main()
