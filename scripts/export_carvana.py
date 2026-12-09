
"""Convierte Carvana al formato de carpetas por identidad."""

import argparse
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageOps
from tqdm import tqdm


def export_carvana(zip_path, output_dir, size):

    output_dir.mkdir(parents=True, exist_ok=True)

    with ZipFile(zip_path) as archive:

        images = sorted(
            name for name in archive.namelist()
            if name.startswith("train_images/")
            and name.lower().endswith((".jpg", ".jpeg", ".png"))
        )

        if not images:
            raise ValueError("No se encontraron fotografías de Carvana.")

        identities = set()

        for name in tqdm(images, desc="Procesando Carvana"):

            stem = Path(name).stem
            identity, view = stem.rsplit("_", 1)

            identity_dir = output_dir / identity
            identity_dir.mkdir(parents=True, exist_ok=True)

            with archive.open(name) as file:
                with Image.open(file) as original:

                    image = ImageOps.pad(
                        original.convert("RGB"),
                        (size, size),
                        method=Image.Resampling.LANCZOS,
                        color=(0, 0, 0)
                    )

                    image.save(
                        identity_dir / f"{view}.jpg",
                        format="JPEG",
                        quality=90
                    )

            identities.add(identity)

    print("\nConversión completada.")
    print(f"Identidades: {len(identities)}")
    print(f"Imágenes: {len(images)}")
    print(f"Resolución: {size} x {size}")
    print(f"Destino: {output_dir}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Exporta Carvana al formato de identidades."
    )

    parser.add_argument(
        "--zip",
        type=Path,
        default=Path.home() / "datasets/carvana/carvana-image-masking-png.zip"
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/carvana")
    )

    parser.add_argument(
        "--size",
        type=int,
        default=96
    )

    args = parser.parse_args()

    export_carvana(args.zip, args.out, args.size)
