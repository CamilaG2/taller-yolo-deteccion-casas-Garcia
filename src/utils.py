# src/utils.py
from pathlib import Path
from typing import Iterable, List
import csv

# Extensiones válidas de imágenes
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

def is_image_path(path: Path) -> bool:
    """
    Verifica si una ruta corresponde a una imagen válida.
    """
    return path.suffix.lower() in IMG_EXTS


def list_images_recursively(folder: Path) -> List[Path]:
    """
    Lista todas las imágenes dentro de una carpeta (recursivamente).
    """
    imgs: List[Path] = []
    for p in folder.rglob("*"):
        if p.is_file() and is_image_path(p):
            imgs.append(p)
    return sorted(imgs)


def ensure_dir(path: Path) -> None:
    """
    Crea la carpeta especificada si no existe.
    """
    path.mkdir(parents=True, exist_ok=True)


def write_csv(csv_path: Path, rows: Iterable[dict]) -> None:
    """
    Escribe un conjunto de diccionarios en un archivo CSV.
    """
    rows = list(rows)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
