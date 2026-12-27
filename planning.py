"""Preset loading and transparent training-step estimates for Anima Studio."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


_PRESET_DIR = Path(__file__).parent / "presets"
_PRESET_FILES = {
    "Ilustración": "ilustracion.json",
    "Anime": "anime.json",
    "Pintura": "pintura.json",
    "3D": "3d.json",
}
_EPOCH_TARGETS = {
    "Ilustración": (8, 10, 12),
    "Anime": (7, 10, 13),
    "Pintura": (8, 9, 12),
    "3D": (6, 8, 11),
}


def presets() -> dict[str, dict[str, Any]]:
    """Load all built-in style presets from adjacent JSON files."""
    loaded: dict[str, dict[str, Any]] = {}
    for name, filename in _PRESET_FILES.items():
        path = _PRESET_DIR / filename
        try:
            values = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"No se pudo cargar el preset {name}: {exc}") from exc
        if not isinstance(values, dict):
            raise ValueError(f"El preset {name} debe ser un objeto JSON.")
        loaded[name] = values
    return loaded


def preset(name: str, images: int) -> dict[str, Any]:
    """Return a flat training config adjusted for the requested image count."""
    if isinstance(images, bool) or not isinstance(images, int) or images <= 0:
        raise ValueError("La cantidad de imágenes debe ser un entero mayor que cero.")
    try:
        config = presets()[name]
    except KeyError as exc:
        raise ValueError(f"Preset desconocido: {name}.") from exc
    epochs = _EPOCH_TARGETS[name]
    config["how_many"] = epochs[0] if images <= 75 else epochs[1] if images <= 150 else epochs[2]
    # Scale repeats down with dataset size; style-specific epochs keep total
    # exposure in a modest starting range, not a validated convergence target.
    config["num_repeats"] = max(1, math.ceil(200 / images))
    return config


def estimate(
    images: int,
    repeats: int,
    epochs: int,
    batch_size: int,
    accumulation: int = 1,
    *,
    max_steps: int | None = None,
    weighted_images: int | None = None,
) -> dict[str, int | float | str]:
    """Estimate optimizer steps, rounding partial batches up conservatively.

    ``weighted_images`` is the sum of ``count * repeats`` for custom subsets;
    when supplied, it replaces ``images * repeats`` in the exact raw formula.
    ``max_steps`` models trainers configured to stop at an explicit step cap.
    """
    values = {"imágenes": images, "repeats": repeats, "epochs": epochs,
              "batch_size": batch_size, "acumulación": accumulation}
    for label, value in values.items():
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{label.capitalize()} debe ser un entero mayor que cero.")
    if weighted_images is not None and (
        isinstance(weighted_images, bool) or not isinstance(weighted_images, int) or weighted_images <= 0
    ):
        raise ValueError("weighted_images debe ser un entero mayor que cero.")
    if max_steps is not None and (
        isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps <= 0
    ):
        raise ValueError("max_steps debe ser un entero mayor que cero.")

    presentations = weighted_images if weighted_images is not None else images * repeats
    raw = presentations * epochs / batch_size
    per_epoch = math.ceil(math.ceil(presentations / batch_size) / accumulation)
    estimated_total = per_epoch * epochs
    total = max_steps if max_steps is not None else estimated_total

    if images < 50 or images > 200:
        low, high = 0, 0
        warning = "El dataset está fuera del intervalo de referencia de 50 a 200 imágenes; no hay banda recomendada."
    elif images < 100:
        low, high = 1000, 4000
        warning = ""
    elif images < 150:
        low, high = 1500, 5000
        warning = ""
    else:
        low, high = 2000, 6000
        warning = ""
    if low and not low <= total <= high:
        warning = f"El total estimado ({total}) queda fuera de la banda orientativa de {low}–{high} steps."
    if accumulation > 1:
        extra = "El total ya incluye la acumulación de gradientes."
        warning = f"{warning} {extra}".strip()
    if max_steps is not None and max_steps != estimated_total:
        extra = f"Se detendrá en el step {max_steps}, no al completar un número fijo de epochs."
        warning = f"{warning} {extra}".strip()
    formula = (
        f"({presentations} imágenes ponderadas × {epochs} epochs) / {batch_size} batch"
        if weighted_images is not None
        else f"({images} imágenes × {repeats} repeats × {epochs} epochs) / {batch_size} batch"
    )
    return {"formula": formula, "raw": raw, "per_epoch": per_epoch, "total": total,
            "low": low, "high": high, "warning": warning}
