"""The settings of a training as a file: written in JSON or TOML, read back and checked field by field."""
import json
import math
import os
import re
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import trainer

MARK, VERSION, LIMIT = "anima_studio", 1, 256 * 1024
FORMATS = ("json", "toml")
FOLDER = "anima-studio-configuraciones"
BESIDE = "configuracion.json"  # In the folder of each training, with its LoRA files.
# They belong to one project, so another project keeps its own.
OWN = ("output_name",)
PATHS = ("optional_custom_training_model", "continue_from_lora", "llm_adapter_path", "t5_tokenizer_path")


def moment(zone=""):
    """The time where the person is: Colab machines run in UTC."""
    try:
        return datetime.now(ZoneInfo(zone))
    except (ValueError, OSError, KeyError):  # An unknown zone raises a KeyError.
        return datetime.now(timezone.utc)


def record(project, settings, trigger, overrides, when):
    """Only known settings go in: anything else that reaches this point is left out."""
    return {MARK: VERSION, "project": project or "", "created": when.isoformat(timespec="minutes"),
            "trigger": trigger or "", "repeats": overrides or "",
            "settings": {key: "" if settings.get(key) is None else settings[key] for key in trainer.defaults() if key in settings}}


def _toml(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    return json.dumps(str(value), ensure_ascii=False).replace("\x7f", "\\u007f")


def write(data, form, labels=None):
    if form == "json":
        return json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    if form != "toml":
        raise ValueError("Elija JSON o TOML.")
    top = [f"{key} = {_toml(value)}" for key, value in data.items() if key != "settings"]
    rows = [f"{key} = {_toml(value)}" + (f"  # {labels[key]}" if labels and key in labels else "") for key, value in data["settings"].items()]
    return "\n".join(["# Configuración de entrenamiento de Anima Studio", *top, "", "[settings]", *rows]) + "\n"


def file_name(project, settings, when, form):
    name = re.sub(r"[^\w .-]", "", project or "").strip(" .") or "anima-studio"
    return f"{name}_{trainer.model_acronym(settings)}_{when:%d-%m-%Y_%H%M}.{form}"


def _checked(key, value, usual):
    """The value with the type of its field. Raises when it does not fit."""
    if isinstance(usual, bool):
        if not isinstance(value, bool):
            raise ValueError
    elif isinstance(usual, (int, float)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError
        if isinstance(usual, int):
            if value != int(value):
                raise ValueError
            value = int(value)
    elif not isinstance(value, str) or len(value) > 4000:
        raise ValueError
    if key in trainer.CHOICES and value not in trainer.CHOICES[key]:
        raise ValueError
    return value


def read(text):
    """Understand an exported file, and also the plan.json and settings.json that every training leaves."""
    if not isinstance(text, str) or len(text.encode("utf-8", "replace")) > LIMIT:
        raise ValueError("El archivo es demasiado grande para ser una configuración.")
    text = text.lstrip("\ufeff").strip()
    if not text:
        raise ValueError("El archivo está vacío.")
    try:
        data = json.loads(text) if text.startswith("{") else tomllib.loads(text)
    except (ValueError, RecursionError):
        raise ValueError("No se pudo leer el archivo. Debe ser un JSON o un TOML válido.") from None
    if data.get(MARK, VERSION) != VERSION:
        raise ValueError("Esta configuración es de una versión más nueva de Anima Studio.")
    usual = trainer.defaults()
    source = data["settings"] if isinstance(data.get("settings"), dict) else data
    found = {key: value for key, value in source.items() if key in usual}
    if not found:
        raise ValueError("El archivo no contiene ajustes de Anima Studio.")
    settings, wrong = {}, []
    for key, value in found.items():
        try:
            settings[key] = _checked(key, value, usual[key])
        except (ValueError, TypeError, OverflowError):
            wrong.append(key)
    if not settings:
        raise ValueError("Ningún ajuste del archivo tiene un valor admitido.")
    def words(key):
        return data[key] if isinstance(data.get(key), str) and len(data[key]) < 4000 else ""
    return dict(settings=settings, wrong=wrong, absent=[key for key in usual if key not in found],
                unknown=len(source) - len(found) if source is not data else 0,
                project=words("project"), created=words("created"), trigger=words("trigger"), repeats=words("repeats"))


def store(folder, name, data):
    """Keep the settings of a training that starts. The same training brings its file up to date."""
    folder = Path(folder)
    if folder.is_symlink():
        raise ValueError("La carpeta de configuraciones no puede ser un enlace.")
    folder.mkdir(parents=True, exist_ok=True)
    target, part = folder / name, folder / f".{name}.part"
    if target.is_symlink() or part.is_symlink():
        raise ValueError("El archivo de configuración no puede ser un enlace.")
    try:
        part.write_text(write(data, "json"), encoding="utf-8")
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)
    return target


def _files(folder):
    folder = Path(folder)
    if folder.is_symlink() or not folder.is_dir():
        return []
    return [path for path in folder.iterdir() if path.suffix.lower() in (".json", ".toml") and not path.is_symlink() and path.is_file()]


def saved(folder, limit=30):
    """The newest first."""
    rows = sorted(((path.stat().st_mtime, path.name) for path in _files(folder)), reverse=True)
    return [dict(name=name, when=when) for when, name in rows[:limit]]


def load(folder, name):
    for path in _files(folder):
        if path.name == name:
            if path.stat().st_size > LIMIT:
                break
            return path.read_text(encoding="utf-8-sig")
    raise ValueError("Esa configuración ya no está en la carpeta.")
