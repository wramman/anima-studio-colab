"""Safe local dataset operations for the Anima Studio notebook UI."""

from __future__ import annotations

import json
import os
import re
import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, UnidentifiedImageError

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CAPTION_EXTENSIONS = {".txt", ".caption"}
EXCLUDED = "excluidas"  # Beside dataset/, so the trainer never sees what is inside.
MAX_CAPTION_BYTES = 1_000_000


def _error(message: str) -> ValueError:
    return ValueError(message)


def _segment(value: str, label: str) -> str:
    if not isinstance(value, str) or not value or value in {".", ".."}:
        raise _error(f"{label}: valor no válido.")
    if Path(value).name != value or "/" in value or "\\" in value or "\x00" in value:
        raise _error(f"{label}: use un único nombre, sin rutas.")
    return value


def _project(project: Path) -> tuple[Path, Path]:
    project = Path(project).expanduser().absolute()
    if project.is_symlink():
        raise _error("El proyecto no puede ser un enlace simbólico.")
    root = project / "dataset"
    if root.is_symlink():
        raise _error("La carpeta dataset no puede ser un enlace simbólico.")
    resolved_project = project.resolve(strict=False)
    resolved_root = root.resolve(strict=False)
    if resolved_root.parent != resolved_project:
        raise _error("La ruta del dataset sale de la carpeta del proyecto.")
    if not resolved_project.is_dir() or not resolved_root.is_dir():
        raise _error("No se encontró la carpeta del proyecto o su dataset.")
    return resolved_project, resolved_root


def _folder(project: Path, folder: str) -> Path:
    _, root = _project(project)
    if not isinstance(folder, str) or folder in {"", "."}:
        return root
    _segment(folder, "Carpeta")
    relative = Path(folder)
    if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
        raise _error("La carpeta indicada no es válida.")
    target = root / relative
    cursor = root
    for part in relative.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise _error("No se permiten enlaces simbólicos dentro del dataset.")
    resolved = target.resolve(strict=False)
    if not resolved.is_relative_to(root):
        raise _error("La ruta indicada sale del dataset.")
    if not resolved.is_dir():
        raise _error("No se encontró la carpeta indicada.")
    return resolved


def _filename(filename: str) -> str:
    if not isinstance(filename, str) or not filename or Path(filename).name != filename or filename in {".", ".."}:
        raise _error("El nombre de archivo no es válido.")
    if "\x00" in filename or "/" in filename or "\\" in filename:
        raise _error("El nombre de archivo no puede contener rutas.")
    return filename


def _caption_extension(ext: str) -> str:
    if ext not in CAPTION_EXTENSIONS:
        raise _error("La extensión de caption debe ser .txt o .caption.")
    return ext


def _sidecars(directory: Path, stem: str) -> list[Path]:
    return [directory / f"{stem}{ext}" for ext in sorted(CAPTION_EXTENSIONS) if (directory / f"{stem}{ext}").exists()]


def _image_path(project: Path, folder: str, filename: str) -> Path:
    directory = _folder(project, folder)
    filename = _filename(filename)
    path = directory / filename
    if path.is_symlink() or not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
        raise _error("No se encontró una imagen válida.")
    return path


def image_path(project: Path, folder: str, filename: str) -> Path:
    """Return a validated image path inside the dataset."""
    return _image_path(project, folder, filename)


def project_path(root: Path, name: str) -> Path:
    """Create and return ``root/name`` with its dataset directory."""
    name = _segment(name, "Proyecto")
    root = Path(root).expanduser().absolute()
    if root.is_symlink():
        raise _error("La carpeta de proyectos no puede ser un enlace simbólico.")
    root.mkdir(parents=True, exist_ok=True)
    root = root.resolve()
    project = root / name
    if project.is_symlink():
        raise _error("El proyecto no puede ser un enlace simbólico.")
    project.mkdir(exist_ok=True)
    dataset = project / "dataset"
    if dataset.is_symlink():
        raise _error("La carpeta dataset no puede ser un enlace simbólico.")
    dataset.mkdir(exist_ok=True)
    return project


def folders(project: Path) -> list[str]:
    _, root = _project(project)
    names = ["."]
    for path in root.iterdir():
        if path.is_symlink():
            raise _error("No se permiten enlaces simbólicos dentro del dataset.")
        if path.is_dir():
            names.append(path.relative_to(root).as_posix())
    return sorted(names, key=lambda value: (value != ".", value.casefold()))


def create_folder(project: Path, folder: str) -> None:
    _, root = _project(project)
    _segment(folder, "Carpeta")
    relative = Path(folder)
    if relative.is_absolute() or not relative.parts or any(part in {"", ".", ".."} for part in relative.parts):
        raise _error("La carpeta indicada no es válida.")
    target = root / relative
    cursor = root
    for part in relative.parts:
        cursor /= part
        if cursor.is_symlink():
            raise _error("No se permiten enlaces simbólicos dentro del dataset.")
    if not target.resolve(strict=False).is_relative_to(root):
        raise _error("La ruta indicada sale del dataset.")
    target.mkdir(parents=True, exist_ok=True)


def images(project: Path, folder: str) -> list[str]:
    directory = _folder(project, folder)
    result = []
    for path in directory.iterdir():
        if path.is_symlink():
            raise _error("No se permiten enlaces simbólicos dentro del dataset.")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            result.append(path.name)
    return sorted(result, key=str.casefold)


def upload(project: Path, folder: str, paths: list[str], ext: str) -> str:
    """Validate and copy Gradio temporary uploads without replacing files."""
    ext = _caption_extension(ext)
    directory = _folder(project, folder)
    if not paths:
        raise _error("Seleccione al menos una imagen.")
    sources: list[Path] = []
    for raw in paths:
        source = Path(raw)
        if source.is_symlink() or not source.is_file():
            raise _error("No se pudo leer uno de los archivos seleccionados.")
        suffix = source.suffix.lower()
        if suffix not in IMAGE_EXTENSIONS | CAPTION_EXTENSIONS:
            raise _error("Formato no admitido; use JPG, JPEG, PNG, WEBP, BMP, TXT o CAPTION.")
        if suffix in IMAGE_EXTENSIONS:
            try:
                with Image.open(source) as candidate:
                    candidate.verify()
            except (OSError, UnidentifiedImageError) as exc:
                raise _error(f"La imagen {source.name} no es válida.") from exc
        else:
            if source.stat().st_size > MAX_CAPTION_BYTES:
                raise _error("El caption supera el tamaño máximo permitido.")
            try:
                source.read_text(encoding="utf-8")
            except (OSError, UnicodeError) as exc:
                raise _error(f"El caption {source.name} no es UTF-8 válido.") from exc
        sources.append(source)

    by_stem: dict[str, list[Path]] = {}
    for source in sources:
        by_stem.setdefault(source.stem.casefold(), []).append(source)
    if any(sum(source.suffix.lower() in IMAGE_EXTENSIONS for source in group) > 1 for group in by_stem.values()):
        raise _error("Hay imágenes con el mismo nombre base; cambie el nombre de los archivos antes de subirlos.")
    if any(sum(source.suffix.lower() in CAPTION_EXTENSIONS for source in group) > 1 for group in by_stem.values()):
        raise _error("Hay captions duplicados para una misma imagen.")

    planned: list[tuple[Path, Path]] = []
    image_sources = [source for source in sources if source.suffix.lower() in IMAGE_EXTENSIONS]
    if not image_sources:
        raise _error("Seleccione al menos una imagen para cargar.")
    caption_sources = {source.stem.casefold(): source for source in sources if source.suffix.lower() in CAPTION_EXTENSIONS}
    existing_stems = {
        path.stem.casefold()
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS | CAPTION_EXTENSIONS
    }
    for image_source in image_sources:
        stem = image_source.stem
        if stem.casefold() in existing_stems:
            raise _error(f"Ya existe una imagen llamada {image_source.name}; no se sobrescribió ningún archivo.")
        image_target = directory / image_source.name
        caption_source = caption_sources.get(stem.casefold())
        caption_target = directory / f"{stem}{caption_source.suffix.lower() if caption_source else ext}"
        planned.extend([(image_source, image_target)])
        if caption_source:
            planned.append((caption_source, caption_target))
        else:
            planned.append((Path(), caption_target))
    if any(target.exists() or target.is_symlink() for _, target in planned):
        raise _error("Ya existe un archivo de destino; no se sobrescribió ningún archivo.")
    if any(source.suffix.lower() in CAPTION_EXTENSIONS and source.stem.casefold() not in {p.stem.casefold() for p in image_sources} for source in sources):
        raise _error("Cada caption que subas debe corresponder a una imagen del mismo lote.")

    completed: list[Path] = []
    try:
        for source, target in planned:
            if source == Path():
                target.write_text("", encoding="utf-8")
            else:
                shutil.copyfile(source, target)
            completed.append(target)
    except OSError as exc:
        for target in completed:
            target.unlink(missing_ok=True)
        raise _error("No se pudo completar la carga; se revirtieron los archivos copiados.") from exc
    return f"Se cargaron {len(image_sources)} imagen(es) correctamente."


def read_caption(project: Path, folder: str, filename: str, ext: str) -> str:
    ext = _caption_extension(ext)
    image = _image_path(project, folder, filename)
    caption = image.with_suffix(ext)
    if caption.is_symlink():
        raise _error("El caption no puede ser un enlace simbólico.")
    if not caption.exists():
        return ""
    if caption.stat().st_size > MAX_CAPTION_BYTES:
        raise _error("El caption supera el tamaño máximo permitido.")
    try:
        return caption.read_text(encoding="utf-8")
    except UnicodeError as exc:
        raise _error("El caption no contiene texto UTF-8 válido.") from exc


def save_caption(project: Path, folder: str, filename: str, ext: str, text: str) -> None:
    ext = _caption_extension(ext)
    image = _image_path(project, folder, filename)
    if not isinstance(text, str) or len(text.encode("utf-8")) > MAX_CAPTION_BYTES:
        raise _error("El caption debe ser texto UTF-8 de hasta 1 MB.")
    caption = image.with_suffix(ext)
    if caption.is_symlink():
        raise _error("El caption no puede ser un enlace simbólico.")
    if caption.exists():
        project_root, _ = _project(project)
        backup_dir = project_root / ".caption_backups"
        if backup_dir.is_symlink():
            raise _error("Carpeta de respaldo no válida.")
        backup_dir.mkdir(parents=True, exist_ok=True)
        backup_name = f"{image.parent.name}-{image.stem}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}-{uuid.uuid4().hex[:8]}{ext}"
        shutil.copyfile(caption, backup_dir / backup_name)
    temp = caption.with_name(f".{caption.name}.{uuid.uuid4().hex}.tmp")
    try:
        temp.write_text(text, encoding="utf-8")
        os.replace(temp, caption)
    finally:
        temp.unlink(missing_ok=True)


def preview(project: Path, folder: str, filename: str) -> Image.Image:
    path = _image_path(project, folder, filename)
    try:
        with Image.open(path) as source:
            result = source.convert("RGB")
            result.thumbnail((512, 512))
            return result
    except (OSError, UnidentifiedImageError) as exc:
        raise _error("No se pudo generar la vista previa de la imagen.") from exc


def _pair_paths(project: Path, folder: str, filename: str) -> tuple[Path, list[Path]]:
    image = _image_path(project, folder, filename)
    return image, [image, *_sidecars(image.parent, image.stem)]


def move_pair(project: Path, folder: str, filename: str, destination: str) -> None:
    image, sources = _pair_paths(project, folder, filename)
    target_dir = _folder(project, destination)
    if target_dir == image.parent:
        raise _error("La imagen ya está en esa carpeta.")
    _move_files(image, sources, target_dir)


def _move_files(image: Path, sources: list[Path], target_dir: Path) -> None:
    if any(p.stem.casefold() == image.stem.casefold() and p.suffix.lower() in IMAGE_EXTENSIONS | CAPTION_EXTENSIONS
           for p in target_dir.iterdir()):
        raise _error("Ya existe una imagen o un caption con ese nombre base en la carpeta de destino.")
    targets = [target_dir / source.name for source in sources]
    if any(path.exists() or path.is_symlink() for path in targets):
        raise _error("Ya existe un archivo con ese nombre en la carpeta de destino.")
    moved: list[tuple[Path, Path]] = []
    try:
        for source, target in zip(sources, targets):
            source.rename(target)
            moved.append((source, target))
    except OSError as exc:
        for source, target in reversed(moved):
            target.rename(source)
        raise _error("No se pudo mover el conjunto completo; se restauró su ubicación.") from exc


def _excluded_folder(project: Path, folder: str) -> Path:
    root, _ = _project(project)
    target = root / EXCLUDED
    if folder not in {"", "."}:
        target = target / _segment(folder, "Carpeta")
    if (root / EXCLUDED).is_symlink() or target.is_symlink():
        raise _error("La carpeta de imágenes excluidas no puede ser un enlace simbólico.")
    return target


def locate(project: Path, folder: str, filename: str) -> Path:
    """Return the path of an image that may be in the dataset or among the excluded ones."""
    path = _excluded_folder(project, folder) / _filename(filename)
    if path.is_file() and not path.is_symlink() and path.suffix.lower() in IMAGE_EXTENSIONS:
        return path
    return _image_path(project, folder, filename)


def gallery(project: Path) -> list[dict]:
    """List every image of the project as {folder, name, included}, excluded ones in their usual place."""
    found = [(folder, name, True) for folder in folders(project) for name in images(project, folder)]
    root = _excluded_folder(project, ".")
    if root.is_dir():
        for directory in [root, *(path for path in root.iterdir() if path.is_dir() and not path.is_symlink())]:
            folder = "." if directory == root else directory.name
            found += [(folder, path.name, False) for path in directory.iterdir()
                      if path.is_file() and not path.is_symlink() and path.suffix.lower() in IMAGE_EXTENSIONS]
    found.sort(key=lambda row: (row[0] != ".", row[0].casefold(), row[1].casefold()))
    return [{"folder": folder, "name": name, "included": included} for folder, name, included in found]


def set_included(project: Path, pairs: list[tuple[str, str]], included: bool) -> list[str]:
    """Move images and their captions into or out of the training set. Returns the problems found."""
    problems = []
    for folder, filename in pairs:
        try:
            source = locate(project, folder, filename)
            if (source.parent != _excluded_folder(project, folder)) == included:
                continue
            if included:
                if folder not in {"", "."}:
                    create_folder(project, folder)
                target = _folder(project, folder)
            else:
                target = _excluded_folder(project, folder)
                target.mkdir(parents=True, exist_ok=True)
            _move_files(source, [source, *_sidecars(source.parent, source.stem)], target)
        except (ValueError, OSError) as exc:
            problems.append(f"{filename}: {exc}")
    return problems


def folder_path(project: Path, folder: str) -> Path:
    """Return a validated folder of the dataset."""
    return _folder(project, folder)


def _write_new(target: Path, data: bytes) -> None:
    temp = target.with_name(f".{uuid.uuid4().hex}.tmp")
    try:
        temp.write_bytes(data)
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)


def add_image(project: Path, folder: str, source: Path, data: bytes | None, ext: str) -> str:
    """Add an image with an empty caption, under a free name. ``data`` is its reduced JPEG, when there is one."""
    directory, ext = _folder(project, folder), _caption_extension(ext)
    taken = {path.stem.casefold() for place in (directory, _excluded_folder(project, folder)) if place.is_dir()
             for path in place.iterdir()}
    stem, number = source.stem, 1
    while stem.casefold() in taken:
        number += 1
        stem = f"{source.stem}_{number}"
    target = directory / (stem + (".jpg" if data else source.suffix.lower()))
    _write_new(target, data or source.read_bytes())
    target.with_suffix(ext).write_text("", encoding="utf-8")
    return target.name


def replace_image(project: Path, folder: str, filename: str, data: bytes) -> str:
    """Put a reduced JPEG in the place of an image, keeping its caption. The original goes to .archive/."""
    image = _image_path(project, folder, filename)
    target = image.with_suffix(".jpg")
    if target != image and (target.exists() or target.is_symlink()):
        raise _error("Ya existe otra imagen con el mismo nombre base.")
    root, _ = _project(project)
    archive = root / ".archive"
    if archive.is_symlink():
        raise _error("La carpeta de archivo no puede ser un enlace simbólico.")
    kept = archive / f"original-{image.stem}-{uuid.uuid4().hex[:8]}"
    kept.mkdir(parents=True)
    image.rename(kept / image.name)
    try:
        _write_new(target, data)
    except OSError:
        (kept / image.name).rename(image)
        raise
    return target.name


def archive_pair(project: Path, folder: str, filename: str) -> None:
    image, sources = _pair_paths(project, folder, filename)
    project_root, dataset_root = _project(project)
    archive_root = project_root / ".archive"
    if archive_root.is_symlink():
        raise _error("La carpeta de archivo no puede ser un enlace simbólico.")
    archive_root.mkdir(exist_ok=True)
    if not archive_root.resolve().is_relative_to(project_root):
        raise _error("La ruta de archivo sale del proyecto.")
    relative_folder = image.parent.relative_to(dataset_root)
    archive_parent = archive_root / relative_folder
    cursor = archive_root
    for part in relative_folder.parts:
        cursor /= part
        if cursor.is_symlink():
            raise _error("No se permiten enlaces simbólicos en el archivo.")
    if not archive_parent.resolve(strict=False).is_relative_to(archive_root.resolve()):
        raise _error("La ruta de archivo sale de su carpeta.")
    archive_dir = archive_parent / f"{image.stem}-{uuid.uuid4().hex[:8]}"
    archive_dir.mkdir(parents=True)
    moved: list[tuple[Path, Path]] = []
    try:
        for source in sources:
            target = archive_dir / source.name
            source.rename(target)
            moved.append((source, target))
    except OSError as exc:
        for source, target in reversed(moved):
            target.rename(source)
        shutil.rmtree(archive_dir, ignore_errors=True)
        raise _error("No se pudo archivar el conjunto completo; se restauró su ubicación.") from exc


def read_captions(project: Path, ext: str) -> dict[str, dict[str, str]]:
    """Return every caption as ``{folder: {image: text}}``; a missing sidecar is an empty string."""
    ext = _caption_extension(ext)
    listed = {name: images(project, name) for name in folders(project)}
    pairs = [(folder, filename) for folder, names in listed.items() for filename in names]
    # Drive answers each small read slowly, but attends several at once.
    with ThreadPoolExecutor(8) as pool:
        texts = pool.map(lambda pair: read_caption(project, *pair, ext), pairs)
        result: dict[str, dict[str, str]] = {name: {} for name in listed}
        for (folder, filename), text in zip(pairs, texts):
            result[folder][filename] = text
    return result


def coverage(captions: dict[str, dict[str, str]], trigger: str) -> dict:
    """Count images, empty captions and captions without the trigger."""
    texts = [text for group in captions.values() for text in group.values()]
    return {"counts": {folder: len(group) for folder, group in captions.items()}, "total": len(texts),
            "missing": sum(not text.strip() for text in texts),
            "without_trigger": sum(trigger.casefold() not in text.casefold() for text in texts) if trigger else 0}


def count_report(project: Path, ext: str, trigger: str) -> dict:
    return coverage(read_captions(project, ext), trigger)


# --- Captions en lote -------------------------------------------------------

BULK_MODES = ("inicio", "final", "reemplazar", "quitar", "lineas")
BULK_SCOPES = ("todas", "vacias", "sin_trigger", "seleccion")


def _tags(text: str) -> list[str]:
    return [tag.strip() for tag in re.split(r"[,\n]", text) if tag.strip()]


def _join(left: str, right: str) -> str:
    if not left or not right:
        return left or right
    return left + (" " if left.endswith((".", "!", "?")) else ", ") + right


def compose_caption(current: str, text: str, mode: str) -> str:
    """Combine one caption with the bulk text. Running it twice gives the same result."""
    current = current.strip()
    block = ", ".join(line.strip().strip(",").strip() for line in text.splitlines() if line.strip(" ,\t"))
    if mode in ("reemplazar", "lineas"):
        return block
    wanted = {tag.casefold() for tag in _tags(block)}
    present = _tags(current)
    if mode == "final":
        known = {tag.casefold() for tag in present}
        if not wanted & known:
            return _join(current, block)
        return _join(current, ", ".join(tag for tag in _tags(block) if tag.casefold() not in known))
    # Only rewrite the original punctuation when a repeated tag has to be removed.
    kept = [tag for tag in present if tag.casefold() not in wanted]
    rest = current if len(kept) == len(present) else ", ".join(kept)
    if mode == "quitar":
        return rest
    if mode == "inicio":
        return _join(block, rest)
    raise _error("Elija cómo aplicar el texto.")


def bulk_targets(captions: dict[str, dict[str, str]], folder: str, scope: str, trigger: str,
                 name_filter: str = "", picks: list[str] | None = None, every_folder: bool = False) -> list[tuple[str, str]]:
    """List the (folder, image) pairs that a bulk edit reaches."""
    if scope == "seleccion":
        group = captions.get(folder, {})
        return [(folder, name) for name in group if name in set(picks or [])]
    if scope == "sin_trigger" and not trigger:
        raise _error("Escriba el trigger de estilo para usar el grupo «Sin trigger».")
    if scope not in BULK_SCOPES:
        raise _error("Elija a qué imágenes aplicar el texto.")
    result = []
    for group in captions if every_folder else [folder]:
        for name, text in captions.get(group, {}).items():
            if (name_filter or "").strip().casefold() not in name.casefold():
                continue
            if scope == "vacias" and text.strip():
                continue
            if scope == "sin_trigger" and trigger.casefold() in text.casefold():
                continue
            result.append((group, name))
    return result


def plan_bulk(captions: dict[str, dict[str, str]], targets: list[tuple[str, str]], text: str, mode: str) -> list[dict]:
    """Compute the changes without touching any file; images left as they were are omitted."""
    if mode not in BULK_MODES:
        raise _error("Elija cómo aplicar el texto.")
    if not targets:
        raise _error("Ninguna imagen coincide con el grupo elegido.")
    if not _tags(text):
        raise _error("Escriba el texto que quiere aplicar.")
    if len(text.encode("utf-8")) > MAX_CAPTION_BYTES:
        raise _error("El texto debe ocupar menos de 1 MB.")
    texts = [text] * len(targets)
    if mode == "lineas":
        texts = [line for line in text.splitlines() if line.strip(" ,\t")]
        if len(texts) != len(targets):
            raise _error(f"Hay {len(texts)} líneas para {len(targets)} imágenes. Escriba una línea por imagen.")
    changes = []
    for (folder, name), piece in zip(targets, texts):
        before = captions[folder][name]
        after = compose_caption(before, piece, mode)
        if after != before.strip():
            changes.append({"folder": folder, "image": name, "before": before, "after": after})
    return changes


def _write_texts(project: Path, ext: str, rows: list[tuple[str, str, str]]) -> int:
    def write(row):
        folder, name, text = row
        caption = _image_path(project, folder, name).with_suffix(ext)
        if caption.is_symlink():
            raise _error("El caption no puede ser un enlace simbólico.")
        temp = caption.with_name(f".{caption.name}.{uuid.uuid4().hex}.tmp")
        try:
            temp.write_text(text, encoding="utf-8")
            os.replace(temp, caption)
        finally:
            temp.unlink(missing_ok=True)

    failed = []
    with ThreadPoolExecutor(8) as pool:
        for row, job in [(row, pool.submit(write, row)) for row in rows]:
            try:
                job.result()
            except (OSError, ValueError):
                failed.append(row[1])
    if failed:
        raise _error(f"No se pudieron escribir {len(failed)} de {len(rows)} captions (por ejemplo, {failed[0]}). "
                     "Use «Deshacer último lote» para volver al estado anterior.")
    return len(rows)


def _backup_dir(project: Path) -> Path:
    root, _ = _project(project)
    folder = root / ".caption_backups"
    if folder.is_symlink():
        raise _error("Carpeta de respaldo no válida.")
    folder.mkdir(exist_ok=True)
    return folder


def apply_bulk(project: Path, ext: str, changes: list[dict]) -> int:
    """Write a planned bulk edit, keeping the previous texts in a single journal file."""
    ext = _caption_extension(ext)
    if not changes:
        raise _error("No hay cambios: las imágenes elegidas ya tienen ese texto.")
    with ThreadPoolExecutor(8) as pool:
        now = list(pool.map(lambda c: read_caption(project, c["folder"], c["image"], ext), changes))
    if any(text != change["before"] for text, change in zip(now, changes)):
        raise _error("Algunos captions cambiaron en el proyecto. Pulse «Volver a leer el dataset» y repita.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    journal = _backup_dir(project) / f"lote-{stamp}.json"
    journal.write_text(json.dumps({"ext": ext, "changes": changes}, ensure_ascii=False, indent=1), encoding="utf-8")
    return _write_texts(project, ext, [(c["folder"], c["image"], c["after"]) for c in changes])


def can_undo_bulk(project: Path) -> bool:
    return any(_backup_dir(project).glob("lote-*.json"))


def undo_bulk(project: Path) -> tuple[int, int]:
    """Restore the latest bulk edit. Captions edited afterwards are kept; returns (restored, kept)."""
    journals = sorted(_backup_dir(project).glob("lote-*.json"))
    if not journals:
        raise _error("No hay ningún lote que deshacer en este proyecto.")
    record = json.loads(journals[-1].read_text(encoding="utf-8"))
    ext, rows, kept = _caption_extension(record["ext"]), [], 0
    for change in record["changes"]:
        try:
            current = read_caption(project, change["folder"], change["image"], ext)
        except ValueError:  # The image was moved or archived after the bulk edit.
            kept += 1
            continue
        if current == change["after"]:
            rows.append((change["folder"], change["image"], change["before"]))
        elif current != change["before"]:
            kept += 1
    restored = _write_texts(project, ext, rows)
    journals[-1].rename(journals[-1].with_suffix(".deshecho"))
    return restored, kept
