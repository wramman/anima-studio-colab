"""Keeps a copy of the dataset in Google Drive while the work happens on the local disk of Colab.

Nothing is ever deleted in Drive: what leaves the dataset goes to the .archive folder of the project there.
"""
import json
import os
import shutil
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import dataset

MARK = "dataset-en-drive.json"
TREES = ("dataset", dataset.EXCLUDED)
KINDS = dataset.IMAGE_EXTENSIONS | dataset.CAPTION_EXTENSIONS


def signature(path):
    info = path.stat()
    return info.st_mtime_ns, info.st_size


def scan(project):
    """{relative path: signature} of the images and captions of a project."""
    found = {}
    for tree in TREES:
        if (project / tree).is_symlink():
            continue
        for current, dirs, files in os.walk(project / tree, followlinks=False):
            dirs[:] = [name for name in dirs if not (Path(current) / name).is_symlink()]
            for name in files:
                path = Path(current) / name
                if path.suffix.lower() in KINDS and not name.startswith(".") and not path.is_symlink():
                    try:
                        found[path.relative_to(project).as_posix()] = signature(path)
                    except FileNotFoundError:  # Moved meanwhile: the next round sees it.
                        pass
    return found


class Keeper:
    def __init__(self, drive_root, *, every=4):
        self.drive_root, self.every = drive_root, every
        self.lock = threading.RLock()
        self.known = {}  # {project: {relative path: signature of the local file that Drive already has}}
        self.met = set()  # Projects whose folder in Drive was already compared with the local one.
        self.on, self.status = {}, {}
        self.thread = None

    def remote(self, project):
        folder = self.drive_root / project.name
        if self.drive_root.is_symlink() or folder.is_symlink() or any((folder / name).is_symlink() for name in (*TREES, ".archive")):
            raise ValueError("La carpeta de Drive no puede contener enlaces simbólicos.")
        if not self.drive_root.parent.is_dir():
            raise OSError("Drive no está conectado")
        return folder

    def open(self, project, imported=()):
        """Called when a project is opened. ``imported`` are the files that have just come from Drive."""
        if self.drive_root is None:
            return
        self.known[project.name] = {name: signature(project / name) for name in imported}
        try:
            on = json.loads((self.remote(project) / MARK).read_text(encoding="utf-8")).get("guardar") is True
        except (OSError, ValueError, AttributeError):
            on = False
        self.on[project.name] = on
        if on:
            self._wake(project)

    def set(self, project, on):
        if self.drive_root is None:
            raise ValueError("Google Drive solo está disponible en Colab.")
        folder = self.remote(project)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / MARK).write_text(json.dumps({"guardar": bool(on)}), encoding="utf-8")
        self.on[project.name] = bool(on)
        if on:
            self.status[project.name] = dict(left=len(scan(project)), error="")
            self._wake(project)

    def state(self, project):
        now = self.status.get(project.name, dict(left=0, error=""))
        return dict(available=self.drive_root is not None, on=self.on.get(project.name, False), **now)

    def _wake(self, project):
        with self.lock:
            if self.thread is None or not self.thread.is_alive():
                self.thread = threading.Thread(target=self._loop, args=(project.parent,), daemon=True)
                self.thread.start()

    def _loop(self, root):
        while True:
            for name in [name for name, on in list(self.on.items()) if on]:
                self.sync(root / name)
            time.sleep(self.every * (5 if any(s["error"] for s in self.status.values()) else 1))

    def sync(self, project):
        """Bring Drive up to date. Copies go first, so an image that moves is never missing there."""
        with self.lock:
            known, left = self.known.setdefault(project.name, {}), 0
            try:
                if not (project / "dataset").is_dir():
                    return
                folder, local = self.remote(project), scan(project)
                stamp = datetime.now(timezone.utc).strftime("drive-%Y%m%d-%H%M%S")
                pending = [name for name, mark in local.items() if known.get(name) != mark]
                left = len(pending)
                for name in pending:
                    if not self.on.get(project.name):
                        return
                    self.status[project.name] = dict(left=left, error="")
                    try:
                        self._copy(project, folder, name, name in known, stamp)
                        known[name] = local[name]
                    except FileNotFoundError:
                        if (project / name).exists():
                            raise
                    left -= 1
                gone = {name for name in known if name not in local}
                if project.name not in self.met:
                    gone |= {name for name in scan(folder) if name not in local and self._replaced(name, local)}
                for name in gone:
                    self._retire(folder, name, stamp)
                    known.pop(name, None)
                self.met.add(project.name)
                self.status[project.name] = dict(left=0, error="")
            except (OSError, ValueError) as exc:
                self.status[project.name] = dict(left=left, error=(getattr(exc, "strerror", None) or str(exc))[:200])

    @staticmethod
    def _replaced(name, local):
        """An old copy in Drive of something that is now in the other tree or has another image format."""
        tree, rest = name.split("/", 1)
        path = Path(name)
        return f"{TREES[tree == TREES[0]]}/{rest}" in local or path.suffix.lower() in dataset.IMAGE_EXTENSIONS and any(
            path.with_suffix(suffix).as_posix() in local for suffix in dataset.IMAGE_EXTENSIONS)

    def _copy(self, project, folder, name, ours, stamp):
        source, target = project / name, folder / name
        if target.is_symlink() or any(part.is_symlink() for part in target.parents if folder in part.parents):
            raise ValueError("La carpeta de Drive no puede contener enlaces simbólicos.")
        target.parent.mkdir(parents=True, exist_ok=True)
        if not ours and target.exists():
            if target.stat().st_size == source.stat().st_size and target.read_bytes() == source.read_bytes():
                return
            self._retire(folder, name, stamp)
        part = target.with_name("." + target.name + ".part")
        try:
            shutil.copyfile(source, part)
            os.replace(part, target)
        except OSError:
            part.unlink(missing_ok=True)
            raise

    @staticmethod
    def _retire(folder, name, stamp):
        source, target = folder / name, folder / ".archive" / stamp / name
        if source.is_file() and not source.is_symlink():
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(source, target)
