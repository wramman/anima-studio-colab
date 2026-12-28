"""Keeps a copy of the dataset in Google Drive while the work happens on the local disk of Colab.

The whole dataset is copied only when the person asks for it. Without that choice, the captions still go back beside
the images that already were in Drive: whoever prepared the folder there expects to find them in it.

Nothing is ever deleted in Drive: what leaves the dataset goes to the .archive folder of the project there.
"""
import json
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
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
        self.on, self.status = {}, {}  # ``on`` is True, False when it was turned off, or None when nobody chose.
        self.lone = {}  # {project: {caption: signature}} of the captions whose image is not in Drive.
        self.ours = {}  # {project: captions that this session has already written in Drive}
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
        except FileNotFoundError:
            on = None
        except (OSError, ValueError, AttributeError):
            on = False
        self.on[project.name] = on
        if on or self.follows(project):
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
        return dict(available=self.drive_root is not None, on=self.on.get(project.name) is True, captions=self.follows(project), **now)

    def follows(self, project):
        """Whether only the captions go back, beside the images that already were in Drive."""
        if self.drive_root is None or self.on.get(project.name, False) is not None:
            return False
        try:
            return any((self.remote(project) / tree).is_dir() for tree in TREES)
        except (OSError, ValueError):
            return False

    def _wake(self, project):
        with self.lock:
            if self.thread is None or not self.thread.is_alive():
                self.thread = threading.Thread(target=self._loop, args=(project.parent,), daemon=True)
                self.thread.start()

    def _loop(self, root):
        while True:
            for name, on in list(self.on.items()):
                if on:
                    self.sync(root / name)
                elif self.follows(root / name):
                    self.captions(root / name)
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

    def captions(self, project):
        """Copy the captions that changed beside their images in Drive. Returns the ones whose image is not there."""
        with self.lock:
            known, lone = self.known.setdefault(project.name, {}), self.lone.setdefault(project.name, {})
            ours, left = self.ours.setdefault(project.name, set()), 0
            try:
                folder = self.remote(project)
                local = {name: mark for name, mark in scan(project).items() if Path(name).suffix.lower() in dataset.CAPTION_EXTENSIONS}
                changed = [name for name, mark in local.items() if known.get(name) != mark and lone.get(name) != mark]
                pictures = {}
                for place in {Path(name).parent for name in changed}:
                    there = folder / place
                    pictures[place] = {path.stem for path in there.iterdir() if path.suffix.lower() in dataset.IMAGE_EXTENSIONS} if there.is_dir() else set()
                pending = [name for name in changed if Path(name).stem in pictures[Path(name).parent]]
                for name in changed:
                    lone.pop(name, None)
                lone.update({name: local[name] for name in changed if name not in pending})
                left, stamp = len(pending), datetime.now(timezone.utc).strftime("drive-%Y%m%d-%H%M%S")
                # Drive answers each small file slowly, but attends several at once. The text it had goes to .archive once.
                with ThreadPoolExecutor(8) as pool:
                    jobs = [(name, pool.submit(self._copy, project, folder, name, name in ours, stamp)) for name in pending]
                problem = None
                for name, job in jobs:
                    try:
                        job.result()
                        known[name] = local[name]
                        ours.add(name)
                        left -= 1
                    except (OSError, ValueError) as exc:
                        problem = exc
                if problem:
                    raise problem
                self.status[project.name] = dict(left=0, error="")
            except (OSError, ValueError) as exc:
                self.status[project.name] = dict(left=left, error=(getattr(exc, "strerror", None) or str(exc))[:200])
            return set(lone)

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
