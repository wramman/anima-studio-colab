"""Create and curate a dataset: download images, find the ones that repeat, reduce their size and store them."""
import base64
import io
import re
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote, quote_plus, urlparse

from PIL import Image, ImageOps

import dataset
from autocaption import HOME, Runner
from fetcher import FORBIDDEN, words

HEAVY = 2 * 1024 ** 2
SHORTEST = 1024  # The largest training resolution: halving below it would lose detail that is used.
FIELDS = {"username": "Usuario", "password": "Clave API", "api-key": "Clave API", "user-id": "ID de usuario",
          "refresh-token": "Refresh token", "client-id": "Client ID", "client-secret": "Client secret"}
# name, note, address of a search ("" when only links work), account fields
SOURCES = {
    "danbooru": ("Danbooru", "Etiquetas de anime", "https://danbooru.donmai.us/posts?tags={plus}", ["username", "password"]),
    "gelbooru": ("Gelbooru", "Suele pedir clave API", "https://gelbooru.com/index.php?page=post&s=list&tags={plus}", ["api-key", "user-id"]),
    "safebooru": ("Safebooru", "Etiquetas de anime, sin cuenta", "https://safebooru.org/index.php?page=post&s=list&tags={plus}", []),
    "pixiv": ("Pixiv", "Requiere cuenta", "https://www.pixiv.net/en/tags/{path}/artworks", ["refresh-token"]),
    "deviantart": ("DeviantArt", "Puede pedir cuenta", "https://www.deviantart.com/search?q={plus}", ["client-id", "client-secret"]),
}
MORE = {
    "": ("Cualquier enlace compatible", "", "", []),
    "animepictures": ("Anime-Pictures", "", "https://anime-pictures.net/posts?search_tag={plus}", []),
    "artstation": ("ArtStation", "", "https://www.artstation.com/search?query={plus}", []),
    "behance": ("Behance", "", "", []),
    "bluesky": ("Bluesky", "", "https://bsky.app/search?q={plus}", ["username", "password"]),
    "civitai": ("Civitai", "", "https://civitai.red/tag/{path}", []),
    "e621": ("e621", "", "https://e621.net/posts?tags={plus}", ["username", "password"]),
    "flickr": ("Flickr", "", "https://www.flickr.com/search/?text={plus}", []),
    "imgur": ("Imgur", "", "https://imgur.com/t/{path}", []),
    "instagram": ("Instagram", "", "https://www.instagram.com/explore/tags/{path}/", []),
    "konachan": ("Konachan", "", "https://konachan.com/post?tags={plus}", []),
    "newgrounds": ("Newgrounds", "", "https://www.newgrounds.com/search/conduct/art?terms={plus}", ["username", "password"]),
    "pexels": ("Pexels", "", "https://www.pexels.com/search/{path}/", []),
    "pinterest": ("Pinterest", "", "https://www.pinterest.com/search/pins/?q={plus}", []),
    "reddit": ("Reddit", "", "", []),
    "tumblr": ("Tumblr", "", "https://www.tumblr.com/tagged/{path}", []),
    "unsplash": ("Unsplash", "", "https://unsplash.com/s/photos/{path}", []),
    "wallhaven": ("Wallhaven", "", "https://wallhaven.cc/search?q={plus}", ["api-key"]),
    "wikiart": ("WikiArt", "", "", []),
    "twitter": ("X (Twitter)", "", "https://x.com/search?q={plus}", []),
    "yandere": ("yande.re", "", "https://yande.re/post?tags={plus}", []),
    "zerochan": ("Zerochan", "", "https://www.zerochan.net/{plus}", ["username", "password"]),
}
SITES = {**SOURCES, **MORE}
# Extractors that run other programs or follow any page, and a site devoted to sexualised minors.
REFUSED = {"recursive", "oauth", "ytdl", "noop", "test", "generic", "lolibooru"}


def catalog():
    """What the window draws; no account ever travels back to the page."""
    row = lambda key, site: dict(id=key, name=site[0], note=site[1], search=bool(site[2]), fields=[[f, FIELDS[f]] for f in site[3]])
    return dict(sources=[row(*pair) for pair in SOURCES.items()], more=[row(*pair) for pair in MORE.items()])


def address(site, query):
    """Return (url, category) for a search in a site or for any link that gallery-dl supports."""
    query = " ".join((query or "").split())
    if site not in SITES:
        raise ValueError("Elija una fuente de la lista.")
    if not query:
        raise ValueError("Escriba las etiquetas que busca o pegue un enlace.")
    if len(query) > 2000:
        raise ValueError("El texto de búsqueda es demasiado largo.")
    if {word.lstrip("~") for word in words(re.sub(r"[+/?&=%]", " ", query))} & FORBIDDEN:
        raise ValueError("Esa búsqueda no está permitida.")
    if re.match(r"(https?://|www\.)", query, re.I):
        url = query if "://" in query else "https://" + query
    elif SITES[site][2]:
        url = SITES[site][2].format(plus=quote_plus(query), path=quote(query, safe=""))
    else:
        raise ValueError("En esta fuente hay que pegar un enlace, por ejemplo el de una galería o un perfil.")
    from gallery_dl import extractor
    if not urlparse(url).hostname or not (found := extractor.find(url)):
        raise ValueError("gallery-dl no reconoce ese enlace. Abra en el navegador la galería o la búsqueda y copie su dirección.")
    if found.category in REFUSED:
        raise ValueError("Esa fuente no está disponible.")
    return url, found.category


def explain(text):
    """Turn the last error of gallery-dl into something the person can act on."""
    low = text.casefold()
    if any(sign in low for sign in ("authrequired", "authentication", "authorization", "refresh-token", "api-key", "login", "401", "cookies")):
        return "El sitio pide una cuenta. Vuelva a «Fuente» y complete los datos de acceso."
    if "429" in low or "rate limit" in low:
        return "El sitio recibió demasiadas peticiones. Espere unos minutos."
    if "403" in low or "challenge" in low or "cloudflare" in low:
        return "El sitio rechazó el acceso desde Colab. Pruebe con sus cookies o con otra fuente."
    if "404" in low or "notfound" in low:
        return "El sitio no encontró esa página. Revise el enlace."
    return "gallery-dl no pudo leer el sitio: " + text[:200]


def encode(source, convert, shrink, quality):
    """Return the reduced image as JPEG data, or None when the file should stay as it is."""
    source, size = Path(source), Path(source).stat().st_size
    change = convert and source.suffix.lower() in {".png", ".bmp"}
    if not change and not (shrink and size > HEAVY):
        return None
    with Image.open(source) as image:
        profile = image.info.get("icc_profile") if image.mode in ("RGB", "RGBA") else None
        image = ImageOps.exif_transpose(image)
        if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
            image = image.convert("RGBA")
            flat = Image.new("RGB", image.size, "white")
            flat.paste(image, mask=image.getchannel("A"))
            image = flat
        image = image.convert("RGB")

    def write(picture):
        buffer = io.BytesIO()
        picture.save(buffer, "JPEG", quality=quality, optimize=True, **({"icc_profile": profile} if profile else {}))
        return buffer.getvalue()
    data = write(image) if change else None
    if shrink and (size if data is None else len(data)) > HEAVY:
        scale = min(1, max(.5, SHORTEST / min(image.size)))
        if scale < 1:
            data = write(image.resize([round(side * scale) for side in image.size], Image.Resampling.LANCZOS))
    return data if data and len(data) < size else None


class Maker(Runner):
    """The work behind the window «Crear dataset». Only ``store`` touches the dataset of the project."""

    def __init__(self, runtime):
        super().__init__(runtime)
        self.log = self.runtime / "maker.log"
        self.kind = ""  # "download", "compare" or "store"
        self.accounts, self.cookies = {}, {}  # Only in memory.
        self.vectors, self.shapes = {}, {}
        self.storing = False

    def busy(self):
        return self.storing or self.active()

    def touches_dataset(self):
        return self.storing or self.active() and self.kind == "compare"

    # --- Images being prepared: the downloaded ones or those already in the dataset
    def folder(self, project):
        folder = self.runtime / "maker" / project.name
        if folder.is_symlink() or folder.parent.is_symlink():
            raise ValueError("La carpeta de descargas no puede ser un enlace simbólico.")
        return folder

    def paths(self, project, own):
        """{id: path}. In the dataset the id is "folder/name"."""
        if own:
            return {f"{folder}/{name}": dataset.image_path(project, folder, name)
                    for folder in dataset.folders(project) for name in dataset.images(project, folder)}
        folder = self.folder(project)
        found = [p for p in folder.iterdir() if p.suffix.lower() in dataset.IMAGE_EXTENSIONS
                 and p.is_file() and not p.is_symlink()] if folder.is_dir() else []
        return {p.name: p for p in sorted(found, key=lambda p: (p.stat().st_mtime_ns, p.name))}

    def shape(self, path):
        info = path.stat()
        key = (str(path), info.st_mtime_ns, info.st_size)
        if key not in self.shapes:
            try:
                with Image.open(path) as image:
                    self.shapes[key] = image.size
            except (OSError, ValueError):
                self.shapes[key] = (0, 0)
        return (*self.shapes[key], info.st_size)

    def items(self, project, own):
        rows = []
        for key, path in self.paths(project, own).items():
            try:
                width, height, size = self.shape(path)
            except FileNotFoundError:
                continue
            rows.append(dict(id=key, width=width, height=height, size=size))
        return rows

    def state(self):
        return dict(kind=self.kind, active=self.busy(), stage=self.stage, done=self.done, total=self.total,
                    message=self.message, failed=self.failed)

    # --- Jobs
    def _begin(self, kind, stage, total, work, *args):
        with self.lock:
            if self.busy():
                raise ValueError("Espere a que termine el trabajo en curso.")
            self.kind, self.cancelled, self.failed, self.message = kind, False, False, ""
            self.stage, self.done, self.total = stage, 0, total
            self.runtime.mkdir(parents=True, exist_ok=True)
            self.thread = threading.Thread(target=work, args=args, daemon=True)
            self.thread.start()

    def _end(self, message, failed=False):
        self.failed, self.message, self.stage = failed, message, ""
        with self.log.open("a", encoding="utf-8") as log:
            print("\n" + message, file=log)

    def remember(self, category, account, cookies):
        """Keep what the person wrote for a site; an empty field keeps the previous value."""
        allowed = SITES.get(category, ("", "", "", []))[3]
        clean = {}
        for key, value in (account or {}).items():
            value = str(value).strip()
            if key in allowed and value:
                if len(value) > 500 or not value.isprintable():
                    raise ValueError(f"El campo «{FIELDS[key]}» no es válido.")
                clean[key] = value
        cookies = str(cookies or "")
        if cookies:
            rows = [line for line in cookies.splitlines() if line.strip() and (not line.startswith("#") or line.startswith("#HttpOnly_"))]
            if len(cookies) > 2_000_000 or not rows or any(line.count("\t") != 6 for line in rows):
                raise ValueError("El archivo de cookies debe tener el formato cookies.txt (Netscape).")
            self.cookies[category] = "\n".join(rows) + "\n"
        self.accounts.setdefault(category, {}).update(clean)

    def forget(self):
        self.accounts, self.cookies = {}, {}

    def download(self, project, site, query, limit, smallest, account=None, cookies="", civitai=""):
        url, category = address(site, query)
        limit, smallest = int(limit), int(smallest)
        if not 1 <= limit <= 2000:
            raise ValueError("El máximo de imágenes debe estar entre 1 y 2000.")
        if not 0 <= smallest <= 8192:
            raise ValueError("El lado mínimo debe estar entre 0 y 8192 píxeles.")
        self.remember(category, account, cookies)
        login = dict(self.accounts.get(category, {}))
        if category == "civitai" and civitai:
            login["api-key"] = civitai
        folder = self.folder(project)
        if shutil.disk_usage(self.runtime.parent if self.runtime.parent.is_dir() else Path.home()).free < 3 * 1024 ** 3:
            raise ValueError("Quedan menos de 3 GB libres en el disco.")
        request = dict(url=url, category=category, limit=limit, smallest=smallest, folder=str(folder), account=login,
                       cookies=self.cookies.get(category, ""))
        self._begin("download", "Conectando con el sitio", limit, self._download, folder, request)

    def _download(self, folder, request):
        rejected, errors = {}, []

        def on_event(event):
            if "image" in event:
                self.done += 1
                self.stage = "Descargando"
                print(f"[{self.done}/{self.total}] {event['image']}", file=log, flush=True)
            elif "rejected" in event:
                rejected[event["rejected"]] = rejected.get(event["rejected"], 0) + 1
            elif "warning" in event:
                print(event["warning"], file=log, flush=True)
                if event.get("error"):
                    errors.append(event["warning"])
        try:
            folder.mkdir(parents=True, exist_ok=True)
            with self.log.open("w", encoding="utf-8") as log:
                print(f"Descargando hasta {self.total} imágenes de {request['category']}.", file=log, flush=True)
                self._run([sys.executable, "-u", HOME / "fetcher.py"], log, request=request, on_event=on_event)
        except Exception as exc:
            errors.append(str(exc))
        for part in folder.glob("*.part"):
            part.unlink(missing_ok=True)
        left = sum(rejected.values())
        notes = f" Se descartaron {left}: " + ", ".join(f"{n} {why}" for why, n in rejected.items()) + "." if left else ""
        if self.cancelled:
            self._end(f"Descarga detenida con {self.done} imágenes nuevas." + notes)
        elif self.done:
            some = "1 imagen nueva." if self.done == 1 else f"{self.done} imágenes nuevas."
            self._end(some + notes)
        elif errors:
            self._end(explain(errors[-1]), True)
        else:
            self._end("No hay imágenes nuevas para esa búsqueda." + notes, True)

    def compare(self, project, own):
        paths = self.paths(project, own)
        if len(paths) < 2:
            raise ValueError("Hacen falta al menos dos imágenes para buscar duplicados.")
        missing = {key: path for key, path in paths.items() if self._key(path) not in self.vectors}
        self._begin("compare", "Preparando la comparación", len(paths), self._compare, missing, len(paths))

    def _key(self, path):
        info = path.stat()
        return str(path), info.st_mtime_ns, info.st_size

    def _compare(self, missing, total):
        import numpy
        keys = [self._key(path) for path in missing.values()]
        failed, problem = 0, ""

        def on_event(event):
            nonlocal failed
            if "stage" in event:
                self.stage = event["stage"]
                print(self.stage, file=log, flush=True)
            elif "vector" in event:
                self.vectors[keys[event["index"]]] = numpy.frombuffer(base64.b64decode(event["vector"]), "<f4")
                self.done += 1
            elif "index" in event:
                failed += 1
        self.done = total - len(missing)
        try:
            with self.log.open("w", encoding="utf-8") as log:
                print(f"Comparando {total} imágenes.", file=log, flush=True)
                if missing:
                    python = self._prepare(log)
                    if not self.cancelled:
                        self._run([python, "-u", HOME / "comparer.py"], log,
                                  request={"images": [str(path) for path in missing.values()]}, on_event=on_event)
        except Exception as exc:
            problem = str(exc)
        if self.cancelled:
            self._end("Comparación detenida.")
        elif problem:
            self._end("No se pudieron comparar las imágenes: " + problem, True)
        else:
            self._end("Comparación terminada." + (f" {failed} no se pudieron leer." if failed else ""))

    def groups(self, project, own, threshold):
        """[[kept, repeated, ...], ...]. The kept one is the largest of each group."""
        import numpy
        rows = [(key, self._key(path), self.shape(path)) for key, path in self.paths(project, own).items()]
        rows = [row for row in rows if row[1] in self.vectors]
        if len(rows) < 2:
            return []
        order = sorted(range(len(rows)), key=lambda i: (-rows[i][2][0] * rows[i][2][1], i))
        vectors = numpy.stack([self.vectors[rows[i][1]] for i in order])
        kept, found = [], {}
        for place, index in enumerate(order):
            if kept:
                scores = vectors[kept] @ vectors[place]
                best = int(scores.argmax())
                if scores[best] >= float(threshold):
                    found.setdefault(kept[best], []).append(rows[index][0])
                    continue
            kept.append(place)
        return [[rows[order[place]][0], *others] for place, others in found.items()]

    def estimate(self, project, own, chosen, convert, shrink, quality):
        """Total size now and after reducing. A sample is enough to foresee the second."""
        paths = self.paths(project, own)
        files = [paths[key] for key in chosen if key in paths]
        sizes = {path: path.stat().st_size for path in files}
        affected = [p for p in files if convert and p.suffix.lower() in {".png", ".bmp"} or shrink and sizes[p] > HEAVY]
        step = max(1, len(affected) / 12)
        sample = [affected[int(i * step)] for i in range(min(12, len(affected)))]

        def after(path):
            try:
                data = encode(path, convert, shrink, quality)
            except (OSError, ValueError):
                data = None
            return len(data) if data else sizes[path]
        with ThreadPoolExecutor(4) as pool:
            ratio = sum(pool.map(after, sample)) / max(1, sum(sizes[p] for p in sample))
        now = sum(sizes.values())
        moved = sum(sizes[p] for p in affected)
        return dict(now=now, after=round(now - moved + moved * ratio), affected=len(affected),
                    exact=len(sample) == len(affected), count=len(files))

    def store(self, project, own, chosen, convert, shrink, quality, folder, ext):
        """Put the chosen images in the dataset, or reduce and sort those that are already there. Returns a summary."""
        with self.lock:
            if self.busy():
                raise ValueError("Espere a que termine el trabajo en curso.")
            self.storing = True
        self.kind, self.cancelled, self.failed, self.message = "store", False, False, ""
        self.stage, self.done, self.total = "Guardando en el dataset", 0, len(chosen)
        self.runtime.mkdir(parents=True, exist_ok=True)
        try:
            quality = min(100, max(60, int(quality)))
            paths = self.paths(project, own)
            wanted = [key for key in dict.fromkeys(chosen) if key in paths]
            if not wanted:
                raise ValueError("Marque al menos una imagen.")
            self.total, problems, reduced = len(wanted), [], 0
            if not own:
                dataset.folder_path(project, folder)
            with self.log.open("w", encoding="utf-8") as log, ThreadPoolExecutor(4) as pool:
                print(f"Guardando {len(wanted)} imágenes en el dataset.", file=log, flush=True)

                def shrunk(key):
                    try:
                        return encode(paths[key], convert, shrink, quality)
                    except (OSError, ValueError):
                        return None
                for start in range(0, len(wanted), 8):  # Few at a time: the images stay in memory until written.
                    part = wanted[start:start + 8]
                    for key, data in zip(part, pool.map(shrunk, part)):
                        try:
                            if own:
                                if data:
                                    dataset.replace_image(project, *key.split("/", 1), data)
                            else:
                                dataset.add_image(project, folder, paths[key], data, ext)
                                paths[key].unlink()
                            reduced += bool(data)
                        except (ValueError, OSError) as exc:
                            problems.append(f"{key}: {exc}")
                        self.done += 1
                        print(f"[{self.done}/{self.total}] {key}", file=log, flush=True)
            out = 0
            if own:
                pairs = [tuple(key.split("/", 1)) for key in paths if key not in set(wanted)]
                failed = dataset.set_included(project, pairs, False)
                problems, out = problems + failed, len(pairs) - len(failed)
            elif not problems:
                shutil.rmtree(self.folder(project), ignore_errors=True)
            saved = len(wanted) - sum(1 for text in problems if text.split(":", 1)[0] in wanted)
            many = "imagen" if saved == 1 else "imágenes"
            text = f"{saved} {many} en el dataset" if own else f"{saved} {many} más en el dataset"
            text += f". Con menos peso: {reduced}" if reduced else ""
            text += f". Excluidas: {out}" if out else ""
            text += f". {len(problems)} con problemas. {problems[0]}" if problems else "."
            self._end(text, bool(problems))
            return text
        except (ValueError, OSError) as exc:
            self._end(str(exc), True)
            raise
        finally:
            self.storing, self.stage = False, ""

    def discard(self, project):
        """Delete the downloads that were not stored."""
        if self.busy():
            raise ValueError("Espere a que termine el trabajo en curso.")
        shutil.rmtree(self.folder(project), ignore_errors=True)
