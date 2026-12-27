"""Download one model from Civitai or Hugging Face into a project, using the person's token when there is one.

Tokens stay in the memory of the interface: they are never written to disk, to a log or to a command line.
"""
import hashlib
import json
import re
import shutil
import struct
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

AGENT = "AnimaStudio/1.0"
CIVITAI = {"civitai.com", "www.civitai.com", "civitai.red", "www.civitai.red"}
HUGGING_FACE = {"huggingface.co", "www.huggingface.co"}
SITES = {"civitai": "Civitai", "huggingface": "Hugging Face"}


def official_hugging_face(host):
    return host == "huggingface.co" or host.endswith((".huggingface.co", ".hf.co"))


def clean_token(value):
    token = (value or "").strip()
    if token and not re.fullmatch(r"[A-Za-z0-9_.\-]{8,300}", token):
        raise ValueError("El token tiene espacios o símbolos que no corresponden. Cópielo otra vez.")
    return token


class _Redirects(urllib.request.HTTPRedirectHandler):
    """Follow HTTPS only, and leave the token behind when the file lives on another host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlparse(newurl)
        if target.scheme != "https":
            raise ValueError("La descarga fue redirigida a una dirección sin cifrar.")
        if (target.hostname or "") in CIVITAI and target.path.startswith("/login"):
            raise PermissionError("login")
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and (target.hostname or "").lower() != (urlparse(req.full_url).hostname or "").lower():
            new.headers.pop("Authorization", None)
        return new


def request(url, token=""):
    headers = {"User-Agent": AGENT}
    if token:
        headers["Authorization"] = "Bearer " + token
    return urllib.request.Request(url, headers=headers)


def open_url(url, token="", timeout=60):
    return urllib.request.build_opener(_Redirects).open(request(url, token), timeout=timeout)


def check_safetensors(path):
    """Read only the header: it is enough to reject web pages, truncated files and other formats."""
    size = path.stat().st_size
    with path.open("rb") as source:
        prefix = source.read(8)
        length = struct.unpack("<Q", prefix)[0] if len(prefix) == 8 else 0
        if not 2 <= length <= min(size - 8, 64 * 1024 * 1024):
            raise ValueError("El archivo descargado no es un .safetensors válido.")
        try:
            header = json.loads(source.read(length))
        except ValueError:
            raise ValueError("El archivo descargado no es un .safetensors válido.") from None
    if not isinstance(header, dict) or not header:
        raise ValueError("El archivo descargado no contiene tensores.")


def parse(link):
    """Return ('civitai', host, model, version) or ('huggingface', repo, revision, file)."""
    link = (link or "").strip()
    parts = urlparse(link if "://" in link else "https://" + link)
    host = (parts.hostname or "").lower()
    path = unquote(parts.path)
    if host in CIVITAI:
        version = parse_qs(parts.query).get("modelVersionId", [""])[0]
        direct = re.fullmatch(r"/api/download/models/(\d+)/?", path)
        model = re.match(r"/models/(\d+)(?:/|$)", path)
        if direct:
            return "civitai", host, "", direct[1]
        if model and (not version or version.isdigit()):
            return "civitai", host, model[1], version
        raise ValueError("Pegue el enlace de la página del modelo en Civitai, por ejemplo https://civitai.com/models/12345.")
    if host in HUGGING_FACE:
        found = re.fullmatch(r"/([\w.-]+/[\w.-]+)/(?:blob|resolve)/([\w.-]+)/(.+\.safetensors)", path)
        if found and ".." not in path:
            return "huggingface", found[1], found[2], found[3]
        raise ValueError("Abra el archivo .safetensors en Hugging Face y pegue el enlace de esa página.")
    raise ValueError("Use un enlace de civitai.com, civitai.red o huggingface.co.")


def file_name(value):
    name = re.sub(r"[^\w.() -]+", "_", Path(value.replace("\\", "/")).name).strip(" .")
    if not name.lower().endswith(".safetensors") or len(name) < 13:
        raise ValueError("Solo se admiten archivos .safetensors.")
    return name[:-12][:120].rstrip(" .") + ".safetensors"


def _json(url, token):
    with open_url(url, token) as response:
        return json.loads(response.read(8 * 1024 * 1024))


def resolve(link, tokens):
    """Find the file behind a link: site, address, name, hash if known and base model if known."""
    found = parse(link)
    if found[0] == "huggingface":
        _, repo, revision, path = found
        from urllib.parse import quote
        return dict(site="huggingface", url=f"https://huggingface.co/{repo}/resolve/{revision}/{quote(path)}",
                    name=file_name(path), sha256="", base="")
    _, host, model, version = found
    token = tokens.get("civitai", "")
    if not version:
        versions = _json(f"https://{host}/api/v1/models/{model}", token).get("modelVersions") or []
        if not versions:
            raise ValueError("Ese modelo de Civitai no tiene versiones públicas.")
        version = str(int(versions[0]["id"]))
    data = _json(f"https://{host}/api/v1/model-versions/{version}", token)
    files = [f for f in data.get("files") or [] if str(f.get("name", "")).lower().endswith(".safetensors")]
    if not files:
        raise ValueError("Esa versión de Civitai no ofrece un archivo .safetensors.")
    chosen = next((f for f in files if f.get("primary")), files[0])
    url = str(chosen.get("downloadUrl") or "")
    address = urlparse(url)
    if address.scheme != "https" or (address.hostname or "").lower() not in CIVITAI:
        raise ValueError("Civitai devolvió una dirección de descarga inesperada.")
    return dict(site="civitai", url=url, name=file_name(chosen["name"]),
                sha256=str((chosen.get("hashes") or {}).get("SHA256") or "").lower(), base=str(data.get("baseModel") or ""))


def explain(exc, site, has_token):
    """Turn a network failure into something the person can act on. Addresses are never shown."""
    name = SITES.get(site, "el sitio")
    code = getattr(exc, "code", None)
    if isinstance(exc, PermissionError) or code in (401, 403):
        return (f"{name} rechazó el acceso. " + ("Revise que el token sea válido y que su cuenta pueda descargar este modelo."
                if has_token else f"Este modelo pide una cuenta: guarde su token de {name} en Configuración."))
    if code == 404:
        return f"{name} no encontró ese modelo. Revise el enlace" + ("." if has_token else " o guarde su token si es privado.")
    if code == 429:
        return f"{name} recibió demasiadas peticiones. Espere unos minutos."
    if code:
        return f"{name} respondió con el error {code}. Inténtelo más tarde."
    if isinstance(exc, (urllib.error.URLError, TimeoutError, ConnectionError)):
        return f"No se pudo conectar con {name}. Inténtelo otra vez."
    return str(exc)


class Downloader:
    """One download at a time, in the background, with its progress in the live log."""

    def __init__(self, runtime):
        self.log = Path(runtime) / "download.log"
        self.tokens = dict.fromkeys(SITES, "")
        self.lock = threading.Lock()
        self.thread = None
        self.cancelled = self.failed = False
        self.stage = self.message = self.result = ""

    def active(self):
        return self.thread is not None and self.thread.is_alive()

    def remember(self, site, value):
        if site not in SITES:
            raise ValueError("Sitio desconocido.")
        self.tokens[site] = clean_token(value)

    def start(self, project, link):
        parse(link)
        with self.lock:
            if self.active():
                raise ValueError("Ya hay una descarga en curso.")
            self.cancelled = self.failed = False
            self.stage, self.message, self.result = "Buscando el modelo", "", ""
            self.log.parent.mkdir(parents=True, exist_ok=True)
            self.log.write_text("", encoding="utf-8")
            self.thread = threading.Thread(target=self._work, args=(Path(project) / "models", link), daemon=True)
            self.thread.start()

    def cancel(self):
        self.cancelled = True

    def _say(self, text, end="\n"):
        with self.log.open("a", encoding="utf-8") as log:
            log.write(text + end)

    def _work(self, folder, link):
        site = parse(link)[0]
        token = self.tokens[site]
        try:
            self._say(f"Buscando el modelo en {SITES[site]}…")
            found = resolve(link, self.tokens)
            self._say(f"Archivo: {found['name']}")
            if found["base"]:
                self._say(f"Modelo base según Civitai: {found['base']}")
                if not any(name in found["base"].lower() for name in ("anima", "sdxl", "illustrious", "noobai", "pony")):
                    self._say("Aviso: no parece hecho para Anima ni para SDXL. El entrenador puede rechazarlo.")
            target = folder / found["name"]
            if folder.is_symlink() or target.is_symlink():
                raise ValueError("La carpeta models no puede contener enlaces simbólicos.")
            if target.exists():
                self._say("Ya estaba en el proyecto: no se descarga otra vez.")
            else:
                folder.mkdir(parents=True, exist_ok=True)
                self._fetch(found, target, token)
            self.result = "models/" + target.name
            self.message = f"Modelo listo: {self.result}"
        except Exception as exc:
            self.failed = not self.cancelled
            self.message = "Descarga detenida. No quedó ningún archivo a medias." if self.cancelled \
                else "No se pudo descargar. " + explain(exc, site, bool(token))
        self.stage = ""
        self._say("\n" + self.message)

    def _fetch(self, found, target, token):
        temporary = target.with_name(target.name + "." + uuid.uuid4().hex + ".download")
        digest, done, shown = hashlib.sha256(), 0, 0.0
        try:
            with open_url(found["url"], token) as response:
                host = (urlparse(response.geturl()).hostname or "").lower()
                if found["site"] == "huggingface" and not official_hugging_face(host):
                    raise ValueError("La descarga fue redirigida fuera de Hugging Face.")
                total = int(response.headers.get("Content-Length") or 0)
                if total and shutil.disk_usage(target.parent).free < total + 2 * 1024 ** 3:
                    raise ValueError(f"No hay espacio en el disco para {total / 1024 ** 3:.1f} GB.")
                with temporary.open("wb") as output:
                    while chunk := response.read(1024 * 1024):
                        if self.cancelled:
                            raise InterruptedError
                        output.write(chunk)
                        digest.update(chunk)
                        done += len(chunk)
                        if time.monotonic() - shown > 1:
                            shown = time.monotonic()
                            size = f"{done / 1024 ** 2:,.0f}" + (f" de {total / 1024 ** 2:,.0f} MB ({done * 100 // total} %)" if total else " MB")
                            self.stage = "Descargando " + (f"{done * 100 // total} %" if total else size)
                            self._say("\rDescargando " + size, end="")
            self._say(f"\rDescargado: {done / 1024 ** 2:,.0f} MB")
            if total and done != total:
                raise ValueError("La descarga quedó incompleta. Inténtelo otra vez.")
            if found["sha256"] and digest.hexdigest() != found["sha256"]:
                raise ValueError("El archivo no coincide con la huella publicada en Civitai y se descartó.")
            check_safetensors(temporary)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
