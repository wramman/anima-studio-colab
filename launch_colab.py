# @title Anima Studio · Inicio automático y registro de instalación
import base64
from collections import deque
from contextlib import contextmanager
import hashlib
import io
import os
import queue
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

from google.colab import drive, runtime


_STARTED = time.monotonic()


def log(message):
    elapsed = int(time.monotonic() - _STARTED)
    print(f"[{elapsed // 60:02d}:{elapsed % 60:02d}] {message}", flush=True)


def installer_env(base):
    env = {**os.environ, "UV_PYTHON_INSTALL_DIR": str(base / "python"),
           "UV_CACHE_DIR": str(base / "cache"), "UV_HTTP_TIMEOUT": "120", "PYTHONNOUSERSITE": "1",
           "GRADIO_ANALYTICS_ENABLED": "False", "PYTHONUNBUFFERED": "1",
           "GRADIO_TEMP_DIR": str(base / "uploads"), "PIP_DISABLE_PIP_VERSION_CHECK": "1",
           "PIP_NO_INPUT": "1", "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never",
           "DEBIAN_FRONTEND": "noninteractive", "NO_COLOR": "1"}
    # Colab's inline renderer belongs to the notebook kernel, not the isolated processes.
    env["MPLBACKEND"] = "Agg"
    # Ignore cache overrides inherited from older notebooks (e.g. mounted Drive).
    for key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_ASSETS_CACHE", "HUGGINGFACE_ASSETS_CACHE",
                "HF_MODULES_CACHE", "HF_XET_CACHE", "HF_DATASETS_CACHE", "TRANSFORMERS_CACHE",
                "PYTORCH_TRANSFORMERS_CACHE", "PYTORCH_PRETRAINED_BERT_CACHE", "MPLCONFIGDIR"):
        env.pop(key, None)
    env.update(HF_HOME=str(base / "runtime/models/huggingface"), TORCH_HOME=str(base / "cache/torch"),
               XDG_CACHE_HOME=str(base / "cache"), PIP_CACHE_DIR=str(base / "cache/pip"))
    env.pop("PYTHONPATH", None)
    env.pop("VIRTUAL_ENV", None)
    return env


def relay(pipe, messages):
    try:
        for line in pipe:
            text = line.strip()
            if text:
                # Keep credentials embedded in index URLs and signed query strings out of output.
                text = re.sub(r"(https?://)[^/\s]+@", r"\1***@", text)
                text = re.sub(r"(https?://[^\s?]+)\?\S+", r"\1?…", text)
                messages.put(text)
    finally:
        messages.put(None)


def stop_process(process):
    """End a process and its children (backend.py runs git and uv). Training has its own session."""
    if process.poll() is not None:
        return
    posix = os.name == "posix"
    try:
        os.killpg(process.pid, signal.SIGTERM) if posix else process.terminate()
        process.wait(timeout=12)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL) if posix else process.kill()
        process.wait()
    except ProcessLookupError:
        pass


@contextmanager
def monitored_process(command, cwd, env, *, send_login=False):
    with subprocess.Popen([str(x) for x in command], cwd=cwd, env=env,
                          stdin=subprocess.PIPE if send_login else subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          encoding="utf-8", errors="replace", bufsize=1,
                          start_new_session=os.name == "posix") as process:
        messages = queue.Queue()
        reader = threading.Thread(target=relay, args=(process.stdout, messages), daemon=True)
        reader.start()
        try:
            yield process, messages
        finally:
            stop_process(process)
            reader.join(timeout=2)


def stream_install(stage, command, base, env, interval=15, watch=None):
    log(stage)
    started = time.monotonic()
    tail = deque(maxlen=14)
    with monitored_process(command, base, env) as (process, messages):
        if watch:
            watch(process)
        while True:
            try:
                text = messages.get(timeout=interval)
            except queue.Empty:
                log(f"{stage} · sigue en curso ({int(time.monotonic()-started)} s)")
                continue
            if text is None:
                break
            tail.append(text[-650:])
            log(text)
        code = process.wait()
    if code:
        details = "\n".join(tail) or "El proceso terminó sin mensajes."
        raise RuntimeError(f"{stage} · error de instalación (código {code}). Última salida:\n{details}")
    log(f"{stage} · listo en {int(time.monotonic()-started)} s")


class Background(threading.Thread):
    """Run one installation task while the cell continues with the next step."""

    def __init__(self, task):
        super().__init__(daemon=True)
        self.task, self.error, self.process, self.cancelled = task, None, None, False
        self.start()

    def watch(self, process):
        self.process = process
        if self.cancelled:
            stop_process(process)

    def run(self):
        try:
            self.task(self.watch)
        except Exception as exc:
            self.error = exc

    def result(self):
        self.join()
        if self.error:
            raise self.error

    def cancel(self):
        self.cancelled = True
        if self.is_alive() and self.process:
            stop_process(self.process)
        self.join(timeout=20)


def install_trainer(base, app, envdir, uv, env, watch):
    """Prepare sd-scripts and publish the state that the interface shows."""
    state, record = envdir / "install.state", envdir / "install.log"
    python = envdir / "venv/bin/python"
    marker = envdir / "ready"
    recipe = hashlib.sha256((app / "backend.py").read_bytes()).hexdigest()
    def signature():
        return f"{recipe} {python.stat().st_mtime_ns}"
    if (marker.is_file() and python.is_file() and (envdir / "sd-scripts/anima_train_network.py").is_file()
            and marker.read_text() == signature()):
        log("5/6 · Se reutiliza la instalación verificada de sd-scripts")
        state.write_text("ready")
        return
    state.write_text("installing")
    record.write_text("La primera instalación tarda unos minutos. Mientras tanto puede preparar el dataset.\n",
                      encoding="utf-8")
    try:
        if not python.exists():
            stream_install("5/6 · Preparar Python 3.12 para el entrenador",
                           [uv, "venv", "--seed", "--python", "3.12", python.parents[1]], base, env, watch=watch)
        stream_install("5/6 · Instalar y verificar sd-scripts",
                       [sys.executable, "-u", app / "backend.py", envdir, "--uv", uv], base, env, watch=watch)
        marker.write_text(signature())
        state.write_text("ready")
        log("El entrenador está listo: ya puede pulsar «Iniciar entrenamiento».")
    except Exception as exc:
        with record.open("a", encoding="utf-8") as handle:
            handle.write(str(exc))
        state.write_text("failed")
        log(f"El entrenador no se pudo instalar. La interfaz sigue disponible para los captions. {exc}")
        raise


def show_access(link, password):
    """Set the link and its login apart from the rest of the output."""
    line = "═" * 64
    print(f"\n{line}\n\n   ANIMA STUDIO · ABRA ESTE ENLACE\n\n   {link}\n\n   Usuario:  anima\n   Clave:    {password}\n\n"
          f"   La clave solo sirve en esta ejecución. No comparta esta salida.\n\n{line}\n", flush=True)


def start_studio(payload, digest):
    content = Path("/content")
    if not content.is_dir() or not shutil.which("nvidia-smi"):
        raise RuntimeError("Seleccione una GPU en Entorno de ejecución → Cambiar tipo de entorno y repita la celda.")
    # A fixed folder lets an updated notebook reuse the installed environments of the same machine.
    base = content / "anima-studio"
    base.mkdir(exist_ok=True)
    env = installer_env(base)
    def run(stage, *args, watch=None):
        stream_install(stage, args, base, env, watch=watch)

    run("1/6 · Comprobar GPU", "nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader")
    raw = base64.b64decode(payload)
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Paquete incompleto. Vuelva a cargar el notebook original.")
    app, envdir = base / "app", base / "runtime"
    app.mkdir(exist_ok=True)
    envdir.mkdir(exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(raw)) as files:
        for item in files.namelist():
            dest = (app / item).resolve()
            if not dest.is_relative_to(app.resolve()):
                raise ValueError("Nombre de archivo no permitido.")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(files.read(item))
    uv = base / "bootstrap/bin/uv"
    if not uv.exists():
        run("2/6 · Instalar uv", sys.executable, "-m", "pip", "install", "--no-input", "--no-deps",
            "--target", base / "bootstrap", "uv==0.11.8")
    else:
        log("2/6 · uv ya está disponible")
    ui_python = base / "ui/bin/python"

    def install_ui(watch):
        if not ui_python.exists():
            run("4/6 · Preparar Python 3.12 para la interfaz", uv, "venv", "--python", "3.12",
                ui_python.parents[1], watch=watch)
        run("4/6 · Instalar Gradio y gallery-dl", uv, "pip", "install", "--python", ui_python,
            "gradio==6.34.0", "pillow>=11,<14", "gallery-dl==1.32.23", watch=watch)

    release = False
    tasks = []
    try:
        # Both environments install while Drive waits for its authorization.
        interface = Background(install_ui)
        tasks.append(interface)
        tasks.append(Background(lambda watch: install_trainer(base, app, envdir, uv, env, watch)))
        log("3/6 · Conectar Google Drive (autorícelo ahora; la instalación continúa mientras tanto)")
        if not (content / "drive/MyDrive").is_dir():
            drive.mount("/content/drive")
        if not (content / "drive/MyDrive").is_dir():
            raise RuntimeError("Drive no está montado. Autorice el montaje y vuelva a ejecutar la celda.")
        interface.result()
        flag = envdir / "shutdown.ok"
        flag.unlink(missing_ok=True)
        log("6/6 · Iniciando Gradio con autenticación…")
        log("El enlace público y la clave aparecerán aquí, destacados, en unos segundos.")
        log("Puede crear el proyecto y escribir captions mientras termina de instalarse el entrenador.")
        log("Mantenga la celda activa. Para detener el entrenamiento use Detener en la interfaz.")
        password, link = secrets.token_urlsafe(12), ""  # A new one each time: the output is saved with the notebook.
        state = envdir / "install.state"
        def installing():
            return state.is_file() and state.read_text() == "installing"
        pending = False
        with monitored_process(
                [ui_python, "-u", app / "ui.py", "--colab"], app, env, send_login=True) as (server, messages):
            server.stdin.write(password + "\n")
            server.stdin.close()
            while True:
                if flag.is_file():
                    log("Entrenamiento finalizado. Desconexión solicitada en 30 segundos.")
                    time.sleep(30)
                    release = True
                    break
                if pending and not installing():
                    pending = False  # The messages of the installation have pushed the link up.
                    show_access(link, password)
                try:
                    text = messages.get(timeout=2)
                except queue.Empty:
                    continue
                if text is None:
                    code = server.wait()
                    if code:
                        raise RuntimeError(f"Gradio terminó con código {code}. Revise las últimas líneas.")
                    break
                found = re.search(r"https://[\w.-]+\.gradio\.live\S*", text)
                if found:
                    link, pending = found[0], installing()
                    show_access(link, password)
                else:
                    log(text)
    finally:
        for task in tasks:
            task.cancel()
    if release:
        runtime.unassign()


# La herramienta de empaquetado sustituye estos dos valores por archivos locales verificados.
start_studio("__ARCHIVE__", "__DIGEST__")

