"""Session orchestration. No mutable state is shared between Colab runtimes."""
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import dataset
import planning
import recipes
import trainer
from autocaption import AutoCaption
from downloads import Downloader
from keeper import Keeper
from maker import Maker


def style(name, count):
    return {**trainer.defaults(), **planning.preset(name, count),
            "ip_noise_gamma_enabled": False, "weighting_scheme": "none",
            "optimizer_args": "", "recommended_values": False}


def schedule(counts, cfg, overrides):
    try:
        factors = json.loads((overrides or "").strip() or "{}")  # An untouched field arrives as None.
    except (ValueError, AttributeError) as exc:
        raise ValueError('Use un objeto JSON, por ejemplo {"fondos": 2}.') from exc
    if not isinstance(factors, dict) or set(factors) - set(counts):
        raise ValueError("Revise los nombres de las carpetas con repeats propios.")
    if any(type(v) is not int or not 1 <= v <= 1000 for v in factors.values()):
        raise ValueError("Cada repeat por carpeta debe ser un entero entre 1 y 1000.")
    rows = {k: (n, factors.get(k, cfg["num_repeats"])) for k, n in counts.items() if n}
    weighted = sum(n * r for n, r in rows.values()) if factors else None
    by_steps = cfg["preferred_unit"] == "Steps"
    estimate = planning.estimate(sum(counts.values()), cfg["num_repeats"], 1 if by_steps else cfg["how_many"],
                                 cfg["train_batch_size"], cfg["gradient_accumulation_steps"],
                                 max_steps=cfg["how_many"] if by_steps else None, weighted_images=weighted)
    return rows, estimate


def subsets(project, rows):
    return [dict(image_dir=str((project / "dataset" / folder).resolve()), count=n, num_repeats=r)
            for folder, (n, r) in rows.items()]


def today(zone):
    """The date where the person is: Colab machines run in UTC."""
    try:
        now = datetime.now(ZoneInfo(zone))
    except (ValueError, OSError, KeyError, TypeError):  # KeyError includes an unknown zone.
        now = datetime.now(timezone.utc)
    return now.strftime("%d-%m-%Y")


def _blank(folder):
    """Whether a training that stopped before its first LoRA left nothing here but its settings and the initial samples."""
    return all(path.name == recipes.BESIDE or path.name == "sample" and path.is_dir() and all("_e000000_" in item.name for item in path.iterdir())
               for path in folder.iterdir())


def output_folder(name, settings, date, places):
    """<project>_<model>_<DD-MM-YYYY>. Another run of the same day gets a number, so it never mixes its files."""
    base = f"{name}_{trainer.model_acronym(settings)}_{date}"
    folder, number = base, 1
    while any(path.is_symlink() or path.exists() and (not path.is_dir() or not _blank(path))
              for path in (place / folder for place in places)):
        number += 1
        folder = f"{base}_{number}"
    return folder


def worker_command():
    return [sys.executable, "-u", str(Path(__file__).resolve())]


def worker():
    request = json.load(sys.stdin)
    run = Path(request["run"])
    print("Validando el fork, los parámetros y los pesos…", flush=True)
    argv, cwd = trainer.prepare(Path(request["project"]), run, request["settings"],
                                request["subsets"], Path(request["runtime"]), output=request["output"])
    (run / "command.json").write_text(json.dumps(argv, indent=2), encoding="utf-8")
    print("Iniciando el entrenamiento ·", run.name, flush=True)
    os.chdir(cwd)
    os.execv(argv[0], argv)


def tail(path):
    if not path or not path.is_file():
        return ""
    with path.open("rb") as f:
        f.seek(max(0, f.seek(0, 2) - 60000))
        lines = f.read().decode("utf-8", "replace").split("\n")
    # A progress bar rewrites its line with "\r": only its latest state matters.
    lines = [line.rstrip("\r").rsplit("\r", 1)[-1] for line in lines[-200:]]
    return re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", "\n".join(lines)).rstrip()


class Engine:
    def __init__(self, root, runtime, *, drive_root=None):
        self.root, self.runtime = Path(root), Path(runtime)
        self.drive_root = Path(drive_root) if drive_root is not None else None
        self._imported_projects = set()
        self.lock = threading.RLock()
        self.captions = AutoCaption(self.runtime)
        self.downloads = Downloader(self.runtime)
        self.maker = Maker(self.runtime)
        self.keeper = Keeper(self.drive_root)
        self.recipes = (self.drive_root or self.runtime) / recipes.FOLDER
        self.process = self.log = self.run = self.output = None
        self.status = "En espera"
        self.showing = ""  # The live log follows whatever was started last: "", "captions", "download" or "maker".
        self.cancelled = False
        self.started = 0
        self.shutdown = False

    def install_state(self):
        """'installing', 'ready' or 'failed' while the notebook prepares the trainer; '' when unmanaged."""
        try:
            return (self.runtime / "install.state").read_text(encoding="utf-8").strip()
        except OSError:
            return ""

    def active(self):
        return self.process is not None and self.process.poll() is None

    def idle(self):
        self._finish()
        if self.shutdown and (self.runtime / "shutdown.ok").is_file():
            raise ValueError("La sesión está en proceso de desconexión.")
        if self.active():
            raise ValueError("Hay un entrenamiento en curso. No se permite modificar el dataset.")
        if self.captions.active():
            raise ValueError("Se están generando captions. Espere a que terminen o pulse «Detener».")
        if self.maker.touches_dataset():
            raise ValueError("La ventana «Crear dataset» está trabajando con las imágenes. Espere a que termine.")

    def project(self, name):
        name = name.strip()
        if not re.fullmatch(r"[\w][\w .-]{0,79}", name) or name.endswith("."):
            raise ValueError("Use un nombre de hasta 80 caracteres, sin rutas ni símbolos especiales.")
        p = dataset.project_path(self.root, name)
        for folder in ("models", "config", "logs", "output", ".archive", ".caption_backups", "presets", dataset.EXCLUDED):
            if (p / folder).is_symlink():
                raise ValueError("El proyecto contiene una carpeta enlazada no permitida.")
        if self.drive_root is not None and p.name not in self._imported_projects:
            imported = self._import_drive_inputs(p)
            self._imported_projects.add(p.name)
            self.keeper.open(p, imported)
        return p

    def _import_drive_inputs(self, project):
        """Import existing dataset and user presets without replacing local files. Returns the images and captions brought."""
        source_project, pending = self.drive_root / project.name, []
        if self.drive_root.is_symlink() or source_project.is_symlink():
            raise ValueError("La carpeta de Drive no puede contener enlaces simbólicos.")
        for name in ("dataset", "presets", dataset.EXCLUDED):
            source = source_project / name
            if not source.exists():
                continue
            if source.is_symlink() or not source.is_dir():
                raise ValueError("La carpeta de Drive contiene una ruta de importación no válida.")
            destination = project / name
            destination.mkdir(parents=True, exist_ok=True)
            for current, dirs, files in os.walk(source, followlinks=False):
                current_path = Path(current)
                dirs[:] = [folder for folder in dirs if not (current_path / folder).is_symlink()]
                relative = current_path.relative_to(source)
                local_dir = destination / relative
                local_dir.mkdir(parents=True, exist_ok=True)
                if local_dir.is_symlink():
                    raise ValueError("La carpeta local contiene un enlace simbólico no permitido.")
                taken = {path.stem for path in local_dir.iterdir() if path.suffix.lower() in dataset.IMAGE_EXTENSIONS}
                for filename in files:
                    source_file = current_path / filename
                    target = local_dir / filename
                    allowed = (source_file.suffix.lower() in dataset.IMAGE_EXTENSIONS | dataset.CAPTION_EXTENSIONS
                               if name != "presets" else source_file.suffix.lower() == ".json")
                    if not allowed or filename.startswith("."):
                        continue
                    if source_file.is_symlink() or target.is_symlink() or target.exists():
                        continue
                    # A reduced image has another extension, and its original must not come back beside it.
                    picture = source_file.suffix.lower() in dataset.IMAGE_EXTENSIONS
                    if picture and target.stem in taken:
                        continue
                    # The gallery may have moved it here since an earlier import: do not bring it back twice.
                    other = {"dataset": dataset.EXCLUDED, dataset.EXCLUDED: "dataset"}.get(name)
                    if other and (project / other / relative / filename).exists():
                        continue
                    if picture:
                        taken.add(target.stem)
                    pending.append((source_file, target))
        # Drive answers each small read slowly, but attends several at once.
        with ThreadPoolExecutor(8) as pool:
            copied = [target for target, done in zip([row[1] for row in pending], pool.map(self._bring, pending)) if done]
        return [target.relative_to(project).as_posix() for target in copied if target.relative_to(project).parts[0] != "presets"]

    @staticmethod
    def _bring(pair):
        source, target = pair
        part = target.with_name("." + target.name + ".part")  # An interrupted copy never looks like an image.
        try:
            shutil.copyfile(source, part)
            if target.exists():
                return False
            os.replace(part, target)
            return True
        finally:
            part.unlink(missing_ok=True)

    def _import_selected_drive_files(self, project, settings):
        """Copy only explicitly selected model/resume files needed for this run."""
        if self.drive_root is None:
            return
        selections = []
        if settings.get("use_optional_custom_training_model"):
            selections.append((settings.get("optional_custom_training_model", ""), {"models"}))
        selections.append((settings.get("continue_from_lora", ""), {"models", "output"}))
        for value, roots in selections:
            if not value:
                continue
            relative = Path(value)
            if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
                continue
            if not relative.parts or relative.parts[0] not in roots:
                continue
            source = self.drive_root / project.name / relative
            target = project / relative
            if target.exists():
                continue
            if (source.is_symlink() or not source.is_file()
                    or any(part.is_symlink() for part in [source.parent, *source.parents])
                    or any(part.is_symlink() for part in [target.parent, *target.parents])):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            created = False
            try:
                with source.open("rb") as incoming, target.open("xb") as outgoing:
                    created = True
                    shutil.copyfileobj(incoming, outgoing)
            except FileExistsError:
                continue
            except Exception:
                if created:
                    target.unlink(missing_ok=True)
                raise

    def start(self, name, settings, overrides, trigger, dry_run, auto_off, zone=""):
        with self.lock:
            self.idle()
            if self.downloads.active():
                raise ValueError("Se está descargando un modelo. Espere a que termine o detenga la descarga.")
            state = self.install_state()
            if not dry_run and state == "installing":
                raise ValueError("El entrenador todavía se está instalando. Puede seguir con los captions; "
                                 "el botón funcionará en cuanto termine.")
            if not dry_run and state == "failed":
                raise ValueError("La instalación del entrenador falló. Revise la celda de Colab y vuelva a ejecutarla.")
            p = self.project(name)
            self._import_selected_drive_files(p, settings)
            now = recipes.moment(zone)
            recipe = recipes.record(p.name, settings, trigger, overrides, now)
            report = dataset.count_report(p, settings["caption_extension"], trigger.strip())
            for folder in report["counts"]:
                files = dataset.images(p, folder)
                if len({Path(f).stem.casefold() for f in files}) != len(files):
                    raise ValueError(f"Hay nombres base repetidos en {folder}. Corrija los archivos duplicados.")
            if not report["total"]:
                raise ValueError("El proyecto aún no contiene imágenes.")
            if report["missing"] and not dry_run:
                raise ValueError(f'Faltan {report["missing"]} captions. Complete los textos antes de iniciar.')
            if report["without_trigger"] and not dry_run:
                raise ValueError("El trigger indicado falta en algunos captions. Corrija los textos o deje el campo vacío.")
            rows, result = schedule(report["counts"], settings, overrides)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
            run = p / "config" / stamp
            selection = subsets(p, rows)
            places = [p / "output"] + ([self.drive_root / p.name / "output"] if self.drive_root is not None else [])
            output = output_folder(p.name, settings, today(zone), places)
            argv, _ = trainer.prepare(p, run, settings, selection, self.runtime, dry_run=True, output=output)
            record = {"project":p.name, "run":str(run), "output":output, "settings":settings, "subsets":selection,
                      "trigger":trigger, "estimate":result, "dry_run":dry_run}
            rev = self.runtime / "revision.txt"
            if rev.is_file():
                record["fork_revision"] = rev.read_text().strip()
            (run / "plan.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            (run / "command.json").write_text(json.dumps(argv, indent=2), encoding="utf-8")
            self.run, self.process, self.cancelled, self.shutdown = run, None, False, False
            self.output, self.showing = p / "output" / output, ""
            self.started = time.monotonic()
            (p / "logs").mkdir(exist_ok=True)
            self.log = p / "logs" / f"{stamp}.log"
            with self.log.open("x", encoding="utf-8") as handle:
                print(p.name, "·", stamp, "·", result["total"], "steps previstos", file=handle)
                print("Plan:", run / "plan.json", file=handle)
                print("Carpeta de las epochs:", places[-1] / output, file=handle)
                unit = "epoch" if settings["preferred_unit"] == "Epochs" else "step"
                print(f"Archivos: {argv[argv.index('--output_name') + 1]}-{unit}-{settings['how_many']}.safetensors",
                      file=handle, flush=True)
                if dry_run:
                    self.status = "Validación local correcta · sin GPU ni descargas"
                    return run
                self.status = "Preparando"
                # Beside the LoRA files, here and in Drive, and in the folder that the window of settings lists.
                for folder, title in [(self.recipes, output + ".json"), *((place / output, recipes.BESIDE) for place in reversed(places))]:
                    try:
                        print("Configuración guardada:", recipes.store(folder, title, recipe), file=handle, flush=True)
                    except (OSError, ValueError) as exc:  # Without the copy, the training is still worth starting.
                        print("No se pudo guardar la configuración:", exc, file=handle, flush=True)
                proc = subprocess.Popen(worker_command(), stdin=subprocess.PIPE, stdout=handle,
                                        stderr=subprocess.STDOUT, start_new_session=os.name == "posix",
                                        env={**os.environ, "PYTHONUNBUFFERED":"1", "PYTHONIOENCODING":"utf-8",
                                             **({"ANIMA_EPOCH_EXPORT_DIR": str(places[-1] / output)}
                                                if self.drive_root is not None else {})})
                self.process, self.shutdown = proc, bool(auto_off)
                try:
                    proc.stdin.write(json.dumps(dict(project=str(p), run=str(run), runtime=str(self.runtime),
                                                     settings=settings, subsets=selection, output=output)).encode())
                    proc.stdin.close()
                except BrokenPipeError:
                    pass
                threading.Thread(target=self._watch, args=(proc,), daemon=True).start()
            return run

    def describe(self, name, ext, changes, options, trigger, append):
        """Generate captions; it shares the GPU, so it never overlaps with a training run."""
        with self.lock:
            self.idle()
            project = self.project(name)
            self.captions.start(project, ext, changes, options, trigger, append,
                                keep=lambda saved: self._keep_captions(project, ext, saved) if self.drive_root is not None else ("", True))
            self.showing = "captions"

    def _keep_captions(self, project, ext, saved):
        """Take the new captions to Drive and say where they are."""
        if self.keeper.state(project)["on"]:
            return "Se copian a Drive en unos segundos.", True
        lonely = "Para conservarlos, active «Guardar el dataset en Drive» en «Crear dataset», paso 4."
        if not self.keeper.follows(project):
            return "Solo están en el disco de Colab. " + lonely, True
        missing = self.keeper.captions(project)
        error = self.keeper.state(project)["error"]
        if error:
            return f"No se pudieron copiar a Drive: {error}. Se volverá a intentar mientras el cuaderno siga abierto.", False
        apart = sum((Path("dataset") / c["folder"] / Path(c["image"]).with_suffix(ext)).as_posix() in missing for c in saved)
        if not apart:
            return "También están en Drive, junto a sus imágenes.", True
        return f"Solo en el disco de Colab, porque su imagen no está en Drive: {apart}. " + lonely, True

    def download(self, name, link):
        """Bring a model into the project. The dataset can still be edited meanwhile."""
        with self.lock:
            if self.active() or self.captions.active():
                raise ValueError("Espere a que termine el trabajo en curso antes de descargar un modelo.")
            self.downloads.start(self.project(name), link)
            self.showing = "download"

    def gather(self, name, **request):
        """Download images for the window «Crear dataset». They wait outside the dataset until they are stored."""
        with self.lock:
            if self.active():
                raise ValueError("Hay un entrenamiento en curso. Espere a que termine para descargar imágenes.")
            self.maker.download(self.project(name), civitai=self.downloads.tokens["civitai"], **request)
            self.showing = "maker"

    def compare(self, name, own):
        """Look for repeated images; it shares the GPU, so it never overlaps with a training run."""
        with self.lock:
            self.idle()
            self.maker.compare(self.project(name), own)
            self.showing = "maker"

    def store(self, name, **request):
        with self.lock:
            self.idle()
            project, self.showing = self.project(name), "maker"
        return self.maker.store(project, **request)

    def last_file_name(self, name):
        """The file name used in the latest run of a project, to offer it again."""
        plans = sorted((self.project(name) / "config").glob("*/plan.json"))
        try:
            return trainer.file_name(json.loads(plans[-1].read_text(encoding="utf-8"))["settings"].get("output_name", ""))
        except (IndexError, OSError, ValueError, KeyError):
            return ""

    def _watch(self, proc):
        proc.wait()
        with self.lock:
            if proc is self.process:
                self._finish()

    def _finish(self):
        proc = self.process
        if not proc or proc.poll() is None or self.status != "Preparando":
            return
        out = self.output
        if self.cancelled:
            state = "Detenido por el usuario"
        elif proc.returncode:
            state = f"Error · código {proc.returncode}"
        elif not any(x.stat().st_size > 0 for x in out.glob("*.safetensors")):
            state = "Sin archivo LoRA · revise el registro"
        else:
            state = "Finalizado · " + str(out)
            if self.shutdown:
                (self.runtime / "shutdown.ok").touch()
        self.status = state
        with self.log.open("a", encoding="utf-8") as f:
            print("\n", state, "·", int(time.monotonic() - self.started), "s", file=f)

    def monitor(self):
        with self.lock:
            self._finish()
            status = self.status
            if self.active():
                elapsed = int(time.monotonic() - self.started)
                status = ("Deteniendo" if self.cancelled else "En ejecución") + f" · {elapsed//60:02}:{elapsed%60:02}"
            if self.showing == "download":
                job = self.downloads
                return job.stage or ("Error al descargar" if job.failed else "Descarga detenida" if job.cancelled
                                     else "Modelo descargado"), tail(job.log)
            if self.showing == "maker":
                job = self.maker
                count = f" · {job.done} de {job.total}" if job.done else ""
                return job.stage + count if job.busy() else "Error al crear el dataset" if job.failed else "Dataset listo para revisar", tail(job.log)
            if self.showing == "captions":
                job = self.captions
                if job.active():
                    status = f"Generando captions · {job.done} de {job.total}" if job.done else job.stage
                else:
                    status = "Error al generar captions" if job.failed else \
                        "Captions detenidos" if job.cancelled else "Captions terminados"
                return status, tail(job.log)
            if not self.log:
                state = self.install_state()
                if state in ("installing", "failed"):
                    label = "Instalando el entrenador" if state == "installing" else "La instalación del entrenador falló"
                    return label, tail(self.runtime / "install.log")
            return status, tail(self.log)

    def stop(self):
        with self.lock:
            if self.active() and not self.cancelled:
                self.cancelled = True
                proc = self.process
                def cancel():
                    try:
                        if os.name == "posix":
                            os.killpg(proc.pid, signal.SIGINT)
                        else:
                            proc.terminate()
                        proc.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        if proc.poll() is None:
                            if os.name == "posix":
                                os.killpg(proc.pid, signal.SIGTERM)
                            else:
                                proc.terminate()
                    except ProcessLookupError:
                        pass
                threading.Thread(target=cancel, daemon=True).start()
            return self.monitor()


if __name__ == "__main__":
    worker()

