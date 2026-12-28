"""Automatic captions: prepare the tagger, run it and hand the texts to the dataset in one reversible batch."""
import json
import os
import signal
import subprocess
import threading
from pathlib import Path

import dataset

HOME = Path(__file__).resolve().parent
# Florence-2 needs a newer transformers than the trainer accepts, so the tagger has its own environment.
# uv takes the same PyTorch files from its cache, without downloading or storing them twice.
PACKAGES = ["torch==2.7.1", "torchvision==0.22.1", "transformers==4.57.6", "timm==1.0.32", "pillow>=11,<14"]


def merge(before, text, trigger, append):
    """Combine a generated caption with the current one, keeping the trigger first."""
    if append and before.strip():
        text = dataset.compose_caption(before, text, "final")
    return dataset.compose_caption(text, trigger, "inicio") if trigger else text


class Runner:
    """One background job at a time, made of processes that can be stopped."""

    def __init__(self, runtime):
        self.runtime = Path(runtime)
        self.lock = threading.Lock()
        self.thread = self.process = None
        self.cancelled = False
        self.stage, self.done, self.total, self.message, self.failed = "", 0, 0, "", False

    def active(self):
        return self.thread is not None and self.thread.is_alive()

    def cancel(self):
        self.cancelled = True
        process = self.process
        if process and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM) if os.name == "posix" else process.terminate()
            except ProcessLookupError:
                pass

    def _run(self, command, log, *, request=None, on_event=None):
        """Run a command, sending its plain output to the log and its "@@" lines to ``on_event``."""
        env = {**os.environ, "HF_HOME": str(self.runtime / "models" / "huggingface"), "PYTHONUNBUFFERED": "1",
               "HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONIOENCODING": "utf-8", "TOKENIZERS_PARALLELISM": "false"}
        self.process = subprocess.Popen([str(part) for part in command], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                        env=env, start_new_session=os.name == "posix")
        if self.cancelled:
            self.cancel()
        try:
            if request:
                self.process.stdin.write(json.dumps(request))
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        last = ""
        for line in self.process.stdout:
            if line.startswith("@@") and on_event:
                on_event(json.loads(line[2:]))
            elif line.strip():
                last = line.strip()
                log.write(line)
                log.flush()
        if self.process.wait() and not self.cancelled:
            raise RuntimeError(last[-300:] or "El proceso terminó sin mensajes.")

    def _prepare(self, log):  # Also used to compare images: maker.py
        folder = self.runtime / "tagger"
        python, marker = folder / "bin/python", folder / "ready"
        recipe = "\n".join(PACKAGES)
        if marker.is_file() and marker.read_text() == recipe:
            return python
        uv = self.runtime.parent / "bootstrap/bin/uv"
        if not uv.is_file():
            raise RuntimeError("Esta función usa modelos que solo se instalan en Colab.")
        self.stage = "Instalando lo que necesitan los modelos (solo la primera vez)"
        if not python.exists():
            self._run([uv, "venv", "--python", "3.12", folder], log)
        if not self.cancelled:
            self._run([uv, "pip", "install", "--python", python, "--torch-backend", "cu128", *PACKAGES], log)
        if not self.cancelled:
            marker.write_text(recipe)
        return python


class AutoCaption(Runner):
    def __init__(self, runtime):
        super().__init__(runtime)
        self.log = self.runtime / "captions.log"
        self.finished = set()  # (folder, image) of what this run has described.
        self.runs = 0  # How many have ended, so a page that did not follow the last one knows that it has to read again.
        self.recent = []  # The last images as (name, text, whether it has a caption).

    def start(self, project, ext, changes, options, trigger, append, keep=None):
        """``changes`` lists {folder, image, before}. The caller checks that nothing else is running.

        ``keep`` receives the saved captions and returns (what to say about Drive, whether it went well)."""
        with self.lock:
            if self.active():
                raise ValueError("Ya se están generando captions.")
            if not changes:
                raise ValueError("Ninguna imagen coincide con el grupo elegido.")
            self.cancelled, self.failed, self.message, self.recent, self.finished = False, False, "", [], set()
            self.stage, self.done, self.total = "Preparando el modelo", 0, len(changes)
            self.thread = threading.Thread(target=self._work, args=(project, ext, changes, options, trigger, append, keep),
                                           daemon=True)
            self.thread.start()

    def _work(self, project, ext, changes, options, trigger, append, keep):
        texts, errors = {}, []
        def result(index):
            return merge(changes[index]["before"], texts[index], trigger, append)
        problem = ""
        try:
            with self.log.open("w", encoding="utf-8") as log:
                def on_event(event):
                    if "stage" in event:
                        self.stage = event["stage"]
                        print(self.stage, file=log, flush=True)
                    elif "index" in event:
                        self.done += 1
                        image = changes[event["index"]]["image"]
                        if event.get("text"):
                            texts[event["index"]] = event["text"]
                            self.finished.add((changes[event["index"]]["folder"], image))
                            line = result(event["index"])
                        else:
                            errors.append(image)
                            line = "sin descripción. " + event.get("error", "El modelo no devolvió texto.")
                        self.recent = [*self.recent[-3:], (image, line, event["index"] in texts)]
                        print(f"[{self.done}/{self.total}] {image}: {line}", file=log, flush=True)
                print(f"Captions automáticos para {self.total} imágenes.", file=log, flush=True)
                python = self._prepare(log)
                if not self.cancelled:
                    images = [str(dataset.image_path(project, c["folder"], c["image"])) for c in changes]
                    self._run([python, "-u", HOME / "captioner.py"], log, request={**options, "images": images},
                              on_event=on_event)
        except Exception as exc:
            problem = str(exc)
        try:
            # Whatever finished is worth keeping, also after a stop or an error.
            ready = [{**changes[i], "after": result(i)} for i in sorted(texts)]
            ready = [c for c in ready if c["after"] != c["before"].strip()]
            self.stage = "Guardando los captions"
            # One text edited meanwhile must not discard the work done for the others.
            current = [c for c in ready if self._same(project, ext, c)]
            saved = dataset.apply_bulk(project, ext, current) if current else 0
            parts = [f"Captions generados y guardados: {saved}."]
            if len(current) < len(ready):
                parts.append(f"Sin guardar, porque su caption o su imagen cambió mientras tanto: {len(ready) - len(current)}.")
                problem = problem or ("" if current else parts.pop())
            if saved and keep:
                self.stage = "Guardando los captions en Drive"
                text, well = keep(current)
                parts.append(text)
                problem = problem or ("" if well else text)
            if errors:
                parts.append(f"Imágenes sin descripción: {len(errors)} (por ejemplo, {errors[0]}).")
            if self.cancelled:
                parts.insert(0, "Detenido.")
            if problem and problem not in parts:
                parts.insert(0, "No se pudo terminar: " + problem)
        except Exception as exc:
            problem, parts = str(exc), [str(exc)]
        try:
            with self.log.open("a", encoding="utf-8") as log:
                print("\n" + " ".join(parts), file=log)
        except OSError:
            pass
        self.failed, self.message, self.stage = bool(problem), " ".join(filter(None, parts)), ""
        self.runs += 1

    @staticmethod
    def _same(project, ext, change):
        try:
            return dataset.read_caption(project, change["folder"], change["image"], ext) == change["before"]
        except (OSError, ValueError):
            return False
