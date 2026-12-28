"""Provision the isolated Colab training runtime without modifying its kernel."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


FORK_URL = "https://github.com/67372a/sd-scripts.git"
# Fixed so that a change upstream cannot break the notebook. docs/desarrollo.md explains how to update them together.
REVISION = "65d5cfeee88eaa89c4ac8d5f4fdc3e294dbdd6c7"
# The fork's requirements.txt takes these packages from the branches of the same author.
FORK_PACKAGES = {
    "adv_optm": ("Advanced_Optimizers", "0b7495eed98e5e4b7dd46919478175458c62ca0e"),
    "RamTorch": ("RamTorch", "feae2437e2f4ecabefdb410e28342433be8c05cd"),
    "customized-optimizers": ("customized-optimizers", "1d0e9426c862fabd14460905ff57e289572b6a34"),
    "lycoris-lora": ("LyCORIS", "c2cfd8ae5c5418ea7c77923eda4afa099bc69ba5"),
}
PINS_FILE = "fork-packages.txt"
REPO_DIR = "sd-scripts"
PYTORCH = ["torch==2.7.1", "torchvision==0.22.1"]
OPTIONS_FILE = "options.txt"
# One process pays the slow first import of torch once: it checks CUDA and then prints the trainer options.
VERIFY = """
import runpy, sys
import torch, torchvision, accelerate, diffusers, transformers, safetensors, bitsandbytes, lycoris
print('torch', torch.__version__)
print('cuda_available', torch.cuda.is_available())
print('device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none', flush=True)
sys.argv = [sys.argv[1], '--help']
runpy.run_path(sys.argv[0], run_name='__main__')
"""


def _run(args: list[str], *, cwd: Path | None = None, capture_output: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(args, cwd=cwd, check=True, shell=False, stdin=subprocess.DEVNULL,
                          capture_output=capture_output, text=capture_output)


def checked_step(label, args, *, cwd=None, capture_output=False):
    print(label, flush=True)
    try:
        return _run(args, cwd=cwd, capture_output=capture_output)
    except subprocess.CalledProcessError as exc:
        details = "\n".join(s.strip() for s in (exc.stdout, exc.stderr) if s and s.strip())
        if details:
            print(details[-3500:], file=sys.stderr, flush=True)
        reason = details.splitlines()[-1] if details else "Consulte la salida del comando anterior."
        raise RuntimeError(f"{label} · código {exc.returncode}: {reason}") from None
    except OSError as exc:
        raise RuntimeError(f"{label}: {exc}") from exc


def _python312() -> str:
    if sys.version_info[:2] == (3, 12):
        return sys.executable
    candidate = shutil.which("python3.12")
    if candidate:
        result = _run([candidate, "--version"], capture_output=True)
        if "3.12" in (result.stdout + result.stderr):
            return candidate
    raise RuntimeError("Se requiere Python 3.12 para el runtime aislado de sd-scripts.")


def fork_pins() -> str:
    """Overrides for uv: they replace the branches that requirements.txt asks for."""
    return "".join(f"{name} @ git+https://github.com/67372a/{repo}@{revision}\n"
                   for name, (repo, revision) in FORK_PACKAGES.items())


def _current_revision(repo: Path) -> str:
    result = subprocess.run(["git", "--git-dir", str(repo / ".git"), "rev-parse", "--verify", "-q", "HEAD"],
                            capture_output=True, text=True, stdin=subprocess.DEVNULL)
    return result.stdout.strip() if result.returncode == 0 else ""


def fetch_fork(repo: Path) -> None:
    """Leave the fork at REVISION. Another revision, or an interrupted download, is replaced."""
    if _current_revision(repo) == REVISION and (repo / "requirements.txt").is_file():
        print("5.1 · Se reutiliza la copia de sd-scripts", flush=True)
        return
    if repo.exists():
        shutil.rmtree(repo)
    for listed in repo.parent.glob("options*.txt"):
        listed.unlink()  # The options that trainer.py saved belong to the revision that was removed.
    checked_step("5.1 · Descargar sd-scripts", ["git", "init", "-q", str(repo)])
    checked_step(f"5.1 · Revisión {REVISION[:8]}",
                 ["git", "fetch", "--progress", "--depth", "1", FORK_URL, REVISION], cwd=repo)
    checked_step("5.1 · Preparar los archivos", ["git", "checkout", "-q", "--detach", "FETCH_HEAD"], cwd=repo)


def installation_commands(python: str, repo: Path, uv: str) -> list[tuple[list[str], Path | None]]:
    """Return ordered commands; editable requirements must run from the repository.

    uv resolves PyTorch and the fork together and downloads every wheel in parallel. ``--torch-backend``
    takes only the PyTorch packages from the CUDA 12.8 index and the rest from PyPI.
    """
    return [
        ([uv, "pip", "install", "--python", python, "--torch-backend", "cu128", *PYTORCH,
          "--overrides", str(repo.parent / PINS_FILE), "-r", str(repo / "requirements.txt")], repo),
        ([python, "-c", VERIFY, str(repo / "anima_train_network.py")], repo),
    ]


def setup_runtime(runtime_path: Path, uv: str) -> Path:
    """Create a Python 3.12 venv and install CUDA torch with the fork's full requirements."""
    if os.name != "posix":
        raise RuntimeError("Este backend requiere Linux de Google Colab y no modifica el Python anfitrión.")
    runtime = Path(runtime_path).expanduser().resolve()
    runtime.mkdir(parents=True, exist_ok=True)
    repo = runtime / REPO_DIR
    fetch_fork(repo)
    if not (repo / "anima_train_network.py").is_file() or not (repo / "requirements.txt").is_file():
        raise RuntimeError("El fork descargado no contiene el script y requirements.txt esperados; no se instalaron dependencias.")
    print("sd-scripts ·", REVISION, flush=True)
    (runtime / "revision.txt").write_text(REVISION, encoding="utf-8")
    (runtime / PINS_FILE).write_text(fork_pins(), encoding="utf-8")
    venv_dir = runtime / "venv"
    python = venv_dir / "bin" / "python"
    if not python.is_file():
        _run([_python312(), "-m", "venv", str(venv_dir)])
    install, verify = installation_commands(str(python), repo, uv)
    checked_step("5.2 · PyTorch 2.7.1 con CUDA 12.8 y dependencias del entrenador", install[0], cwd=install[1])
    result = checked_step("5.3 · Verificar importaciones, CUDA y opciones de entrenamiento", verify[0],
                          cwd=verify[1], capture_output=True)
    output = result.stdout + result.stderr
    print("\n".join(line for line in result.stdout.splitlines()
                    if line.startswith(("torch ", "cuda_available ", "device "))), flush=True)
    if "cuda_available True" not in output:
        raise RuntimeError("5.3 · PyTorch no detectó una GPU CUDA en el runtime aislado; revise el tipo de acelerador de Colab.")
    if "--llm_adapter_path" not in output:
        raise RuntimeError("5.3 · El `--help` instalado no expone las opciones de entrenamiento Anima esperadas.")
    # The trainer reads this list before each run instead of importing torch again just to ask for it.
    options = sorted(set(re.findall(r"--[A-Za-z][A-Za-z0-9_-]*", output)))
    (runtime / OPTIONS_FILE).write_text("\n".join(options), encoding="utf-8")
    print("5.3 · Entrenador verificado", flush=True)
    return repo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Configura el runtime aislado de entrenamiento Anima en Colab.")
    parser.add_argument("runtime_path", type=Path)
    parser.add_argument("--uv", default=shutil.which("uv") or "uv", help="Ruta del ejecutable uv.")
    args = parser.parse_args(argv)
    try:
        setup_runtime(args.runtime_path, args.uv)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"No se pudo preparar el entorno aislado: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
