"""Run the fork's trainer, naming each LoRA <name>-epoch-<number>.safetensors.

The fork fixes its own names (project-000001, and no number for the last one). Changing them before the
trainer starts, instead of renaming files later, keeps "Conservar últimas N epochs" working.
"""
import importlib
import os
import re
import runpy
import shutil
import sys
from pathlib import Path


def rename_checkpoints(train_util):
    # Also used by the fork to find the older epochs that it deletes.
    train_util.EPOCH_FILE_NAME = "{}-epoch-{}"

    def last_name(args, ext, output_name_append=""):
        name = (args.output_name or "lora") + output_name_append
        if args.max_train_epochs is not None:
            return f"{name}-epoch-{args.max_train_epochs}{ext}"
        return f"{name}-step-{args.max_train_steps}{ext}"  # A step limit can end in the middle of an epoch.

    train_util.get_last_ckpt_name = last_name


def drop_repeated_masks(trainer_class):
    """The fork leaves the attention masks of cached SDXL captions among the text conditions, and then stops with
    «too many values to unpack». It already passes those masks apart, so only the three conditions stay."""
    original = trainer_class.get_noise_pred_and_target

    def get_noise_pred_and_target(self, args, accelerator, noise_scheduler, latents, batch, text_encoder_conds, *rest, **kwargs):
        return original(self, args, accelerator, noise_scheduler, latents, batch, text_encoder_conds[:3], *rest, **kwargs)

    trainer_class.get_noise_pred_and_target = get_noise_pred_and_target


def _copy_completed(source, destination):
    if destination.is_symlink() or any(parent.is_symlink() for parent in destination.parents):
        raise ValueError("Destino de Drive no válido: contiene enlaces simbólicos.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if not destination.is_file() or destination.stat().st_size != source.stat().st_size:
            raise FileExistsError(f"El archivo de Drive ya existe y es diferente: {destination}")
        return
    with source.open("rb") as incoming:
        outgoing = destination.open("xb")
        try:
            with outgoing:
                shutil.copyfileobj(incoming, outgoing, 1024 * 1024)
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
    print(f"Guardado en Drive: {destination}", flush=True)


def export_completed_epoch(output, destination, project_name, epoch):
    """Copy only fully written checkpoint/sample files for one positive epoch. Returns whether it has a LoRA."""
    if type(epoch) is not int or epoch <= 0:
        return False
    output, destination = Path(output), Path(destination)
    checkpoint = output / f"{project_name}-epoch-{epoch}.safetensors"
    ready = checkpoint.is_file() and not checkpoint.is_symlink() and checkpoint.stat().st_size > 0
    if ready:
        _copy_completed(checkpoint, destination / checkpoint.name)
    sample_dir = output / "sample"
    if sample_dir.is_dir() and not sample_dir.is_symlink():
        sample_name = re.compile(rf"^{re.escape(project_name)}_e{epoch:06d}_.+\.png$", re.IGNORECASE)
        for sample in sorted(sample_dir.iterdir()):
            if sample_name.fullmatch(sample.name) and sample.is_file() and not sample.is_symlink() and sample.stat().st_size:
                _copy_completed(sample, destination / "sample" / sample.name)
    return ready


def keep_last(output, destination, project_name, saved, limit):
    """«Conservar últimas N epochs», in Drive and in Colab. ``saved`` lists the epochs that this training has exported,
    so no other file is ever deleted. Their samples stay. The fork only cleans Colab, and not after its last LoRA."""
    while limit and len(saved) > limit:
        name = f"{project_name}-epoch-{saved[0]}.safetensors"
        try:
            for folder in (Path(destination), Path(output)):
                (folder / name).unlink(missing_ok=True)
        except OSError as exc:  # Tried again after the next epoch. It is no reason to stop the training.
            print(f"No se pudo eliminar {name} de Drive: {exc}", flush=True)
            return
        print(f"Eliminado de Drive, por «Conservar últimas {limit} epochs»: {name}", flush=True)
        saved.pop(0)


def install_epoch_exports(utils, destination, saved):
    # The LoRA loop invokes this after each intermediate save, even with previews off.
    original = utils.sample_images

    def sample_epoch(accelerator, args, epoch, *rest, **kwargs):
        if not epoch or not accelerator.is_main_process:
            return original(accelerator, args, epoch, *rest, **kwargs)
        output = Path(args.output_dir)
        project = args.output_name or "lora"
        # Keep the completed LoRA even if sample generation runs out of memory.
        if export_completed_epoch(output, destination, project, epoch) and epoch not in saved:
            saved.append(epoch)
            keep_last(output, destination, project, saved, args.save_last_n_epochs)
        result = original(accelerator, args, epoch, *rest, **kwargs)
        export_completed_epoch(output, destination, project, epoch)
        return result

    utils.sample_images = sample_epoch


def main():
    script = Path(sys.argv[1]).resolve()
    import lr_curves  # Before the path changes: the fork then finds it by name.
    import speedup
    # The fork's modules must win over this application's (dataset.py, trainer.py…).
    sys.path[0] = str(script.parent)
    fast = speedup.FLAG in sys.argv
    sys.argv = [str(script), *(part for part in sys.argv[2:] if part != speedup.FLAG)]
    import library.train_util
    rename_checkpoints(library.train_util)
    if hasattr(library.train_util, "get_scheduler_fix"):
        lr_curves.give_total(library.train_util)
    if script.name.startswith("sdxl"):
        import train_network
        drop_repeated_masks(train_network.NetworkTrainer)
    export_dir, saved = os.environ.get("ANIMA_EPOCH_EXPORT_DIR"), []
    if export_dir:
        name = "library.sdxl_train_util" if script.name.startswith("sdxl") else "library.anima_train_utils"
        install_epoch_exports(importlib.import_module(name), Path(export_dir), saved)
    options = sys.argv[1:]
    pace = None
    if fast:
        import torch
        if torch.cuda.is_available():
            accumulation = int(options[options.index("--gradient_accumulation_steps") + 1]) if "--gradient_accumulation_steps" in options else 1
            pace = speedup.install(importlib.import_module("library.anima_models"), torch, accumulation)
    try:
        runpy.run_path(str(script), run_name="__main__")
    except Exception as exc:
        if pace and type(exc).__name__ == "OutOfMemoryError":
            print("Faltó VRAM. En «Red y precisión», elija Velocidad: Ahorrar VRAM; si vuelve a pasar, baje la resolución.", flush=True)
        raise
    if pace and pace.summary:
        print(pace.summary, flush=True)
    # The fork writes its last LoRA after sampling. Never sweep a failed run.
    if export_dir and "--max_train_epochs" in options:
        output = Path(options[options.index("--output_dir") + 1])
        project = options[options.index("--output_name") + 1]
        epoch = int(options[options.index("--max_train_epochs") + 1])
        if not (output / f"{project}-epoch-{epoch}.safetensors").is_file():
            raise RuntimeError("No se encontró el LoRA de la última época para exportar a Drive.")
        export_completed_epoch(output, export_dir, project, epoch)
        saved.append(epoch)
        limit = int(options[options.index("--save_last_n_epochs") + 1]) if "--save_last_n_epochs" in options else 0
        keep_last(output, export_dir, project, saved, limit)


if __name__ == "__main__":
    main()
