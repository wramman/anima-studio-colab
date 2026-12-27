"""Generate the sd-scripts configuration for Anima and SDXL and a shell-free child invocation."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import struct
import subprocess
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import speedup


_VPRED = "NoobAI-XL-Vpred-1.0"
# Name: family, file in runtime/models.
MODELS = {
    "Anima-Preview-2": ("anima", "anima-preview2.safetensors"),
    "Anima-Preview-3": ("anima", "anima-preview3-base.safetensors"),
    "Anima-1.0-Base": ("anima", "anima-base-v1.0.safetensors"),
    "SDXL-1.0-Base": ("sdxl", "sd_xl_base_1.0.safetensors"),
    "Illustrious-XL-1.0": ("sdxl", "Illustrious-XL-v1.0.safetensors"),
    "NoobAI-XL-1.1": ("sdxl", "NoobAI-XL-v1.1.safetensors"),
    _VPRED: ("sdxl", "NoobAI-XL-Vpred-v1.0.safetensors"),
}
# Fields that only one family uses.
ONLY = {
    "anima": """llm_adapter_path llm_adapter_lr t5_tokenizer_path timestep_sampling discrete_flow_shift sigmoid_scale
             weighting_scheme vae_disable_cache exclude_patterns include_patterns network_reg_dims network_reg_lrs
             blocks_to_swap speed""".split(),
    "sdxl": "min_snr_gamma noise_offset".split(),
}
# Where to start with each family. The presets are written for Anima.
STARTS = {
    "anima": dict(unet_lr=2e-5, resolution=768, network_alpha=32, sample_resolution="768x1344", sample_cfg_scale=4.0),
    "sdxl": dict(unet_lr=1e-4, resolution=1024, network_alpha=16, sample_resolution="832x1216", sample_cfg_scale=6.0),
}


def family(settings: dict[str, Any]) -> str:
    return MODELS[settings["training_model"]][0]


CHOICES: dict[str, list] = {
    "resolution": [512, 640, 768, 1024],
    "training_model": list(MODELS),
    "lora_type": ["LoRA", "LoCon"],
    "precision": ["auto", "full fp16", "full bf16", "mixed fp16", "mixed bf16"],
    "optimizer": ["AdamW8bit", "AdamW8bitKahan", "Prodigy", "DAdaptation", "Emosens", "DadaptAdam", "DadaptLion", "AdamW", "Lion", "SGDNesterov", "SGDNesterov8bit", "AdaFactor", "CAME",
                  "RMSProp", "Compass", "LPFAdamW", "DAdaptAdaGrad", "DAdaptAdan", "RAdamScheduleFree", "AdamWScheduleFree"],
    "lr_scheduler": ["constant", "cosine", "cosine_with_restarts", "constant_with_warmup", "linear", "polynomial", "rex", "cosine_warm_restarts", "adafactor"],
    "caption_extension": [".txt", ".caption"],
    "sample_resolution": ["832x1216", "1216x832", "768x1344", "1344x768", "768x1024", "1024x768", "1024x1024", "896x1152", "1152x896"],
    "loss_type": ["l1", "l2", "huber", "smooth_l1"],
    "timestep_sampling": ["sigma", "uniform", "sigmoid", "shift", "flux_shift"],
    "weighting_scheme": ["uniform", "sigma_sqrt", "cosmap", "none"],
    "sample_sampler": ["euler", "euler_a", "ddim", "dpmsolver++"],
    "preferred_unit": ["Epochs", "Steps"],
    "speed": ["Automática", "Ahorrar VRAM"],
}


def defaults() -> dict[str, Any]:
    """Return flat UI defaults, deliberately excluding UI-owned and secret fields."""
    return {
        "training_model": "Anima-1.0-Base",
        "optional_custom_training_model": "",
        "use_optional_custom_training_model": False,
        "llm_adapter_path": "",
        "llm_adapter_lr": 0.0,
        "t5_tokenizer_path": "",
        "lora_type": "LoRA",
        "output_name": "",
        "resolution": 768,
        "caption_extension": ".txt",
        "flip_aug": False,
        "shuffle_tags": False,
        "caption_tag_dropout_rate": 0.0,
        "activation_tags": 1,
        "num_repeats": 2,
        "preferred_unit": "Epochs",
        "how_many": 15,
        "save_every_n_epochs": 1,
        "keep_only_last_n_epochs": 5,
        "unet_lr": 2e-5,
        "text_encoder_lr": 0.0,
        "lr_scheduler": "rex",
        "lr_scheduler_number": 1,
        "lr_scheduler_power": 1.0,
        "lr_warmup_ratio": 0.05,
        "ip_noise_gamma_enabled": True,
        "ip_noise_gamma": 0.05,
        "min_snr_gamma": 5.0,
        "noise_offset": 0.0,
        "network_dim": 32,
        "network_alpha": 32,
        "conv_dim": 0,
        "conv_alpha": 0,
        "timestep_sampling": "sigmoid",
        "discrete_flow_shift": 3.0,
        "sigmoid_scale": 1.0,
        "weighting_scheme": "uniform",
        "vae_disable_cache": True,
        "exclude_patterns": "",
        "include_patterns": "",
        "network_reg_dims": "",
        "network_reg_lrs": "",
        "train_batch_size": 1,
        "precision": "mixed fp16",
        "cache_latents": True,
        "cache_latents_to_disk": True,
        "cache_text_encoder_outputs": True,
        "optimizer": "CAME",
        "recommended_values": True,
        "optimizer_args": "",
        "loss_type": "l2",
        "enable_sample_generation": False,
        "sample_every_n_epochs": 2,
        "sample_at_first": False,
        "sample_positive_prompt": "an abstract landscape in a coherent illustrative style",
        "sample_negative_prompt": "",
        "sample_resolution": "768x1344",
        "sample_seed": 42,
        "sample_cfg_scale": 4.0,
        "sample_steps": 20,
        "sample_sampler": "euler",
        "continue_from_lora": "",
        "gradient_accumulation_steps": 1,
        "seed": 42,
        "blocks_to_swap": 0,
        "speed": "Automática",
    }


_FLAG_MAP = {
    "timestep_sampling": "timestep_sampling",
    "discrete_flow_shift": "discrete_flow_shift",
    "sigmoid_scale": "sigmoid_scale",
    "weighting_scheme": "weighting_scheme",
    "vae_disable_cache": "vae_disable_cache",
    "min_snr_gamma": "min_snr_gamma",
    "noise_offset": "noise_offset",
    "loss_type": "loss_type",
    "keep_only_last_n_epochs": "save_last_n_epochs",
    "sample_at_first": "sample_at_first",
    "seed": "seed",
}

_NUMBER = r"-?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?"
_ALLOWED_OPTIMIZER_KEYS = {
    "weight_decay", "betas", "beta1", "beta2", "eps", "eps1", "eps2", "momentum", "alpha", "amp_fac", "centralization", "warmup_steps", "lr_decay", "relative_step", "d_coef", "decouple",
    "scale_parameter", "warmup_init", "clip_threshold", "decay_rate", "stochastic_rounding",
    "use_bias_correction", "safeguard_warmup", "foreach", "fused",
}


def _apply_recommended_values(settings: dict[str, Any]) -> None:
    if not settings.get("recommended_values"):
        return
    optimizer = settings["optimizer"]
    recommended_args = {
        "Prodigy": "d_coef=1 use_bias_correction=true safeguard_warmup=true weight_decay=0.01 decouple=true",
        "AdamW8bit": "weight_decay=0.1 betas=[0.9,0.99]",
        "AdamW8bitKahan": "weight_decay=0.04",
        "AdaFactor": "scale_parameter=false relative_step=false warmup_init=false",
        "CAME": "weight_decay=0.04",
    }
    if optimizer in recommended_args:
        settings["optimizer_args"] = recommended_args[optimizer]
    if optimizer in SELF_TUNED:
        settings["unet_lr"] = 1.0
        settings["text_encoder_lr"] = 1.0 if settings["text_encoder_lr"] else 0.0
        settings["network_alpha"] = settings["network_dim"]
    if optimizer == "Emosens":
        settings["unet_lr"] = 0.1 if family(settings) == "anima" else 1.0  # Its author's advice for a DiT and for a U-Net.
    if optimizer == "AdaFactor" and settings["lr_scheduler"] == "adafactor":
        settings["optimizer_args"] = "scale_parameter=true relative_step=true warmup_init=true"


SELF_TUNED = {"Prodigy", "DAdaptation", "DadaptAdam", "DadaptLion", "DAdaptAdaGrad", "DAdaptAdan"}
OWN_RHYTHM = {"RAdamScheduleFree", "AdamWScheduleFree", "Emosens"}  # They ignore the scheduler.
# With "full fp16" the LoRA itself is FP16. In a short test these ended in NaN or did not learn.
NEEDS_FP32 = {"AdamW", "CAME", "RMSProp"} | SELF_TUNED | OWN_RHYTHM
# All but the last three come with the fork's requirements.
_OPTIMIZER_TYPES = {
    "CAME": "pytorch_optimizer.CAME",
    "AdamW8bitKahan": "customized_optimizers.adam.AdamW8bitKahan",
    "RMSProp": "RMSprop",
    "Emosens": "optimizer.emosens.EmoSens",
    "Compass": "LoraEasyCustomOptimizer.compass.Compass",
    "LPFAdamW": "LoraEasyCustomOptimizer.lpfadamw.LPFAdamW",
}
# Package: repository, fixed revision and folder. Upstream removed EmoSens after this revision.
_EXTRA_SOURCES = {
    "optimizer": ("https://github.com/muooon/EmoSens.git", "fdad158dd596fa7cfd57191350305ba5ca20ad74", "."),
    "LoraEasyCustomOptimizer": ("https://github.com/derrian-distro/LoRA_Easy_Training_scripts_Backend.git",
                                "162e56de18e4d4ab96b066380606d657a68c66fa", "custom_scheduler"),
}
_SCHEDULER_TYPES = {"rex": "lr_curves.Rex", "cosine_warm_restarts": "lr_curves.CosineWarmRestarts"}
_OFFICIAL_MODELS = {
    "sd_xl_base_1.0.safetensors": "https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/resolve/462165984030d82259a11f4367a4eed129e94a7b/sd_xl_base_1.0.safetensors",
    "Illustrious-XL-v1.0.safetensors": "https://huggingface.co/OnomaAIResearch/Illustrious-XL-v1.0/resolve/89d625482edf06d545b740265482f5c8fb2cadb0/Illustrious-XL-v1.0.safetensors",
    "NoobAI-XL-v1.1.safetensors": "https://huggingface.co/Laxhar/noobai-XL-1.1/resolve/814a274af2b8097c0828819d561ec74c7d0c6cea/NoobAI-XL-v1.1.safetensors",
    "NoobAI-XL-Vpred-v1.0.safetensors": "https://huggingface.co/Laxhar/noobai-XL-Vpred-1.0/resolve/66aa55e3469c27c29a89813cd35dd95fb7485fa1/NoobAI-XL-Vpred-v1.0.safetensors",
    "sdxl_vae.safetensors": "https://huggingface.co/madebyollin/sdxl-vae-fp16-fix/resolve/207b116dae70ace3637169f1ddd2434b91b3a8cd/sdxl_vae.safetensors",
    "anima-base-v1.0.safetensors": "https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/diffusion_models/anima-base-v1.0.safetensors",
    "anima-preview2.safetensors": "https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/diffusion_models/anima-preview2.safetensors",
    "anima-preview3-base.safetensors": "https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/diffusion_models/anima-preview3-base.safetensors",
    "qwen_3_06b_base.safetensors": "https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/text_encoders/qwen_3_06b_base.safetensors",
    "qwen_image_vae.safetensors": "https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/vae/qwen_image_vae.safetensors",
}


def _as_bool(value: Any, field: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"El campo {field} debe ser booleano.")
    return value


def _number(settings: dict[str, Any], field: str, *, minimum: float | None = None, maximum: float | None = None) -> float:
    value = settings.get(field)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"El campo {field} debe ser numérico.")
    if minimum is not None and value < minimum or maximum is not None and value > maximum:
        raise ValueError(f"El campo {field} está fuera del rango permitido.")
    return value


def file_name(value: str) -> str:
    """Clean the optional name of the LoRA files; empty means the name of the project."""
    name = re.sub(r"\.safetensors$", "", value.strip(), flags=re.I).strip()
    if name and (not re.fullmatch(r"[\w][\w .-]{0,79}", name) or name.endswith(".")):
        raise ValueError("Nombre del archivo: use hasta 80 letras, números, espacios, puntos o guiones, sin rutas.")
    return name


def model_acronym(settings: dict[str, Any]) -> str:
    """Three letters of the model, then its version and the initials of the variant: Anima-1.0-Base is ANI1B."""
    name = settings.get("training_model", "")
    if settings.get("use_optional_custom_training_model") and settings.get("optional_custom_training_model"):
        name = Path(settings["optional_custom_training_model"].replace("\\", "/")).stem
    first, *rest = re.findall(r"[^\W\d_]+|\d+(?:\.\d+)*", name) or ["modelo"]
    short = [first[:3] if first[0].isalpha() else first.replace(".", "")]
    short += [re.sub(r"(\.0)+$", "", part).replace(".", "") if part[0].isdigit() else part[0] for part in rest]
    return "".join(short).upper()[:12]


def _validate_settings(settings: dict[str, Any]) -> None:
    unknown = set(settings) - set(defaults())
    if unknown:
        raise ValueError("Se recibieron campos no admitidos por el entrenador.")
    for field, choices in CHOICES.items():
        if field in settings and settings[field] not in choices:
            raise ValueError(f"La opción de {field} no está admitida por este entrenador.")
    for field in ("resolution", "num_repeats", "how_many", "network_dim", "network_alpha", "train_batch_size", "gradient_accumulation_steps", "seed", "sample_steps"):
        _number(settings, field, minimum=1)
    _number(settings, "llm_adapter_lr", minimum=0)
    _number(settings, "unet_lr", minimum=0)
    _number(settings, "text_encoder_lr", minimum=0)
    _number(settings, "lr_warmup_ratio", minimum=0, maximum=1)
    _number(settings, "lr_scheduler_number", minimum=1)
    _number(settings, "lr_scheduler_power", minimum=0)
    _number(settings, "save_every_n_epochs", minimum=1)
    _number(settings, "keep_only_last_n_epochs", minimum=0)
    _number(settings, "sample_cfg_scale", minimum=0)
    _number(settings, "ip_noise_gamma", minimum=0)
    _number(settings, "min_snr_gamma", minimum=0)
    _number(settings, "noise_offset", minimum=0, maximum=1)
    _number(settings, "caption_tag_dropout_rate", minimum=0, maximum=1)
    for field in ("flip_aug", "shuffle_tags", "use_optional_custom_training_model", "recommended_values", "cache_latents", "cache_latents_to_disk", "cache_text_encoder_outputs", "enable_sample_generation", "sample_at_first", "ip_noise_gamma_enabled", "vae_disable_cache"):
        if field in settings:
            _as_bool(settings[field], field)
    if _number(settings, "text_encoder_lr", minimum=0) != 0:
        if settings.get("cache_text_encoder_outputs"):
            raise ValueError("Desactive la caché de salidas del encoder para entrenar el encoder de texto.")
    if settings.get("cache_text_encoder_outputs") and (settings.get("shuffle_tags") or settings.get("caption_tag_dropout_rate", 0) > 0):
        raise ValueError("La caché de salidas del encoder no es compatible con shuffle de tags ni con caption_tag_dropout_rate en este runtime.")
    if settings.get("lora_type") == "LoRA" and (settings.get("conv_dim", 0) or settings.get("conv_alpha", 0)):
        raise ValueError("conv_dim y conv_alpha solo aplican a LoCon; seleccione LoCon o déjelos en 0.")
    for field in ("exclude_patterns", "include_patterns", "network_reg_dims", "network_reg_lrs"):
        value = settings.get(field, "")
        if not isinstance(value, str) or len(value) > 512:
            raise ValueError(f"El campo {field} debe ser una expresión de hasta 512 caracteres.")
        if value and field.endswith("patterns"):
            try:
                re.compile(value)
            except re.error as exc:
                raise ValueError(f"La expresión regular de {field} no es válida.") from exc
    if settings.get("use_optional_custom_training_model"):
        model = settings.get("optional_custom_training_model", "")
        if not model:
            raise ValueError("Indique la ruta del modelo local personalizado.")
    if settings["precision"] == "full fp16" and settings["optimizer"] in NEEDS_FP32:
        raise ValueError(f"{settings['optimizer']} no funciona con «full fp16»: la pérdida acaba en NaN o el LoRA no aprende. Elija «mixed fp16».")
    if settings["lr_scheduler"] == "adafactor" and settings["optimizer"] != "AdaFactor":
        raise ValueError("El scheduler adafactor solo funciona con el optimizador AdaFactor.")
    raw_args = settings.get("optimizer_args", "")
    if not isinstance(raw_args, str):
        raise ValueError("Los argumentos del optimizador deben ser texto.")
    for item in filter(None, (part.strip() for part in re.split(r"[,\s]+(?=[A-Za-z_][A-Za-z0-9_]*=)", raw_args))):
        match = re.fullmatch(r"([A-Za-z][A-Za-z0-9_]*)=(.+)", item)
        if not match or match.group(1) not in _ALLOWED_OPTIMIZER_KEYS or not re.fullmatch(rf"{_NUMBER}|true|false|\[\s*{_NUMBER}(?:\s*,\s*{_NUMBER})*\s*\]", match.group(2), re.IGNORECASE):
            raise ValueError("Los argumentos del optimizador solo admiten claves aprobadas y valores numéricos, booleanos o listas numéricas.")


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _toml_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _dataset_toml(subsets: list[dict[str, Any]], settings: dict[str, Any]) -> str:
    lines = ["[general]", f"caption_extension = {_toml_string(settings['caption_extension'])}", "", "[[datasets]]", f"resolution = {int(settings['resolution'])}", "batch_size = " + str(int(settings["train_batch_size"])), "enable_bucket = true",
             # With the fork's limit of 1024, a tall or wide image would be cropped to a square at 1024 px.
             f"max_bucket_reso = {max(1024, 2 * int(settings['resolution']))}"]
    for subset in subsets:
        lines.extend(["", "[[datasets.subsets]]", f"image_dir = {_toml_string(str(Path(subset['image_dir']).resolve()))}", f"num_repeats = {int(subset['num_repeats'])}"])
        lines.append(f"flip_aug = {'true' if settings['flip_aug'] else 'false'}")
        lines.append(f"shuffle_caption = {'true' if settings['shuffle_tags'] else 'false'}")
        lines.append(f"caption_tag_dropout_rate = {float(settings['caption_tag_dropout_rate'])}")
        if settings["activation_tags"] > 0:
            lines.append(f"keep_tokens = {int(settings['activation_tags'])}")
    return "\n".join(lines) + "\n"


def _project_path(project: Path, value: str, allowed_roots: tuple[Path, ...], *, kind: str = "file") -> Path:
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = project / candidate
    resolved = candidate.resolve()
    if not any(_inside(resolved, root.resolve()) for root in allowed_roots):
        raise ValueError("La ruta debe permanecer dentro de models u output del proyecto.")
    if kind == "file" and not resolved.is_file() or kind == "directory" and not resolved.is_dir():
        raise ValueError("La ruta local seleccionada no corresponde al tipo de archivo esperado.")
    return resolved


def _preflight_options(argv: list[str], python: Path, script: Path, repo: Path) -> None:
    # Written by backend.py for Anima after checking this same installation; for SDXL, below on its first run.
    listed = repo.parent / ("options.txt" if script.name.startswith("anima") else f"options-{script.stem}.txt")
    if listed.is_file():
        output = listed.read_text(encoding="utf-8")
    else:
        try:
            result = subprocess.run([str(python), str(script), "--help"], cwd=repo, check=True, capture_output=True, text=True, shell=False)
        except (OSError, subprocess.CalledProcessError) as exc:
            reason = _last_line(getattr(exc, "stderr", "") or str(exc))
            raise ValueError(f"No se pudo validar `{script.name} --help`; se detuvo antes de descargar modelos. {reason}") from exc
        output = result.stdout + result.stderr
        listed.write_text("\n".join(sorted(set(re.findall(r"--[A-Za-z][A-Za-z0-9_-]*", output)))), encoding="utf-8")
    supported = set(re.findall(r"--[A-Za-z][A-Za-z0-9_-]*", output))
    requested = {token for token in argv if token.startswith("--")} - {speedup.FLAG}
    unknown = sorted(requested - supported)
    if unknown:
        raise ValueError("El runtime actual no declara estas opciones: " + ", ".join(unknown) + ". Se detuvo antes de descargar modelos.")


def _preflight_precision(python: Path, precision: str, repo: Path) -> None:
    if not precision.endswith("bf16"):
        return
    result = subprocess.run([str(python), "-c", "import torch; print(torch.cuda.get_device_capability()[0] >= 8)"], cwd=repo, check=True, capture_output=True, text=True, shell=False)
    if "True" not in result.stdout:
        raise ValueError("La GPU de este runtime no informa soporte BF16; seleccione una variante FP16.")


def _optional_extensions(python, repo, opt):
    """Check that the optimizer can be imported; two sources are downloaded only when they are chosen."""
    if "." not in opt:
        return
    module, _, attr = opt.rpartition(".")
    path = os.environ.get("PYTHONPATH", "")
    source = _EXTRA_SOURCES.get(module.split(".")[0])
    if source:
        url, revision, inner = source
        folder = repo.parent / f"{url.rsplit('/', 1)[1].removesuffix('.git')}-{revision[:8]}"
        if not (folder / inner / module.split(".")[0]).is_dir():
            shutil.rmtree(folder, ignore_errors=True)
            print("Descargando el optimizador", attr, flush=True)
            for step in (["init", "-q", str(folder)], ["-C", str(folder), "fetch", "-q", "--depth", "1", url, revision],
                         ["-C", str(folder), "checkout", "-q", "FETCH_HEAD"]):
                done = subprocess.run(["git", *step], capture_output=True, text=True)
                if done.returncode:
                    shutil.rmtree(folder, ignore_errors=True)
                    raise ValueError(f"No se pudo descargar {attr}: {_last_line(done.stderr)}")
        extra = str(folder / inner)
        if extra not in path.split(os.pathsep):
            path = os.pathsep.join(filter(None, (extra, path)))
    test = "import importlib,sys;getattr(importlib.import_module(sys.argv[1]),sys.argv[2])"
    done = subprocess.run([str(python), "-c", test, module, attr], cwd=repo, env={**os.environ, "PYTHONPATH": path},
                          capture_output=True, text=True)
    if done.returncode:
        raise ValueError(f"El optimizador {attr} no se pudo cargar: {_last_line(done.stderr)}")
    if source:
        os.environ["PYTHONPATH"] = path  # The trainer is a child of this process.


def _last_line(text):
    return ((text or "").strip().splitlines() or ["sin detalles"])[-1][:300]


def checkpoint_model(path: Path) -> str:
    """The option of the list that suits a checkpoint file, from the names of its tensors; empty when unknown."""
    try:
        with Path(path).open("rb") as source:
            size = struct.unpack("<Q", source.read(8))[0]
            if not 2 <= size <= 64 * 1024 * 1024:
                return ""
            names = set(json.loads(source.read(size)))
    except (OSError, ValueError, struct.error):
        return ""
    if any(name.startswith("conditioner.embedders.1.") for name in names):
        return _VPRED if "v_pred" in names else "SDXL-1.0-Base"
    return "Anima-1.0-Base" if any(".adaln_modulation_cross_attn." in name for name in names) else ""


def _check_checkpoint(path: Path, settings: dict[str, Any]) -> None:
    found = checkpoint_model(path)
    if not found:
        return
    if MODELS[found][0] != family(settings):
        name = {"anima": "Anima", "sdxl": "SDXL"}[MODELS[found][0]]
        raise ValueError(f"{path.name} es un checkpoint de {name}. En «Modelo base», elija {found}.")
    if found == _VPRED != settings["training_model"]:
        raise ValueError(f"{path.name} es un checkpoint v-pred. En «Modelo base», elija {_VPRED}.")


def _download_official_model(name: str, destination: Path) -> None:
    url = _OFFICIAL_MODELS[name]
    request = urllib.request.Request(url, headers={"User-Agent": "AnimaStudio/1.0"})
    import uuid
    temporary = destination.with_name(destination.name + "." + uuid.uuid4().hex + ".download")
    print("Descargando", name, "en", destination.parent, flush=True)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            parsed = urlparse(response.geturl())
            host = (parsed.hostname or "").lower()
            approved = host == "huggingface.co" or host.endswith(".huggingface.co") or host.endswith(".hf.co") or host.endswith(".xethub.hf.co")
            if parsed.scheme != "https" or not approved:
                raise ValueError("La descarga fue redirigida fuera del host oficial de Hugging Face.")
            expected = response.headers.get("Content-Length")
            total = 0
            with temporary.open("wb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    output.write(chunk)
            if expected is not None and total != int(expected):
                raise ValueError("La descarga del modelo quedó incompleta; el archivo temporal fue descartado.")
            with temporary.open("rb") as source:
                prefix = source.read(8)
                if len(prefix) != 8:
                    raise ValueError("El archivo descargado no contiene un encabezado safetensors válido.")
                header_size = struct.unpack("<Q", prefix)[0]
                if header_size < 2 or header_size > min(total - 8, 64 * 1024 * 1024):
                    raise ValueError("El encabezado safetensors está fuera del rango esperado.")
                try:
                    header = json.loads(source.read(header_size))
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    raise ValueError("El encabezado safetensors no es JSON válido.") from exc
                if not isinstance(header, dict) or not header:
                    raise ValueError("El encabezado safetensors no contiene tensores.")
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def prepare(project: Path, run: Path, settings: dict[str, Any], subsets: list[dict[str, Any]], runtime: Path, *, dry_run: bool = False,
            output: str = "") -> tuple[list[str], Path]:
    """Validate inputs, write TOML under run, and return argv plus runtime cwd."""
    project = Path(project).resolve()
    run = Path(run).resolve()
    runtime = Path(runtime).resolve()
    if not _inside(run, project / "config"):
        raise ValueError("La ejecución debe quedar dentro de la carpeta config del proyecto.")
    if not isinstance(settings, dict) or not isinstance(subsets, list) or not subsets:
        raise ValueError("Se requieren parámetros y al menos una carpeta de imágenes.")
    merged = defaults()
    merged.update(settings)
    for field, sample in defaults().items():
        value = merged.get(field)
        if isinstance(sample, str) and not isinstance(value, str):
            raise ValueError(f"Texto no válido en {field}.")
        if type(sample) is int and type(value) is not int:
            raise ValueError(f"Se requiere un número entero en {field}.")
        if isinstance(sample, float):
            _number(merged, field)
    output_name = file_name(merged["output_name"]) or project.name
    if merged["cache_latents_to_disk"] and not merged["cache_latents"]:
        raise ValueError("Active la caché de latentes o desactive el guardado de latentes en disco.")
    if any(merged[k] < 0 for k in ("blocks_to_swap","conv_dim","conv_alpha","activation_tags")):
        raise ValueError("No se admiten cantidades negativas de bloques, dimensiones ni etiquetas.")
    _apply_recommended_values(merged)
    _validate_settings(merged)
    checked: list[dict[str, Any]] = []
    for item in subsets:
        if not isinstance(item, dict) or not isinstance(item.get("image_dir"), str):
            raise ValueError("Cada subconjunto debe indicar una carpeta de imágenes válida.")
        image_dir = Path(item["image_dir"]).resolve()
        if not _inside(image_dir, project / "dataset") or not image_dir.is_dir():
            raise ValueError("Las carpetas de imágenes deben existir dentro del dataset del proyecto.")
        repeats = item.get("num_repeats")
        if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
            raise ValueError("Cada subconjunto requiere un número entero positivo de repeats.")
        count = item.get("count")
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("Cada subconjunto requiere un conteo entero positivo de imágenes.")
        checked.append({"image_dir": str(image_dir), "num_repeats": repeats, "count": count})
    model_root = (project / "models").resolve()
    output_root = (project / "output").resolve()
    # Official weights stay on the Colab disk, shared by every project of the session. The project's
    # own models folder in Drive only holds files that the user put there.
    weights = runtime / "models"
    kind = family(merged)
    for other, names in ONLY.items():
        if other != kind:  # What the other family uses keeps its value on the page, but does not count.
            merged.update({key: defaults()[key] for key in names})
    custom_model = merged.get("optional_custom_training_model", "") if merged["use_optional_custom_training_model"] else ""
    if custom_model:
        dit = _project_path(project, custom_model, (model_root,))
        _check_checkpoint(dit, merged)
    else:
        dit = weights / MODELS[merged["training_model"]][1]
    resume_path = _project_path(project, merged["continue_from_lora"], (model_root, output_root)) if merged.get("continue_from_lora") else None
    adapter_path = _project_path(project, merged["llm_adapter_path"], (model_root,)) if merged.get("llm_adapter_path") else None
    tokenizer_path = _project_path(project, merged["t5_tokenizer_path"], (model_root,), kind="directory") if merged.get("t5_tokenizer_path") else None
    extra = {"--qwen3": weights / "qwen_3_06b_base.safetensors", "--vae": weights / "qwen_image_vae.safetensors"} if kind == "anima" \
        else {"--vae": weights / "sdxl_vae.safetensors"}  # The VAE inside the SDXL checkpoints overflows in FP16.
    for weight in (resume_path, adapter_path, dit, *extra.values()):
        if weight and (weight.suffix.lower() != ".safetensors" or weight.is_symlink()):
            raise ValueError("Solo se aceptan pesos .safetensors, sin enlaces simbólicos.")
    if adapter_path and merged["llm_adapter_lr"] != 0:
        raise ValueError("Para conservar fijo el LLM Adapter, llm_adapter_lr debe ser 0.")
    if merged["llm_adapter_lr"] != 0:
        raise ValueError("El entrenamiento del LLM Adapter está deshabilitado; llm_adapter_lr debe ser 0.")
    if merged["lora_type"] == "LoCon" and merged["conv_dim"] < 1:
        raise ValueError("LoCon requiere conv_dim mayor que 0.")

    run.mkdir(parents=True, exist_ok=True)
    config_path = run / "dataset.toml"
    config_path.write_text(_dataset_toml(checked, merged), encoding="utf-8")
    output_dir = project / "output" / (output or run.name)
    if output_dir.parent != project / "output" or output_dir.is_symlink():
        raise ValueError("La carpeta de salida no es válida.")
    output_dir.mkdir(parents=True, exist_ok=True)
    repo = runtime / "sd-scripts"
    script = repo / f"{kind}_train_network.py"
    python = runtime / "venv" / "bin" / "python"
    if not dry_run and (not script.is_file() or not python.is_file()):
        raise ValueError("El entorno de entrenamiento no está listo. Ejecute primero el instalador aislado del backend.")
    needed = [dit, *extra.values()]
    network_module = "lycoris.kohya" if merged["lora_type"] == "LoCon" else "networks.lora_anima" if kind == "anima" else "networks.lora"
    optimizer_type = _OPTIMIZER_TYPES.get(merged["optimizer"], merged["optimizer"])
    chosen = "constant" if merged["optimizer"] in OWN_RHYTHM else merged["lr_scheduler"]
    scheduler_type = _SCHEDULER_TYPES.get(chosen)
    scheduler = "cosine" if scheduler_type else chosen
    argv = [str(python), str(Path(__file__).resolve().with_name("run_trainer.py")), str(script), "--pretrained_model_name_or_path", str(dit), *[part for flag, path in extra.items() for part in (flag, str(path))], "--dataset_config", str(config_path), "--output_dir", str(output_dir), "--output_name", output_name, "--save_model_as", "safetensors", "--network_module", network_module, "--network_dim", str(int(merged["network_dim"])), "--network_alpha", str(int(merged["network_alpha"])), "--save_every_n_epochs", str(int(merged["save_every_n_epochs"])), "--optimizer_type", optimizer_type, "--lr_scheduler", scheduler, "--learning_rate", str(merged["unet_lr"]), "--text_encoder_lr", str(merged["text_encoder_lr"]), "--gradient_accumulation_steps", str(int(merged["gradient_accumulation_steps"])), "--gradient_checkpointing"]
    if kind == "anima":
        argv.extend(["--llm_adapter_lr", "0"])
    else:
        # Up to 225 tokens per caption, and the weights go straight to the GPU: free Colab has little RAM.
        argv.extend(["--sdpa", "--lowram", "--max_token_length", "225"])
        if merged["training_model"] == _VPRED:
            argv.extend(["--v_parameterization", "--zero_terminal_snr"])
    if scheduler_type:
        argv.extend(["--lr_scheduler_type", scheduler_type])
    if tokenizer_path:
        argv.extend(["--t5_tokenizer_path", str(tokenizer_path)])
    if adapter_path:
        argv.extend(["--llm_adapter_path", str(adapter_path)])
    if merged["preferred_unit"] == "Steps":
        argv.extend(["--max_train_steps", str(int(merged["how_many"]))])
        total_steps = int(merged["how_many"])
    else:
        images_per_epoch = sum(item["count"] * item["num_repeats"] for item in checked)
        steps_per_epoch = math.ceil(images_per_epoch / int(merged["train_batch_size"]))
        total_steps = math.ceil(steps_per_epoch / int(merged["gradient_accumulation_steps"])) * int(merged["how_many"])
        argv.extend(["--max_train_epochs", str(int(merged["how_many"]))])
    if chosen in {"constant_with_warmup", "linear", "cosine", "cosine_with_restarts", "polynomial"}:
        warmup_steps = round(total_steps * float(merged["lr_warmup_ratio"]))
        if warmup_steps:
            argv.extend(["--lr_warmup_steps", str(warmup_steps)])
    if chosen == "polynomial":
        argv.extend(["--lr_scheduler_power", str(float(merged["lr_scheduler_power"]))])
    if chosen == "cosine_with_restarts":
        argv.extend(["--lr_scheduler_num_cycles", str(int(merged["lr_scheduler_number"]))])
    if resume_path:
        argv.extend(["--network_weights", str(resume_path)])
    if merged["blocks_to_swap"]:
        argv.extend(["--blocks_to_swap", str(int(merged["blocks_to_swap"]))])
    elif kind == "anima" and merged["speed"] == "Automática":
        argv.append(speedup.FLAG)
    if not merged["text_encoder_lr"]:
        argv.append("--network_train_unet_only")
    argv.extend(["--save_precision", "fp16", "--max_data_loader_n_workers", "2"])
    precision = "mixed fp16" if merged["precision"] == "auto" else merged["precision"]
    if precision.startswith(("mixed ", "full ")):
        argv.extend(["--mixed_precision", precision.split(" ", 1)[1]])
    if precision.startswith("full "):
        argv.append("--full_" + precision.split(" ", 1)[1])
    if merged["cache_latents"]:
        argv.append("--cache_latents")
    if merged["cache_latents_to_disk"]:
        argv.append("--cache_latents_to_disk")
    if merged["cache_text_encoder_outputs"]:
        argv.append("--cache_text_encoder_outputs")
    if merged["ip_noise_gamma_enabled"] and merged["ip_noise_gamma"]:
        argv.extend(["--ip_noise_gamma", str(merged["ip_noise_gamma"])])
    if merged["lora_type"] == "LoCon" or any(merged[field] for field in ("exclude_patterns", "include_patterns", "network_reg_dims", "network_reg_lrs")):
        network_args = []
        if merged["lora_type"] == "LoCon":
            network_args.extend(["algo=locon", f"conv_dim={int(merged['conv_dim'])}", f"conv_alpha={int(merged['conv_alpha'])}"])
        for field in ("exclude_patterns", "include_patterns", "network_reg_dims", "network_reg_lrs"):
            if merged[field]:
                value = merged[field]
                if field.endswith("_patterns"):
                    value = [p.strip() for p in value.split(",") if p.strip()]
                network_args.append(f"{field}={value}")
        argv.extend(["--network_args", *network_args])
    optimizer_args = []
    if merged.get("optimizer_args"):
        optimizer_args = [x.strip() for x in re.split(r"[,\s]+(?=[A-Za-z_][A-Za-z0-9_]*=)", merged["optimizer_args"]) if x.strip()]
        optimizer_args = [re.sub(r"=(true|false)$", lambda m: "="+m[1].title(), a, flags=re.I) for a in optimizer_args]
    given = {a.split("=")[0] for a in optimizer_args}
    if merged["optimizer"] == "AdaFactor":
        # Left out, the fork takes it as true and ignores the learning rate and the scheduler.
        relative = chosen == "adafactor"
        if "relative_step" not in given:
            optimizer_args.append(f"relative_step={relative}")
        elif f"relative_step={relative}" not in optimizer_args:
            raise ValueError("Con AdaFactor, relative_step=true va con el scheduler adafactor, y relative_step=false con los demás.")
    if merged["optimizer"] == "AdamWScheduleFree" and "warmup_steps" not in given:
        optimizer_args.append(f"warmup_steps={round(total_steps * float(merged['lr_warmup_ratio']))}")
    if optimizer_args:
        argv.extend(["--optimizer_args", *optimizer_args])
    for field, flag in _FLAG_MAP.items():
        value = merged.get(field)
        if any(field in names for other, names in ONLY.items() if other != kind):
            continue
        if value in (None, "", False, 0) and field != "seed":
            continue
        if field == "text_encoder_lr" and value == 0:
            continue
        if isinstance(value, bool):
            argv.append("--" + flag)
        else:
            argv.extend(["--" + flag, str(value)])
    if merged.get("enable_sample_generation"):
        positive = str(merged["sample_positive_prompt"])
        negative = str(merged["sample_negative_prompt"])
        if "\n" in positive or "\r" in positive or "\n" in negative or "\r" in negative:
            raise ValueError("Cada prompt de muestra debe ocupar una sola línea.")
        if kind == "anima" and merged["sample_sampler"] != "euler":
            raise ValueError("Las muestras de Anima solo funcionan con Euler; seleccione `euler`.")
        if kind == "sdxl":
            argv.extend(["--sample_sampler", merged["sample_sampler"]])
        width, height = (int(part) for part in merged["sample_resolution"].split("x"))
        prompt_file = run / "sample-prompts.json"
        prompt_file.write_text(json.dumps([{"prompt": positive, "negative_prompt": negative, "width": width, "height": height, "seed": int(merged["sample_seed"]), "scale": float(merged["sample_cfg_scale"]), "sample_steps": int(merged["sample_steps"])}], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        argv.extend(["--sample_prompts", str(prompt_file), "--sample_every_n_epochs", str(int(merged["sample_every_n_epochs"]))])
    if scheduler_type:
        argv.extend(["--lr_scheduler_args", f"cycles={int(merged['lr_scheduler_number'])}", f"warmup={float(merged['lr_warmup_ratio'])}"])
    if not dry_run:
        _preflight_options(argv, python, script, repo)
        _preflight_precision(python, merged["precision"], repo)
        _optional_extensions(python, repo, optimizer_type)
        for path in needed:
            if path.is_file():
                if path.stat().st_size < 1_000_000:
                    raise ValueError(f"El modelo existente {path.name} parece incompleto; se conservó sin modificar.")
                continue
            if path == dit and custom_model:
                raise ValueError("El modelo personalizado no existe dentro de models; no se descarga desde una ruta arbitraria.")
            path.parent.mkdir(parents=True, exist_ok=True)
            _download_official_model(path.name, path)
        missing = [path.name for path in needed if not path.is_file() or path.stat().st_size < 1_000_000]
        if missing:
            raise ValueError("Faltan modelos requeridos en el disco de Colab: " + ", ".join(missing) + ".")
    # Persist settings for transparent reruns; never persist fields owned by the parent UI.
    (run / "settings.json").write_text(json.dumps(merged, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return argv, repo
