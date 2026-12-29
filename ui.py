"""Anima Studio · Gradio 6 interface, one instance per runtime."""
from functools import wraps
from html import escape
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse
import base64
import hashlib
import json
import os
import shutil
import sys
import time
import uuid

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
import gradio as gr
from PIL import Image, ImageOps

import dataset as ds
import maker
import planning
import recipes
import rhythm
import themes
import trainer
from downloads import SITES
from studio import Engine, style, schedule

HOME = Path(__file__).resolve().parent
LABELS = dict(
    output_name="Nombre del archivo (opcional)",
    training_model="Modelo base", use_optional_custom_training_model="Usar checkpoint local",
    optional_custom_training_model="Archivo del checkpoint", llm_adapter_path="Adaptador LLM externo",
    t5_tokenizer_path="Carpeta del tokenizer T5", llm_adapter_lr="LR del adaptador LLM",
    resolution="Resolución (px)", flip_aug="Volteo horizontal", caption_extension="Extensión",
    shuffle_tags="Mezclar etiquetas", caption_tag_dropout_rate="Dropout por etiqueta", activation_tags="Etiquetas fijas",
    num_repeats="Repeats", preferred_unit="Límite por", how_many="Cantidad", train_batch_size="Batch",
    gradient_accumulation_steps="Acumulación", save_every_n_epochs="Guardar cada N epochs",
    keep_only_last_n_epochs="Conservar últimas N epochs", unet_lr="Learning rate",
    text_encoder_lr="LR del encoder", lr_scheduler="Scheduler", lr_scheduler_number="Ciclos",
    lr_scheduler_power="Potencia polinómica", lr_warmup_ratio="Warmup (fracción)",
    ip_noise_gamma_enabled="Activar ruido de entrada", ip_noise_gamma="Gamma del ruido",
    min_snr_gamma="Min-SNR gamma", noise_offset="Noise offset",
    lora_type="Tipo de red", network_dim="Rank", network_alpha="Alpha", conv_dim="Rank conv.", conv_alpha="Alpha conv.",
    timestep_sampling="Muestreo temporal", discrete_flow_shift="Desplazamiento de flujo",
    sigmoid_scale="Escala sigmoide", weighting_scheme="Ponderación", vae_disable_cache="Desactivar caché interna del VAE",
    exclude_patterns="Patrones excluidos", include_patterns="Patrones incluidos", network_reg_dims="Rank por patrón",
    network_reg_lrs="LR por patrón", precision="Precisión", cache_latents="Guardar latentes en caché",
    cache_latents_to_disk="Caché de latentes en disco", cache_text_encoder_outputs="Cachear salidas del encoder de texto",
    optimizer="Optimizador", recommended_values="Argumentos recomendados",
    optimizer_args="Argumentos del optimizador", loss_type="Pérdida", enable_sample_generation="Generar muestras",
    sample_every_n_epochs="Muestrear cada N epochs", sample_at_first="Muestra inicial", sample_positive_prompt="Prompt",
    sample_negative_prompt="Prompt negativo", sample_resolution="Tamaño", sample_seed="Semilla de muestra",
    sample_cfg_scale="CFG", sample_steps="Steps de muestra", sample_sampler="Sampler",
    continue_from_lora="LoRA inicial", seed="Semilla", blocks_to_swap="Bloques en CPU", speed="Velocidad",
)
GROUPS = {
    "Modelo y continuidad": ("modelo", """use_optional_custom_training_model optional_custom_training_model
    continue_from_lora llm_adapter_path llm_adapter_lr t5_tokenizer_path"""),
    "Red y precisión": ("red", "speed lora_type conv_dim conv_alpha precision gradient_accumulation_steps seed blocks_to_swap"),
    "Etiquetas y caché": ("cache", """activation_tags shuffle_tags caption_tag_dropout_rate flip_aug cache_latents
    cache_latents_to_disk cache_text_encoder_outputs vae_disable_cache"""),
    "Ruido y módulos": ("flujo", """min_snr_gamma noise_offset timestep_sampling discrete_flow_shift sigmoid_scale weighting_scheme ip_noise_gamma_enabled
    ip_noise_gamma exclude_patterns include_patterns network_reg_dims network_reg_lrs"""),
    "Guardado y muestras": ("muestras", """save_every_n_epochs keep_only_last_n_epochs enable_sample_generation sample_every_n_epochs
    sample_at_first sample_positive_prompt sample_negative_prompt sample_resolution sample_seed sample_cfg_scale
    sample_steps sample_sampler"""),
}
HINTS = {
    "Modelo y continuidad": "Los modelos oficiales se descargan en el disco de Colab. Con un checkpoint propio, «Modelo base» indica de qué familia es. Las rutas son relativas al proyecto.",
    "Etiquetas y caché": "Para mezclar etiquetas o aplicar dropout, desactive antes «Cachear salidas del encoder de texto».",
}
# How much the arrows of a field change it: with Gradio's step of 1, one click took the learning rate to 1.
STEPS = dict(unet_lr=1e-5, text_encoder_lr=1e-5, llm_adapter_lr=1e-5, lr_warmup_ratio=.01, caption_tag_dropout_rate=.05,
             ip_noise_gamma=.01, noise_offset=.01, min_snr_gamma=1, sample_cfg_scale=.5)
RHYTHM = ("training_model", "optimizer", "recommended_values", "unet_lr", "lr_scheduler", "lr_warmup_ratio", "lr_scheduler_number",
          "lr_scheduler_power", "text_encoder_lr", "network_dim", "network_alpha")  # What changes the curve.
# Fields that only count when another one has a given value; the rest of the time they are shown disabled.
DEPENDS = [
    ("use_optional_custom_training_model", (True,), "optional_custom_training_model"),
    ("lora_type", ("LoCon",), "conv_dim conv_alpha"),
    ("ip_noise_gamma_enabled", (True,), "ip_noise_gamma"),
    ("lr_scheduler", ("polynomial",), "lr_scheduler_power"),
    ("lr_scheduler", ("cosine_with_restarts", "rex", "cosine_warm_restarts"), "lr_scheduler_number"),
    ("lr_scheduler", tuple(name for name in trainer.CHOICES["lr_scheduler"] if name not in ("constant", "adafactor")), "lr_warmup_ratio"),
    ("enable_sample_generation", (True,), """sample_every_n_epochs sample_at_first sample_positive_prompt sample_negative_prompt
                                 sample_resolution sample_seed sample_cfg_scale sample_steps sample_sampler"""),
]
DEPENDENT = {key: (owner, values) for owner, values, keys in DEPENDS for key in keys.split()}

INFO = dict(
    output_name="Vacío usa el nombre del proyecto. Se guarda como nombre-epoch-1.safetensors.",
    num_repeats="Veces que se usa cada imagen por epoch.", train_batch_size="Imágenes por step. En T4, empiece con 1.",
    preferred_unit="Qué detiene el entrenamiento.", how_many="Número de epochs o de steps.",
    network_dim="Capacidad del LoRA. Más alto pesa más.", network_alpha="Escala del LoRA. Igual al rank es neutro.",
    resolution="En T4, 768 con Anima y 1024 con SDXL. Bájela si falta memoria.", unet_lr="Intensidad de aprendizaje. Base: 0.00002 en Anima y 0.0001 en SDXL.",
    gradient_accumulation_steps="Simula un batch mayor sin gastar más memoria.",
    speed="Automática usa la VRAM libre para tardar menos, con el mismo resultado.",
    blocks_to_swap="Mueve bloques a la CPU: ahorra VRAM y tarda más.", seed="Mismo número, mismo orden aleatorio.",
    activation_tags="Primeras etiquetas del caption que no se mezclan. 1 protege el trigger.",
    shuffle_tags="Cambia el orden de las etiquetas en cada paso.",
    caption_tag_dropout_rate="Fracción de etiquetas que se omite al azar. 0 lo desactiva.",
    flip_aug="Duplica la variedad con imágenes en espejo. Evítelo con texto o rasgos asimétricos.",
    cache_latents="Calcula cada imagen una sola vez. Acelera el entrenamiento.",
    cache_latents_to_disk="Reutiliza el cálculo entre ejecuciones en la misma máquina de Colab.",
    cache_text_encoder_outputs="Procesa los captions una sola vez y libera memoria.",
    vae_disable_cache="Reduce el uso de memoria al preparar las imágenes.",
    save_every_n_epochs="Con 1 se guarda cada epoch.",
    keep_only_last_n_epochs="Las anteriores se eliminan de Colab y de Drive. Con 0 se conservan todas.",
    enable_sample_generation="Crea imágenes de prueba durante el entrenamiento. Usa más memoria.",
    sample_at_first="Genera una imagen antes del primer step, para comparar.",
    lr_warmup_ratio="Parte inicial con aprendizaje gradual. 0.05 es el 5 %.",
    recommended_values="Puede sustituir los argumentos, el learning rate y el alpha.",
    continue_from_lora="Opcional. Un archivo de output/ o models/. No recupera el optimizador.",
    precision="En T4 use FP16. Auto también lo elige.",
    training_model="Sobre cuál aprende el LoRA. Illustrious y NoobAI son de la familia SDXL.", use_optional_custom_training_model="Usa el archivo indicado en vez del modelo oficial.",
    optional_custom_training_model="Por ejemplo, models/archivo.safetensors.", llm_adapter_path="Opcional. Un archivo de models/.",
    llm_adapter_lr="Siempre en 0: el adaptador no se entrena.", t5_tokenizer_path="Opcional. Por ejemplo, models/t5.",
    lora_type="LoCon también entrena convoluciones.", conv_dim="Solo para LoCon.", conv_alpha="Solo para LoCon.",
    optimizer="Con el perfil T4, AdamW.", lr_scheduler="Cómo baja el learning rate. Para empezar, cosine. adafactor solo va con AdaFactor.",
    lr_scheduler_number="Solo para rex, cosine_with_restarts y cosine_warm_restarts.", lr_scheduler_power="Solo para polynomial.",
    optimizer_args="Opcional. Separe varios con espacios. Por ejemplo, weight_decay=0.01.", text_encoder_lr="Con 0, el encoder de texto queda fijo y solo aprende el modelo de imagen.",
    loss_type="Cómo se mide el error. l2 es lo habitual.",
    timestep_sampling="Qué niveles de ruido practica más.", discrete_flow_shift="Se usa con el muestreo shift.",
    sigmoid_scale="Amplitud del muestreo sigmoid.", weighting_scheme="Peso de cada nivel de ruido.",
    ip_noise_gamma_enabled="Añade ruido a la entrada para generalizar mejor.", ip_noise_gamma="Cantidad de ruido. Base: 0.05.",
    min_snr_gamma="Equilibra los niveles de ruido. Lo habitual es 5; 0 lo desactiva.",
    noise_offset="Ayuda con imágenes muy claras u oscuras. Con NoobAI v-pred, déjelo en 0.",
    exclude_patterns="Expresión regular de módulos que no se entrenan.", include_patterns="Expresión regular de módulos que sí.",
    network_reg_dims="Rank distinto para algunos módulos.", network_reg_lrs="LR distinto para algunos módulos.",
    sample_every_n_epochs="Frecuencia de las imágenes de prueba.", sample_positive_prompt="Incluya el trigger para ver el estilo.",
    sample_negative_prompt="Lo que no debe aparecer.", sample_cfg_scale="Fidelidad al prompt.",
    sample_steps="Más steps tardan más.", sample_sampler="Con Anima solo funciona euler.",
    sample_seed="Fija, para comparar epochs.", sample_resolution="Ancho por alto.",
)
MODES = [("Añadir al inicio", "inicio"), ("Añadir al final", "final"), ("Reemplazar todo", "reemplazar"),
         ("Quitar etiquetas", "quitar"), ("Una línea por imagen", "lineas")]
SCOPES = [("Todas", "todas"), ("Sin caption", "vacias"), ("Sin trigger", "sin_trigger"), ("Elegir una a una", "seleccion")]
MODE_HELP = {
    "inicio": "Pone el texto delante. Las etiquetas que ya existan se mueven al inicio, sin repetirse. Útil para el trigger.",
    "final": "Agrega al final solo las etiquetas que falten.",
    "reemplazar": "Borra el caption actual y deja solo este texto.",
    "quitar": "Elimina estas etiquetas de los captions donde aparezcan.",
    "lineas": "Reparte un grupo de captions: la línea 1 reemplaza el de la primera imagen, la 2 el de la segunda, y así.",
}


def coverage_html(captions, trigger, fresh=None):
    """A bar split by the state of the images. ``fresh`` holds the ones that a running job has just described."""
    trigger = trigger.strip()
    total = sum(map(len, captions.values()))
    if not total:
        return ('<div class="cover empty"><b>Sin imágenes para entrenar</b><p>Abra un proyecto e importe imágenes, o incluya alguna en la Galería. '
                'Cada texto debe llamarse igual que su imagen: <code>foto.png</code> y <code>foto.txt</code>.</p></div>')
    counts = dict(ok=0, new=0, none=0, off=0)
    for folder, group in captions.items():
        for name, text in group.items():
            state = ("new" if fresh and (folder, name) in fresh else "none" if not text.strip()
                     else "off" if trigger and trigger.casefold() not in text.casefold() else "ok")
            counts[state] += 1
    drawings = dict(ok=DESCRIBED, new=CHECK, none=BLANK, off=TAG)
    def words(state, n):
        return f"{n} {dict(ok='lista', new='nueva')[state]}{'s' if n != 1 else ''}" if state in ("ok", "new") else \
            f"{n} sin {'caption' if state == 'none' else 'trigger'}"
    parts, key = [], []
    if counts["ok"] == total:
        parts.append(f'<i class="ok whole">{icon(CHECK, 20)}<b>{total} {"imágenes listas" if total > 1 else "imagen lista"}</b></i>')
    else:
        for state, n in counts.items():
            if not n:
                continue
            share = n / total
            inside = share >= .45  # Room for the words in the narrowest column.
            text = words(state, n) if inside else n if state != "off" and share * 300 >= 9 * len(str(n)) + 7 else ""
            parts.append(f'<i class="{state}" style="flex:{n}">{icon(drawings[state], 20) if inside else ""}{f"<b>{text}</b>" if text else ""}</i>')
            if not inside:
                key.append(f'<span class="{state}">{icon(drawings[state], 18)}{words(state, n)}</span>')
    said = ", ".join(words(state, n) for state, n in counts.items() if n)
    quiet = ' aria-live="off"' if fresh is not None else ""  # Otherwise a screen reader would read every image.
    notes = f'<div class="key">{"".join(key)}</div>' if key else ""
    return (f'<div class="cover"{quiet}><div class="split" role="img" aria-label="De {total} imágenes: {said}">'
            f'{"".join(parts)}</div>{notes}</div>')


def bulk_plan(captions, folder, scope, trigger, name_filter, picks, every, text, mode):
    targets = ds.bulk_targets(captions, folder, scope, trigger.strip(), name_filter, picks, every)
    return targets, ds.plan_bulk(captions, targets, text, mode)


def bulk_preview(captions, folder, scope, trigger, name_filter, picks, every, text, mode):
    """Describe a bulk edit before it is applied. Returns the summary and the button state."""
    def off(message):
        return f'<div class="plan">{escape(message)}</div>', gr.update(value="Aplicar", interactive=False)
    if not any(captions.values()):
        return off("Abra un proyecto con imágenes para usar esta herramienta.")
    try:
        targets = ds.bulk_targets(captions, folder, scope, trigger.strip(), name_filter, picks, every)
        if targets and not (text or "").strip():
            return off(f"El grupo tiene {len(targets)} imágenes. Escriba el texto para ver el resultado.")
        changes = ds.plan_bulk(captions, targets, text, mode)
    except ValueError as exc:
        return off(str(exc))
    if not changes:
        return off(f"Las {len(targets)} imágenes del grupo ya están así. No hay nada que cambiar.")
    def cut(value, empty):
        value = value.strip()
        return escape(value[:150] + ("…" if len(value) > 150 else "")) if value else f"<em>{empty}</em>"
    def old(value):
        return f"<del>{cut(value, '')}</del>" if value.strip() else "<em>sin caption</em>"
    rows = "".join(f'<li><span>{escape(c["image"])}</span>{old(c["before"])}'
                   f'<ins>{cut(c["after"], "queda vacío")}</ins></li>' for c in changes[:3])
    same = len(targets) - len(changes)
    lost = sum(bool(c["before"].strip()) for c in changes) if mode in ("reemplazar", "lineas") else 0
    notes = [f"{same} ya estaban así." if same else "",
             f"<strong>Se sustituirán {lost} captions que ya tienen texto.</strong>" if lost else ""]
    more = f"<p>Y {len(changes)-3} más.</p>" if len(changes) > 3 else ""
    label = "Aplicar a 1 imagen" if len(changes) == 1 else f"Aplicar a {len(changes)} imágenes"
    return (f'<div class="plan"><b>Cambiarán {len(changes)} de {len(targets)} imágenes.</b> {" ".join(filter(None, notes))}'
            f'<ul>{rows}</ul>{more}</div>', gr.update(value=label, interactive=True))


AUTO_SCOPES = [("Las que no tienen caption", "vacias"), ("Todas", "todas"), ("Solo la imagen abierta", "abierta")]
AUTO_MODELS = [("WD EVA02 Large v3", "etiquetas"), ("PixAI Tagger v1.0", "pixai"),
               ("WD EVA02 2026 Canary", "canary"), ("Florence-2 · Lenguaje natural", "natural")]
AUTO_THRESHOLDS = {"etiquetas": .35, "pixai": .17, "canary": .61}
AUTO_HELP = {
    "pixai": "Etiquetas por categoría. Umbral general inicial: 0.17. Ejecuta código de PixAI de una revisión fija en Colab.",
    "canary": "Etiquetas de anime. Empiece con 0.61 y revise una imagen antes de procesar el lote.",
    "etiquetas": "WD Tagger. Escribe etiquetas como «1girl, blonde hair, pink dress». Recomendado para anime e ilustración.",
    "natural": "Florence-2, el modelo que usa FluxGym. Escribe frases en inglés. Recomendado para fotos y estilos realistas.",
}


def auto_controls(kind):
    """The selector is never among the outputs: choosing a model must not redraw the list it was chosen from."""
    tags = kind in AUTO_THRESHOLDS
    return (f'<p class="micro">{AUTO_HELP[kind]}</p>', gr.update(visible=tags, value=AUTO_THRESHOLDS.get(kind, .35)),
            gr.update(visible=tags), gr.update(visible=not tags))


def auto_targets(captions, folder, scope, file, every):
    if scope == "abierta":
        return [(folder, file)] if file in captions.get(folder, {}) else []
    return ds.bulk_targets(captions, folder, scope, "", "", [], every)


def auto_button(captions, folder, scope, file, every, merge="reemplazar"):
    targets = auto_targets(captions, folder, scope, file, every)
    n = len(targets)
    lost = sum(bool(captions[f][i].strip()) for f, i in targets) if merge == "reemplazar" else 0
    label = "No hay imágenes en este grupo" if not n else "Describir 1 imagen" if n == 1 else f"Describir {n} imágenes"
    if lost:
        label += f" (reemplaza {lost} caption{'s' if lost > 1 else ''})"
    return gr.update(value=label, interactive=bool(n))


def auto_html(job):
    """Progress and last captions of the automatic run; empty until the first one."""
    active = job.active()
    if not active and not job.message:
        return ""
    rows = "".join(f'<li class="{"ok" if good else "bad"}"><b>{escape(name)}</b> {escape(text)}</li>' for name, text, good in reversed(job.recent))
    rows = f'<ul aria-live="off">{rows}</ul>' if rows else ""
    if active:
        return f'<div class="auto live"><p><b>{escape(job.stage)}</b><span>{job.done} de {job.total}</span></p>{rows}</div>'
    return (f'<div class="auto {"bad" if job.failed else "done"}"><p>{icon(ALERT if job.failed else CHECK, 20)}<b>{escape(job.message)}</b></p>{rows}</div>')


def shown_value(value):
    if isinstance(value, bool):
        return "Sí" if value else "No"
    if isinstance(value, float):
        return rhythm.number(value)
    text = str(value)
    return "vacío" if not text.strip() else text[:120] + ("…" if len(text) > 120 else "")


def recipe_plan(text, name, current):
    """What an imported configuration would change on the page. ``current`` maps every setting to its value."""
    plan = recipes.read(text)
    same = bool(name) and plan["project"] == name
    new = {key: value for key, value in plan["settings"].items() if same or key not in recipes.OWN}
    changed = {key: value for key, value in new.items() if value != ("" if current[key] is None else current[key])}
    return plan, same, changed


def recipe_label(key):
    label = LABELS[key]
    return label if not key.startswith("sample_") or "uestra" in label or "uestre" in label else label + " de las muestras"


def recipe_review(text, name, current, tag, repeats, exists):
    plan, same, changed = recipe_plan(text, name, current)
    changes = [dict(label=recipe_label(key), before=shown_value("" if current[key] is None else current[key]), after=shown_value(value))
               for key, value in changed.items()]
    if same:
        for label, before, after in (("Trigger", tag or "", plan["trigger"]), ("Repeats por carpeta", repeats or "", plan["repeats"])):
            if before != after:
                changes.append(dict(label=label, before=shown_value(before), after=shown_value(after)))
    names = lambda keys: ", ".join(recipe_label(key) for key in keys[:6]) + (f" y {len(keys)-6} más" if len(keys) > 6 else "")
    notes = []
    if plan["project"] and not same:
        notes.append(dict(text=f"Es del proyecto «{plan['project']}». El trigger, el nombre del archivo y los repeats por carpeta no cambian: "
                               "para recuperarlos, abra antes ese proyecto."))
    if plan["wrong"]:
        notes.append(dict(kind="bad", text=f"Sin un valor admitido, se quedan como están: {names(plan['wrong'])}."))
    if plan["absent"]:
        notes.append(dict(text=f"No vienen en el archivo y se quedan como están: {names(plan['absent'])}."))
    if plan["unknown"]:
        notes.append(dict(text=f"Se ignoran {plan['unknown']} campos que esta versión no conoce."))
    after = {**current, **plan["settings"]}
    for key in recipes.PATHS:
        if key == "optional_custom_training_model" and not after["use_optional_custom_training_model"]:
            continue
        if after[key] and name and not exists(after[key]):
            notes.append(dict(kind="bad", text=f"{recipe_label(key)}: «{after[key]}» no está en este proyecto. Añádalo antes de entrenar."))
    about = " · ".join(filter(None, (plan["project"], str(plan["settings"].get("training_model", "")), plan["created"][:10])))
    return dict(kind="review", stamp=uuid.uuid4().hex, about=about, notes=notes, changes=changes)


def gallery_value(project, texts, ext):
    """What gallery.js draws. ``texts`` holds the captions of the included images only."""
    return {"project": project.name, "extension": ext, "stamp": time.time_ns(), "items": [
        {**item, "caption": bool(texts.get(item["folder"], {}).get(item["name"], "").strip())} for item in ds.gallery(project)]}


def picture(source, size, cache):
    """A reduced JPEG as a data URI. The copies stay on the local disk because Drive is slow to read."""
    info = source.stat()
    key = hashlib.sha1(f"{source.name}|{info.st_size}|{info.st_mtime_ns}|{size}".encode()).hexdigest()
    copy = cache / f"{key}.jpg"
    if not copy.is_file():
        with Image.open(source) as image:
            image.draft("RGB", (size, size))
            image = ImageOps.exif_transpose(image).convert("RGBA")
            image.thumbnail((size, size))
            flat = Image.new("RGB", image.size, "white")
            flat.paste(image, mask=image.getchannel("A"))
        cache.mkdir(parents=True, exist_ok=True)
        temporary = copy.with_suffix(f".{uuid.uuid4().hex}.tmp")
        flat.save(temporary, "JPEG", quality=82)
        temporary.replace(copy)
    return "data:image/jpeg;base64," + base64.b64encode(copy.read_bytes()).decode()


def maker_value(project, folders, folder, end=None):
    """What maker.js needs from the page. ``end`` tells how the last storing went."""
    return dict(project=project, folders=list(folders), folder=folder, end=end, catalog=maker.catalog())


def maker_action(engine, request, cache):
    """One entry for everything that the window «Crear dataset» asks for, except storing."""
    project, own, job, action = engine.project(request["project"]), bool(request.get("own")), engine.maker, request["action"]
    if action == "state":
        # While storing, the images are on the move: only the progress matters.
        return dict(job=job.state(), items=[] if job.storing else job.items(project,own),
                    accounts=[site for site in {*job.accounts,*job.cookies} if job.accounts.get(site) or job.cookies.get(site)])
    if action == "drive":
        if "on" in request:
            engine.keeper.set(project,request["on"] is True)
        return engine.keeper.state(project)
    if action == "check":
        maker.address(request["site"],request["query"])
    elif action == "download":
        engine.gather(project.name,**{key: request[key] for key in ("site","query","limit","smallest","account","cookies")})
    elif action == "compare":
        engine.compare(project.name,own)
    elif action == "stop":
        job.cancel()
    elif action == "discard":
        job.discard(project)
    elif action == "groups":
        return dict(groups=job.groups(project,own,request["threshold"]))
    elif action == "estimate":
        return job.estimate(project,own,request["chosen"],bool(request["convert"]),bool(request["shrink"]),min(100,max(60,int(request["quality"]))))
    elif action in ("pictures","enlarge"):
        paths = job.paths(project,own)
        def one(key):
            try:
                return picture(paths[key],1400 if action == "enlarge" else 320,cache)
            except (OSError, ValueError, KeyError):
                return ""
        with ThreadPoolExecutor(4) as pool:
            return dict(pictures=list(pool.map(one,request["ids"][:24])))
    else:
        raise ValueError("Acción desconocida.")
    return dict(ok=True)


def look_file(runtime, drive_root):
    """In Colab the choice of theme is kept in Drive: the address of the page changes with every machine."""
    return themes.Look(Path(drive_root)/"anima-studio-apariencia.json" if drive_root else Path(runtime)/"apariencia.json")


def guarded(fn):
    @wraps(fn)
    def call(*args):
        try:
            return fn(*args)
        except (ValueError, OSError, TypeError) as exc:
            raise gr.Error(str(exc)) from None
    return call


def budget(counts, manual, override, repeats, unit, amount, batch, accumulation):
    counts = counts if sum(counts.values()) else {".": manual}
    try:
        _, calc = schedule(counts, {"num_repeats": repeats, "preferred_unit": unit, "how_many": amount,
                                   "train_batch_size": batch, "gradient_accumulation_steps": accumulation}, override)
    except (ValueError, TypeError) as exc:
        return '<div class="warning">' + escape(str(exc)) + '</div>'
    low, high, total = calc["low"], calc["high"], calc["total"]
    pct = min(100, total * 100 / max(1, high))
    source = "imágenes" if counts else "estimadas"
    raw = f'Fórmula simple: {calc["raw"]:,.2f}'.rstrip("0").rstrip(".") if unit == "Epochs" else "Límite fijo de steps"
    band = f"Referencia: {low:,} a {high:,}" if low else "Sin rango de referencia"
    warn = '<div class="warning">' + escape(calc["warning"]) + '</div>' if calc["warning"] else ""
    return f'''<div class="budget"><div class="tally"><span><b>{total:,}</b> steps</span>
    <span><strong>{calc["per_epoch"]:,}</strong> por epoch</span></div>
    <div class="rail"><i style="width:{pct:.2f}%"></i></div>
    <div class="micro">{band} · {sum(counts.values())} {source}<br>{raw} · Estimación con redondeo</div>{warn}</div>'''


def rhythm_html(counts, manual, override, repeats, unit, amount, batch, accumulation, *values):
    """The curve of the learning rate for the current plan."""
    counts = counts if sum(counts.values()) else {".": manual}
    try:
        _, calc = schedule(counts, {"num_repeats": repeats, "preferred_unit": unit, "how_many": amount,
                                    "train_batch_size": batch, "gradient_accumulation_steps": accumulation}, override)
        return rhythm.curve(calc["total"], unit, amount, dict(zip(RHYTHM, values)))
    except (ValueError, TypeError) as exc:
        text = str(exc) if isinstance(exc, ValueError) else "Complete los campos vacíos para ver la curva."
        return '<div class="warning">' + escape(text) + '</div>'


def icon(paths, size=22):
    return (f'<svg viewBox="0 0 24 24" width="{size}" height="{size}" fill="none" stroke="currentColor" stroke-width="1.8" '
            f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{paths}</svg>')


LOGO = """<svg width="37" height="37" viewBox="0 0 42 42" aria-hidden="true">
        <circle cx="21" cy="21" r="21" fill="currentColor"/><path class="brand-a" d="M7 31 19 10h4L11 31zm9 0 9-16 10 16h-5l-5-9-5 9z"/></svg>"""
SUN = '<circle cx="12" cy="12" r="4.2"/><path d="M12 2.5v2.2M12 19.3v2.2M2.5 12h2.2M19.3 12h2.2M5.3 5.3l1.5 1.5M17.2 17.2l1.5 1.5M5.3 18.7l1.5-1.5M17.2 6.8l1.5-1.5"/>'
MOON = '<path d="M20.4 14.2A8.6 8.6 0 0 1 9.8 3.6a8.6 8.6 0 1 0 10.6 10.6z"/>'
GEAR = ('<circle cx="12" cy="12" r="3.1"/><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.9 2.9l-.1-.1a1.7 1.7 0 0 0-2.8 1.2v.1a2 2 0 1 1-4 0V21'
        'a1.7 1.7 0 0 0-2.9-1.2l-.1.1a2 2 0 1 1-2.8-2.9l.1-.1A1.7 1.7 0 0 0 3 14H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.2-2.9l-.1-.1a2 2 0 1 1 2.9-2.8l.1.1'
        'A1.7 1.7 0 0 0 10 3V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 2.9 1.2l.1-.1a2 2 0 1 1 2.8 2.9l-.1.1A1.7 1.7 0 0 0 21 10h.1a2 2 0 1 1 0 4H21a1.7 1.7 0 0 0-1.6 1z"/>')
CHECK, ALERT = '<circle cx="12" cy="12" r="9"/><path d="M8 12.4l2.7 2.7L16 9.6"/>', '<path d="M12 3.5 21.5 20h-19zM12 10v4.5M12 17.2v.1"/>'
TAG = '<path d="M3.5 12.2V5a1.5 1.5 0 0 1 1.5-1.5h7.2L20.5 12l-8.3 8.4z"/><circle cx="8.2" cy="8.2" r="1.3"/>'
# A picture over its line of text: written, or still blank.
DESCRIBED = '<rect x="3" y="4" width="18" height="11" rx="2"/><path d="M8.5 9.6l2.4 2.4 4.6-4.8M5 19.5h14"/>'
BLANK = '<rect x="3" y="4" width="18" height="11" rx="2"/><path d="M5 19.5h3M10.5 19.5h3M16 19.5h3M6.5 12l3.2-3.4 2.6 2.6 1.8-1.7 3.4 2.5"/>'
SHEET = '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8zM14 3v5h5M8.5 13h2M14 13h1.5M8.5 17h1.5M13.5 17h2"/>'
CROSS, CHEVRON = '<path d="M6 6l12 12M18 6L6 18"/>', '<path d="M6 9l6 6 6-6"/>'


def fold_head(name, title, note):
    """Heading that opens and closes its section; settings.js moves it."""
    return (f'<div class="step"><h2><button type="button" class="fold" aria-expanded="false" aria-controls="{name}-body">'
            f'<span>{title}</span><span class="fold-note" id="{name}-note">{note}</span>{icon(CHEVRON, 26)}</button></h2></div>')


def accounts_html(tokens):
    """Say which tokens are stored, never what they contain."""
    rows = "".join(f'<li class="{"ok" if tokens[site] else ""}"><b>{name}</b> {"token guardado en esta sesión" if tokens[site] else "sin token"}</li>'
                   for site, name in SITES.items())
    return f'<ul class="accounts">{rows}</ul>'


def build(root, runtime, *, local=False, drive_root=None):
    engine = Engine(root, runtime, drive_root=drive_root)
    look = look_file(runtime, drive_root)
    served = look.read()["theme"]
    cfg = style("Ilustración", 100)
    fields = {}
    def field(key):
        val = cfg[key]
        kw = dict(label=LABELS[key], value=val, min_width=90,
                  interactive=key!="llm_adapter_lr" and (key not in DEPENDENT or cfg[DEPENDENT[key][0]] in DEPENDENT[key][1]), info=INFO.get(key),
                  visible=key not in trainer.ONLY["sdxl"], elem_id="f-"+key.replace("_","-"))  # It starts with Anima.
        if key in trainer.CHOICES:
            item = gr.Dropdown(choices=trainer.CHOICES[key], filterable=False, **kw)
        elif isinstance(val, bool):
            item = gr.Checkbox(**kw)
        elif isinstance(val, (int,float)):
            integer = type(trainer.defaults()[key]) is int
            item = gr.Number(precision=0 if integer else None, step=1 if integer else STEPS.get(key,.1), **kw)
        else:
            item = gr.Textbox(**kw)
        fields[key] = item
        return item

    def head(number, title, hint):
        gr.HTML(f'<div class="step"><h2>{number}. {title}</h2><p>{hint}</p></div>')

    def subhead(title):
        gr.HTML(f'<div class="step sub"><h2>{title}</h2></div>')

    def maker_call(request):
        """Called by maker.js. Problems travel as text: Gradio hides the exceptions of these functions."""
        try:
            return maker_action(engine, request, Path(runtime)/"thumbs")
        except (ValueError, OSError, TypeError, KeyError) as exc:
            return {"error": str(exc) if isinstance(exc,(ValueError,OSError)) else "No se pudo completar la acción."}

    with gr.Blocks(title="Anima Studio", analytics_enabled=False, delete_cache=(3600,86400)) as demo:
        opened, counts, viewed = gr.State(""), gr.State({}), gr.State(None)
        captions = gr.State({})
        zone = gr.State("")
        target = '<span class="place">Prueba local, sin GPU</span>' if local else ""
        gr.HTML(f"""<header class="mast"><h1 class="brand">
        {LOGO}
        Anima <span>Studio</span></h1>{target}</header>
        <nav class="jump" aria-label="Secciones"><a href="#setup">Proyecto</a><a href="#data">Dataset</a><a href="#train">Entrenamiento</a><a href="#rhythm">Ritmo</a><a href="#picker">Galería</a><a href="#advanced">Avanzado</a></nav>""")
        def theme_css(name):
            """Called by settings.js."""
            return themes.css(str(name))

        def save_look(value):
            """Called by settings.js."""
            look.save(value)

        gr.HTML(f'''<button type="button" class="round" id="settings-button" aria-label="Configuración" title="Configuración" aria-haspopup="dialog" aria-expanded="false">{icon(GEAR,24)}</button>
        <button type="button" class="round" id="recipes-button" aria-label="Configuración de entrenamiento" title="Exportar o importar la configuración de entrenamiento" aria-haspopup="dialog" aria-expanded="false">{icon(SHEET,24)}</button>
        <button type="button" class="round" id="mode-button" data-mode="light" aria-label="Cambiar de modo">{icon(SUN,24)}{icon(MOON,24)}</button>''', elem_id="corner")
        def recipes_saved(_=None):
            """Called by recipes.js."""
            try:
                return dict(items=recipes.saved(engine.recipes), place=f"Drive, Loras/{recipes.FOLDER}" if drive_root else recipes.FOLDER)
            except OSError:
                return dict(error="No se pudo leer la carpeta de configuraciones.")

        def recipes_load(name):
            """Called by recipes.js."""
            try:
                return dict(text=recipes.load(engine.recipes, str(name)))
            except (ValueError, OSError) as exc:
                return dict(error=str(exc) if isinstance(exc, ValueError) else "No se pudo leer esa configuración.")

        with gr.Column(elem_id="recipes"):
            gr.HTML(f'<div class="settings-head"><h2>Configuración de entrenamiento</h2><button type="button" class="tool" id="recipes-close" '
                    f'aria-label="Cerrar la configuración de entrenamiento">{icon(CROSS)}</button></div>')
            recipe_box = gr.HTML(dict(stamp=""), html_template='<div class="recipes"></div>', elem_id="recipes-body", apply_default_css=False,
                                 js_on_load=(HOME/"recipes.js").read_text(encoding="utf-8"), server_functions=[recipes_saved,recipes_load])
        with gr.Column(elem_id="settings"):
            gr.HTML(f'<div class="settings-head"><h2>Configuración</h2><button type="button" class="tool" id="settings-close" '
                    f'aria-label="Cerrar la configuración">{icon(CROSS)}</button></div>')
            with gr.Row(elem_id="settings-body"):
                with gr.Column(min_width=280):
                    gr.HTML(lambda: dict(look=look.read(), themes=themes.catalog(), served=served), html_template='<div class="themes"></div>', elem_id="themes",
                            apply_default_css=False, js_on_load=(HOME/"settings.js").read_text(encoding="utf-8"), server_functions=[theme_css,save_look])
                with gr.Column(min_width=280):
                    gr.HTML('<h3>Cuentas para descargar modelos</h3><p class="micro">Los tokens quedan solo en la memoria de esta sesión: no se escriben '
                            'en Drive, en el proyecto ni en el registro. Los modelos de la lista «Modelo base» no los necesitan.</p>')
                    accounts = gr.HTML(lambda: accounts_html(engine.downloads.tokens), elem_id="accounts")
                    hidden = dict(type="password", max_lines=1, html_attributes=gr.InputHTMLAttributes(autocomplete="off", spellcheck=False))
                    civitai = gr.Textbox(label="Token de Civitai", placeholder="Pegue aquí el token", info="Se crea en Civitai, en Account settings, API Keys.", **hidden)
                    hugging = gr.Textbox(label="Token de Hugging Face", placeholder="hf_…", info="Basta con un token de lectura (Read).", **hidden)
                    with gr.Row():
                        keep_tokens = gr.Button("Guardar tokens", variant="primary", min_width=130)
                        drop_tokens = gr.Button("Borrar tokens", min_width=120)
                    gr.HTML('<h3>Descargar un modelo</h3><p class="micro">Se guarda en la carpeta <b>models</b> del proyecto abierto, en el disco de Colab.</p>')
                    link = gr.Textbox(label="Enlace de Civitai o Hugging Face", placeholder="https://civitai.com/models/…", max_lines=1)
                    purpose = gr.Radio([("Checkpoint de Anima o SDXL", "checkpoint"), ("LoRA inicial", "lora")], value="checkpoint", label="Usarlo como")
                    fetch = gr.Button("Descargar al proyecto", elem_id="fetch")
                    fetch_stop = gr.Button("Detener descarga", visible=False)
                    fetch_view = gr.HTML("", elem_id="fetch-view")
        with gr.Row(elem_id="bench", equal_height=False):
            with gr.Column(min_width=299, scale=10, elem_id="setup") as setup_column, gr.Column(elem_classes="sheet"):
                head(1, "Proyecto", "Abra una carpeta de trabajo y elija el punto de partida.")
                project = gr.Textbox(label="Nombre del proyecto", placeholder="Ej. Bosque de tinta", max_length=80,
                                     info="Use el mismo nombre para volver a un proyecto anterior.")
                open_button = gr.Button("Abrir o crear proyecto", variant="primary", elem_id="open-project")
                location = gr.Textbox(label="Carpeta activa", interactive=False, value="Sin proyecto abierto")
                if not local:
                    gr.Markdown("**Trabajo temporal en Colab.** Al perder la máquina se pierden los cambios en el dataset y los captions, "
                                "salvo que active «Guardar el dataset en Drive» en «Crear dataset». "
                                "Sin esa opción, Drive solo recibe los LoRA, las muestras de cada época y la configuración de cada entrenamiento, "
                                "el tema elegido y los captions de las imágenes que ya estaban allí. Los pesos finales por steps quedan en Colab.")
                field("training_model")
                with gr.Row():
                    kind = gr.Dropdown(list(planning.presets()), value="Ilustración", label="Preset de estilo", min_width=125)
                    manual = gr.Number(100, precision=0, minimum=1, label="Imágenes", min_width=92)
                apply = gr.Button("Aplicar preset Ilustración", elem_id="apply-preset")
                trigger = gr.Textbox(label="Trigger de estilo (opcional)", placeholder="Ej. tinta_xqv", elem_id="trigger",
                                     info="Palabra que activa el estilo. Debe estar en todos los captions; añádala desde Captions, «Varias imágenes».")
                field("output_name")
            with setup_column, gr.Column(elem_classes="sheet"):
                subhead("Ajustes principales")
                with gr.Row():
                    field("num_repeats")
                    field("train_batch_size")
                with gr.Row():
                    field("preferred_unit")
                    field("how_many")
                with gr.Row():
                    field("network_dim")
                    field("network_alpha")
                field("resolution")
            with gr.Column(min_width=310, scale=11, elem_id="data") as data_column, gr.Column(elem_classes="sheet"):
                head(2, "Dataset", "Importe las imágenes y describa lo que cambia en cada una.")
                gr.HTML('<p id="data-busy" role="status"></p>', elem_id="data-busy-box")
                with gr.Row():
                    folder = gr.Dropdown([("Raíz", ".")], value=".", label="Carpeta", min_width=115, interactive=True)
                    extension = field("caption_extension")
                uploads = gr.File(label="Imágenes y captions", file_count="multiple", type="filepath", height=156,
                                  elem_id="uploads",
                                  file_types=[".jpg",".jpeg",".png",".webp",".bmp",".txt",".caption"])
                creator = gr.HTML(maker_value("",["."],"."), html_template='<div class="maker"></div>', elem_id="maker", apply_default_css=False,
                                  js_on_load=(HOME/"maker.js").read_text(encoding="utf-8"), server_functions=[maker_call])
                upload = gr.Button("Importar a Colab" if not local else "Importar al proyecto", variant="primary", interactive=False, elem_id="import")
                with gr.Accordion("Carpetas y archivos", open=False):
                    new_name = gr.Textbox(label="Nombre de subcarpeta")
                    create = gr.Button("Crear carpeta", interactive=False)
                    dest = gr.Dropdown([("Raíz", ".")], value=".", label="Destino", interactive=True)
                    move = gr.Button("Mover imagen y captions", interactive=False)
                    archive = gr.Button("Archivar imagen y captions", interactive=False)
                    gr.Markdown("Archivar actúa sobre la imagen abierta y la conserva en `.archive/`. Se entrenan la raíz y todas las subcarpetas directas.")
                    overrides = gr.Textbox(value="", label="Repeats por carpeta (opcional)", placeholder='{"fondos": 2, ".": 1}')
                refresh = gr.Button("Volver a leer el dataset", interactive=False, elem_id="refresh")
            with data_column, gr.Column(elem_classes="sheet"):
                subhead("Captions")
                with gr.Column(elem_id="tally"):  # Above the tabs, and in view while it works: see style.css.
                    summary = gr.HTML(coverage_html({}, ""), elem_id="coverage")
                    with gr.Column(elem_id="auto-box"):
                        auto_view = gr.HTML(auto_html(engine.captions), elem_id="auto-view")
                        auto_stop = gr.Button("Detener y guardar lo terminado", size="sm", visible=False, elem_id="auto-stop")
                with gr.Tabs(elem_id="caption-tabs", overflow_behavior="wrap"):
                    with gr.Tab("Una imagen"):
                        entry = gr.Dropdown([], label="Imagen", interactive=True, allow_custom_value=False)
                        preview = gr.Image(label="Vista previa", show_label=False, type="pil", interactive=False, height=260, buttons=[], visible=False, elem_id="preview")
                        caption = gr.Textbox(label="Caption de esta imagen", lines=3, max_lines=9, placeholder="tinta_xqv, lighthouse, rocks, fog…",
                                             info="Mayús + Intro guarda y pasa a la siguiente imagen.")
                        with gr.Row():
                            save = gr.Button("Guardar caption", min_width=120, interactive=False)
                            advance = gr.Button("Guardar y avanzar", variant="primary", min_width=120, interactive=False)
                    with gr.Tab("Varias imágenes"):
                        bulk_text = gr.Textbox(label="Texto para el grupo", lines=3, max_lines=12, elem_id="bulk-text",
                                               placeholder="tinta_xqv, ink illustration",
                                               info="Una o varias etiquetas o frases, separadas por comas o en líneas.")
                        with gr.Row():
                            use_trigger = gr.Button("Usar el trigger", size="sm", min_width=100)
                            use_caption = gr.Button("Copiar el de la imagen abierta", size="sm", min_width=150)
                        mode = gr.Radio(MODES, value="inicio", label="Qué hacer con el texto", info=MODE_HELP["inicio"], elem_id="bulk-mode")
                        scope = gr.Radio(SCOPES, value="todas", label="A qué imágenes", elem_id="bulk-scope")
                        name_filter = gr.Textbox(label="Solo si el nombre contiene (opcional)", placeholder="Ej. daisy")
                        every = gr.Checkbox(label="Incluir todas las carpetas", value=False)
                        picks = gr.Dropdown([], label="Imágenes elegidas", multiselect=True, visible=False, interactive=True,
                                            info="Escriba parte del nombre para encontrarlas. Son de la carpeta abierta.")
                        bulk_view = gr.HTML(bulk_preview({}, ".", "todas", "", "", [], False, "", "inicio")[0], elem_id="bulk-view")
                        bulk_apply = gr.Button("Aplicar", variant="primary", interactive=False, elem_id="bulk-apply")
                    with gr.Tab("Automático"):
                        auto_engine = gr.Dropdown(AUTO_MODELS, value="etiquetas", label="Modelo para captions", filterable=False,
                                                  info="Se descarga la primera vez que lo use. Puede cambiarlo cuando quiera.", elem_id="auto-engine")
                        auto_help = gr.HTML(auto_controls("etiquetas")[0], elem_id="auto-help")
                        auto_scope = gr.Radio(AUTO_SCOPES, value="vacias", label="Qué imágenes describir", elem_id="auto-scope")
                        auto_every = gr.Checkbox(label="Incluir todas las carpetas", value=False)
                        auto_merge = gr.Radio([("Reemplazarlo", "reemplazar"), ("Conservarlo y añadir lo nuevo", "final")], value="reemplazar",
                                              label="Si la imagen ya tiene caption", visible=False)
                        auto_trigger = gr.Checkbox(label="Poner el trigger al inicio", value=True,
                                                   info="Usa el trigger de la columna Proyecto, si lo ha escrito.")
                        auto_threshold = gr.Slider(.05, .95, value=.35, step=.01, label="Certeza mínima",
                                                   info="Más baja añade etiquetas dudosas. Más alta deja solo las seguras.")
                        auto_excluded = gr.Textbox(label="Etiquetas que no quiere (opcional)", placeholder="Ej. meme, english text")
                        auto_detail = gr.Radio([("Breve", "breve"), ("Detallada", "detallado"), ("Muy detallada", "extenso")], value="detallado",
                                               label="Longitud de la descripción", visible=False)
                        auto_run = gr.Button("Abra un proyecto con imágenes", variant="primary", interactive=False, elem_id="auto-run")
                        gr.Markdown("Revise después el resultado en «Una imagen»: los modelos a veces confunden personajes y detalles.")
                bulk_undo = gr.Button("Deshacer último lote", interactive=False, elem_id="undo")
            with gr.Column(min_width=304, scale=10, elem_id="train"), gr.Column(elem_classes="sheet"):
                head(3, "Entrenamiento", "Compruebe el plan y siga el progreso.")
                check = gr.Button("Validar sin GPU", elem_id="check", interactive=False)
                launch = gr.Button("Iniciar entrenamiento" if not local else "Entrenamiento solo en Colab", variant="primary", elem_id="launch", interactive=False)
                stop = gr.Button("Detener", interactive=False, elem_id="stop")
                gr.Markdown("### Presupuesto de steps")
                display = gr.HTML(budget({},100,"",2,"Epochs",10,1,1))
                gr.Markdown("### Registro en vivo")
                status = gr.Textbox(show_label=False, interactive=False, value="En espera", max_lines=3, elem_id="status")
                logs = gr.Textbox(label="Registro", show_label=False, lines=14, max_lines=14, interactive=False,
                                  autoscroll=False, elem_id="console",
                                  placeholder="Aquí verá cada paso al validar, entrenar o generar captions.")
                gr.HTML('<p class="micro">Sigue siempre la última línea. Suba para leer y vuelva al final para seguirla otra vez.</p>')
                shutdown = gr.Checkbox(label="Liberar la GPU al finalizar con éxito", value=False,
                                       info="Desconecta en 30 segundos. Se pierde el trabajo temporal, incluidos los pesos finales por steps.", interactive=not local)
                with gr.Accordion("Cómo usar la calculadora", open=False):
                    gr.Markdown("Sin dataset, introduzca una cantidad de imágenes. Con archivos se usa el recuento real. "
                                "Fórmula: imágenes × repeats × epochs / batch. La estimación redondea por epoch y aplica "
                                "la acumulación. Los buckets pueden cambiar el resultado. El rango es orientativo.")
        def pictures(request):
            """Called by gallery.js: thumbnails for a few images."""
            p, cache = engine.project(request["project"]), Path(runtime)/"thumbs"
            def one(pair):
                try:
                    return picture(ds.locate(p,*pair),320,cache)
                except (OSError, ValueError):
                    return ""
            with ThreadPoolExecutor(8) as pool:
                return list(pool.map(one,request["pairs"][:24]))

        def enlarge(request):
            """Called by gallery.js: one image at reading size, with its caption."""
            path = ds.locate(engine.project(request["project"]),*request["pair"])
            text = path.with_suffix(ds._caption_extension(request["extension"]))
            return {"image": picture(path,1400,Path(runtime)/"thumbs"),
                    "caption": text.read_text(encoding="utf-8").strip() if text.is_file() and not text.is_symlink() else ""}

        with gr.Column(elem_id="rhythm"):
            gr.HTML('<div class="step sub"><h2>Optimizador y ritmo</h2><p>Quién ajusta el LoRA, con cuánta fuerza y qué se corrige. La curva cambia con cada ajuste.</p></div>')
            with gr.Row(elem_classes="trio", equal_height=True):
                with gr.Column(elem_classes="cell", min_width=0):
                    gr.Markdown("### Quién ajusta el LoRA")
                    field("optimizer")
                    about = gr.HTML(rhythm.note(cfg["optimizer"]))
                    field("recommended_values")
                with gr.Column(elem_classes=["cell", "cell-curve"], min_width=0):
                    gr.Markdown("### Con cuánta fuerza")
                    line = gr.HTML(rhythm_html({},100,"",2,"Epochs",10,1,1,*[cfg[k] for k in RHYTHM]), elem_id="curve")
                    for key in ("unet_lr","lr_scheduler","lr_warmup_ratio"):
                        field(key)
                with gr.Column(elem_classes="cell", min_width=0):
                    gr.Markdown("### Qué se corrige")
                    field("loss_type")
                    field("text_encoder_lr")
            with gr.Accordion("Más opciones: argumentos, ciclos y potencia", open=False, elem_id="rhythm-more"):
                for key in ("optimizer_args","lr_scheduler_number","lr_scheduler_power"):
                    field(key)
        with gr.Column(elem_id="picker"):
            gr.HTML(fold_head("picker","Galería","Elija qué imágenes se entrenan"))
            picker_body = gr.Column(elem_id="picker-body", elem_classes="fold-body")
        with picker_body:
            gr.HTML('<div class="step"><p>Marque las imágenes que entran al entrenamiento. Las demás pasan, con su '
                    'caption, a la carpeta «excluidas» del proyecto: no se borran y puede volver a incluirlas.</p></div>')
            gallery = gr.HTML({"project":"","stamp":0,"items":[]}, html_template='<div class="gallery"></div>', elem_id="gallery",
                              apply_default_css=False, js_on_load=(HOME/"gallery.js").read_text(encoding="utf-8"),
                              server_functions=[pictures,enlarge])
        with gr.Column(elem_id="advanced"):
            gr.HTML(fold_head("advanced","Ajustes avanzados","Checkpoint propio, red, ruido, caché y muestras"))
            advanced_body = gr.Column(elem_id="advanced-body", elem_classes="fold-body")
        with advanced_body:
            gr.HTML('<div class="step"><p>El preset ya trae valores para empezar. '
                    'Cambie solo lo que necesite.</p></div>')
            with gr.Row(elem_classes="bento", equal_height=True):
                for title, (slug, keys) in GROUPS.items():
                    with gr.Column(elem_classes=["cell", "cell-"+slug], min_width=0):
                        gr.Markdown("### "+title)
                        if title in HINTS:
                            gr.Markdown(HINTS[title], elem_classes="hint")
                        for key in keys.split():
                            field(key)
        with gr.Accordion("Guía técnica: estilo, captions y diagnóstico", open=False, elem_id="guide-box"):
            gr.Markdown((HOME / "GUIA.md").read_text(encoding="utf-8"), elem_id="guide")

        gr.HTML('<footer class="credit"><b>Anima Studio</b><span>© 2026 Archi Di Caprio</span></footer>')
        demo.setting_fields = fields
        assert set(cfg) == set(fields)
        opts = dict(show_progress="hidden", concurrency_id="editor", concurrency_limit=1, api_visibility="private")
        common = [opened, folder, extension, trigger]
        slots = [opened, location, counts, manual, folder, dest, entry, preview, caption, viewed, summary, captions, picks, gallery]
        def selection(p, group, file, ext):
            if not file:
                return gr.update(value=None,visible=False), "", None
            text = ds.read_caption(p, group, file, ext)
            return gr.update(value=ds.preview(p, group, file),visible=True), text, (p.name, group, file, ext, text)

        def reload(name, group, ext, tag, file=None):
            p = engine.project(name)
            texts = ds.read_captions(p, ext)
            stats = ds.coverage(texts, tag.strip())
            n = stats["total"]
            choices = [("Raíz" if f=="." else f, f) for f in stats["counts"]]
            group = group if group in stats["counts"] else "."
            files = list(texts[group])
            file = file if file in files else next(iter(files), None)
            return (p.name, str(p) if not local else "demo-data/"+p.name, stats["counts"], gr.update(value=n or 100,interactive=not n),
                    gr.update(choices=choices,value=group), gr.update(choices=choices,value=group),
                    gr.update(choices=files,value=file), *selection(p,group,file,ext),
                    coverage_html(texts,tag), texts, gr.update(choices=files,value=[]), gallery_value(p,texts,ext))

        @guarded
        def connect(name,ext,tag):
            engine.idle()
            p = engine.project(name)
            (p/"presets").mkdir(exist_ok=True)
            for src in (HOME/"presets").glob("*.json"):
                dst = p/"presets"/src.name
                if not dst.exists() and not dst.is_symlink():
                    shutil.copyfile(src,dst)
            return (*reload(name,".",ext,tag), "", None)

        def dirty(stamp, text):
            return bool(stamp) and stamp[-1] != text

        def protect_draft(stamp, text):
            if dirty(stamp, text):
                raise ValueError("Hay un caption sin guardar en «Una imagen». Guárdelo antes de continuar.")

        @guarded
        def pick(name, group, file, ext, stamp, text):
            if dirty(stamp, text) and file != stamp[2]:
                gr.Warning("Guarde el caption antes de cambiar de imagen. Su texto sigue aquí.")
                return gr.skip(), gr.skip(), gr.skip(), gr.update(value=stamp[2])
            if dirty(stamp, text):
                return [gr.skip()]*4
            return *selection(engine.project(name),group,file,ext), gr.skip()

        def browse(name, group, ext, tag, stamp, text):
            """Change of folder or extension, unless it would discard a draft."""
            if not name:
                return [gr.skip()]*(len(slots)+1)
            if dirty(stamp, text):
                gr.Warning("Guarde el caption antes de cambiar de carpeta o extensión. Su texto sigue aquí.")
                kept = [gr.skip()]*(len(slots)+1)
                kept[4], kept[-1] = gr.update(value=stamp[1]), gr.update(value=stamp[3])
                return kept
            return *reload(name,group,ext,tag), gr.skip()

        def choose(name,group,ext,tag,file,stamp,draft,texts,event: gr.EventData):
            """Include or exclude images. When it is not possible, the gallery goes back to the real state."""
            try:
                engine.idle()
                protect_draft(stamp,draft)
                p = engine.project(name)
                problems = ds.set_included(p,event.include,True) + ds.set_included(p,event.exclude,False)
                if problems:
                    gr.Warning(f"No se pudieron mover {len(problems)} imágenes. {problems[0]}")
                return reload(name,group,ext,tag,file)
            except (ValueError, OSError) as exc:
                gr.Warning(str(exc))
                return [*[gr.skip()]*(len(slots)-1), gallery_value(engine.project(name),texts,ext)]
        def keep(name,group,ext,tag,file,stamp,draft,event: gr.EventData):
            """Store what was prepared in «Crear dataset». A caption being written survives it."""
            end = dict(stamp=uuid.uuid4().hex, failed=False, error=False)
            same = [gr.skip()]*len(slots)
            try:
                if event.project != name:
                    raise ValueError("El proyecto abierto cambió. Cierre esta ventana y vuelva a abrirla.")
                if event.own:
                    protect_draft(stamp,draft)
                end["message"] = engine.store(name,own=event.own,chosen=event.chosen,convert=event.convert,shrink=event.shrink,
                                              quality=event.quality,folder=event.folder,ext=ext)
                end["failed"] = engine.maker.failed
                fresh = list(reload(name,group if event.own else event.folder,ext,tag,file))
                if dirty(stamp,draft):  # Only new images were added, so the open one is still there.
                    fresh = list(reload(name,group,ext,tag,file))
                    fresh[7:10] = [gr.skip()]*3
            except (ValueError, OSError) as exc:
                end.update(message=str(exc), error=True)
                return [*same, maker_value(name,ds.folders(engine.project(name)) if name else ["."],group,end)]
            return [*fresh, maker_value(name,fresh[2],fresh[4]["value"],end)]
        creator.store(keep,common+[entry,viewed,caption],slots+[creator],**opts)
        gr.on([opened.change,folder.change],lambda name,group,counts: maker_value(name,counts or ["."],group),[opened,folder,counts],creator,
              show_progress="hidden",api_visibility="private")
        gallery.choose(choose,common+[entry,viewed,caption,captions],slots,trigger_mode="multiple",**opts)

        def action(op):
            @guarded
            def perform(name,group,ext,tag,file,stamp,text,files,new_folder,destination):
                engine.idle()
                p = engine.project(name)
                if op not in ("save","next"):
                    protect_draft(stamp,text)
                if op in ("save","next","move","archive"):
                    if not stamp or tuple(stamp[:4]) != (p.name, group, file, ext):
                        raise ValueError("Vuelva a seleccionar la imagen antes de modificarla.")
                    if ds.read_caption(p,group,file,ext) != stamp[4]:
                        raise ValueError("El caption cambió en el proyecto. Actualice antes de guardar.")
                if op in ("save","next"):
                    ds.save_caption(p,group,file,ext,text)
                    if op == "next":
                        names=ds.images(p,group)
                        file=names[min(names.index(file)+1,len(names)-1)]
                    gr.Info("Caption guardado.")
                elif op == "upload":
                    gr.Info(ds.upload(p,group,files,ext))
                    file = None
                elif op == "create":
                    group = new_folder.strip()
                    ds.create_folder(p,group)
                elif op == "move":
                    ds.move_pair(p,group,file,destination)
                    group = destination
                elif op == "archive":
                    ds.archive_pair(p,group,file)
                    gr.Info("Archivos guardados en .archive.")
                return (*reload(name,group,ext,tag,file), None if op=="upload" else gr.skip())
            return perform

        def loading(button, text, connect_click):
            """A spinner from the click until the server answers, whether it goes well or not.

            The browser runs the events of a click in order, so the spinner has to be the first one."""
            job = json.dumps([button.elem_id, text], ensure_ascii=False)
            button.click(None,None,None,js=f"() => window.animaBusy(true, ...{job})",show_progress="hidden",api_visibility="private")
            event = connect_click()
            for ended in (event.success, event.failure):  # .then() does not run its JavaScript after an error.
                ended(None,None,None,js=f"() => window.animaBusy(false, ...{job})",show_progress="hidden",api_visibility="private")

        loading(open_button, "Cargando las imágenes y los captions…",
                lambda: open_button.click(connect, [project,extension,trigger], slots+[overrides,uploads], **opts))
        for widget, op in ((save,"save"),(advance,"next"),(upload,"upload"),(create,"create"),(move,"move"),
                           (archive,"archive"),(refresh,"read")):
            def attach(widget=widget, op=op):
                return widget.click(action(op),common+[entry,viewed,caption,uploads,new_name,dest],slots+[uploads],**opts)
            if op in ("upload","read"):
                loading(widget, "Importando los archivos…" if op=="upload" else "Leyendo el dataset…", attach)
            else:
                attach()
        @guarded
        def run_bulk(name,group,ext,tag,file,stamp,draft,texts,scope,name_filter,picks,every,text,mode):
            engine.idle()
            protect_draft(stamp,draft)
            p = engine.project(name)
            _, changes = bulk_plan(texts,group,scope,tag,name_filter,picks,every,text,mode)
            done = ds.apply_bulk(p,ext,changes)
            gr.Info(f"{done} captions guardados. Puede revertirlo con «Deshacer último lote».")
            return reload(name,group,ext,tag,file)

        @guarded
        def revert_bulk(name,group,ext,tag,file,stamp,draft):
            engine.idle()
            protect_draft(stamp,draft)
            restored, kept = ds.undo_bulk(engine.project(name))
            gr.Info(f"{restored} captions restaurados." + (f" {kept} se conservaron porque cambiaron después." if kept else ""))
            return reload(name,group,ext,tag,file)

        bulk_inputs = [captions,folder,scope,trigger,name_filter,picks,every,bulk_text,mode]
        gr.on(triggers=[i.change for i in bulk_inputs],fn=bulk_preview,inputs=bulk_inputs,outputs=[bulk_view,bulk_apply],
              trigger_mode="always_last",show_progress="hidden",api_visibility="private")
        bulk_apply.click(run_bulk,common+[entry,viewed,caption,captions,scope,name_filter,picks,every,bulk_text,mode],
                         slots,**{**opts,"show_progress":"minimal","show_progress_on":bulk_apply})
        bulk_undo.click(revert_bulk,common+[entry,viewed,caption],slots,**opts)
        mode.change(lambda m: gr.update(info=MODE_HELP[m]),mode,mode,show_progress="hidden",api_visibility="private")
        scope.change(lambda x: (gr.update(visible=x=="seleccion"),)+(gr.update(visible=x!="seleccion"),)*2,
                     scope,[picks,name_filter,every],show_progress="hidden",api_visibility="private")
        @guarded
        def take_trigger(tag, text):
            if not tag.strip():
                raise ValueError("Escriba primero el trigger de estilo en la columna Proyecto.")
            return ds.compose_caption(text,tag,"inicio")
        use_trigger.click(take_trigger,[trigger,bulk_text],bulk_text,show_progress="hidden",api_visibility="private")
        use_caption.click(lambda text: text,caption,bulk_text,show_progress="hidden",api_visibility="private")
        auto_inputs = [captions,folder,auto_scope,entry,auto_every,auto_merge]
        if not local:
            gr.on(triggers=[i.change for i in auto_inputs],fn=auto_button,inputs=auto_inputs,outputs=auto_run,
                  trigger_mode="always_last",show_progress="hidden",api_visibility="private")
        else:
            auto_run.value = "Captions automáticos solo en Colab"
        auto_engine.input(auto_controls,
                           auto_engine,[auto_help,auto_threshold,auto_excluded,auto_detail],show_progress="hidden",
                           api_visibility="private")
        auto_scope.change(lambda x: (gr.update(visible=x!="vacias"),gr.update(visible=x!="abierta")),auto_scope,
                          [auto_merge,auto_every],show_progress="hidden",api_visibility="private")

        caught = gr.State(0)  # The last run of captions that this page has shown.
        def run_auto(name,group,ext,tag,file,stamp,draft,texts,scope,every,kind,merge,use_tag,threshold,excluded,detail):
            if local or kind not in AUTO_HELP:
                raise gr.Error("Seleccione un modelo disponible en Colab.")
            still = [gr.skip()]*len(slots)
            try:
                protect_draft(stamp,draft)
                engine.idle()
                texts = ds.read_captions(engine.project(name),ext)  # The page may have missed the end of an earlier run.
                targets = auto_targets(texts,group,scope,file,every)
                if not targets:
                    raise ValueError("Ninguna imagen coincide con el grupo elegido. Si la página muestra otra cosa, pulse «Volver a leer el dataset».")
                changes = [dict(folder=f,image=i,before=texts[f][i]) for f,i in targets]
                engine.describe(name,ext,changes,dict(engine=kind,threshold=threshold,detail=detail,
                                excluded=[x for x in (excluded or "").split(",") if x.strip()]),
                                tag.strip() if use_tag else "",merge=="final")
            except (ValueError, OSError) as exc:
                raise gr.Error(str(exc)) from None
            job, place = engine.captions, slots.index(summary)
            while job.active():
                still[place] = coverage_html(texts,tag,job.finished)
                yield [*still, auto_html(job), gr.update(interactive=False), gr.update(visible=True), *engine.monitor(), gr.skip()]
                time.sleep(1)
            fresh = reload(name,group,ext,tag,file)
            yield [*fresh, auto_html(job), auto_button(fresh[11],fresh[4]["value"],scope,fresh[6]["value"],every,merge),
                   gr.update(visible=False), *engine.monitor(), job.runs]

        def catch_up(name,group,ext,tag,file,stamp,draft,seen):
            """Another tab, or a page whose event was cut, has not shown the captions that a run saved."""
            job = engine.captions
            if not name or job.active() or job.runs == seen or dirty(stamp,draft):
                return [gr.skip()]*(len(slots)+1)
            try:
                return [*reload(name,group,ext,tag,file), job.runs]
            except (ValueError, OSError):
                return [gr.skip()]*(len(slots)+1)

        # The button is at the end of the options: go up to where the progress and the result appear.
        auto_run.click(None,None,None,js="() => window.showCaptions()",show_progress="hidden",api_visibility="private")
        auto_run.click(run_auto,common+[entry,viewed,caption,captions,auto_scope,auto_every,auto_engine,auto_merge,auto_trigger,
                                        auto_threshold,auto_excluded,auto_detail],slots+[auto_view,auto_run,auto_stop,status,logs,caught],
                       show_progress="hidden",api_visibility="private",concurrency_id="autocaption",concurrency_limit=1)
        auto_stop.click(engine.captions.cancel,None,None,api_visibility="private")
        if not local:  # Keeps the progress visible after reloading the page.
            gr.Timer(3).tick(lambda: (auto_html(engine.captions),gr.update(visible=engine.captions.active())),None,
                             [auto_view,auto_stop],api_visibility="private",show_progress="hidden")
            gr.Timer(5).tick(catch_up,common+[entry,viewed,caption,caught],slots+[caught],**opts)
        trigger.change(coverage_html,[captions,trigger],summary,trigger_mode="always_last",show_progress="hidden",
                       api_visibility="private")
        for widget in (folder,extension):
            widget.input(guarded(browse),common+[viewed,caption],slots+[extension],**opts)
        entry.input(pick,[opened,folder,entry,extension,viewed,caption],[preview,caption,viewed,entry],**opts)
        caption.submit(action("next"),common+[entry,viewed,caption,uploads,new_name,dest],slots+[uploads],**opts)
        # Buttons wake up when they have something to work on; the summary of captions says what is missing.
        def available(name, texts, files):
            some = bool(name) and any(texts.values())
            undo = bool(name) and ds.can_undo_bulk(engine.project(name))
            return ([gr.update(interactive=bool(name and files))] + [gr.update(interactive=bool(name))]*2 + [gr.update(interactive=undo)] + [gr.update(interactive=some)]*5 +
                    [gr.update(interactive=some and not local)])
        gr.on(triggers=[opened.change,captions.change,uploads.change],fn=available,inputs=[opened,captions,uploads],
              outputs=[upload,refresh,create,bulk_undo,save,advance,move,archive,check,launch],
              show_progress="hidden",api_visibility="private")
        kind.change(lambda x: gr.update(value=f"Aplicar preset {x}"),kind,apply,show_progress="hidden",api_visibility="private")
        for owner, allowed, keys in DEPENDS:
            names = keys.split()
            fields[owner].change(lambda now, allowed=allowed, n=len(names): [gr.update(interactive=now in allowed)]*n if n > 1
                                 else gr.update(interactive=now in allowed),
                                 fields[owner],[fields[k] for k in names],show_progress="hidden",api_visibility="private")
        values = list(fields.values())
        @guarded
        def apply_style(kind,manual,counts,name,model):
            data = planning.preset(kind, sum(counts.values()) or manual)
            usual = dict(data)
            if name:
                path = engine.project(name)/"presets"/planning._PRESET_FILES[kind]
                if path.is_file() and not path.is_symlink() and path.stat().st_size < 32768:
                    custom = json.loads(path.read_text(encoding="utf-8"))
                    if not isinstance(custom,dict) or set(custom)-set(data):
                        raise ValueError("El JSON del preset contiene campos no admitidos.")
                    data.update({k:v for k,v in custom.items() if k not in ("num_repeats","how_many")})
            if trainer.family({"training_model": model}) == "sdxl":  # The presets are written for Anima; what the user changed stays.
                data.update({key: trainer.STARTS["sdxl"][key] for key in ("unet_lr","resolution","network_alpha") if data[key] == usual[key]})
            if data["resolution"] not in trainer.CHOICES["resolution"]:
                raise ValueError("La resolución del preset debe ser 512, 640, 768 o 1024.")
            data.update(ip_noise_gamma_enabled=False,weighting_scheme="none",recommended_values=False,optimizer_args="",
                        gradient_accumulation_steps=1,cache_text_encoder_outputs=True,text_encoder_lr=0.0,
                        lora_type="LoRA",conv_dim=0,conv_alpha=0)
            gr.Info("Preset aplicado. Se conservan el proyecto y los archivos.")
            return [data.get(key, gr.skip()) for key in fields] + [""]
        apply.click(apply_style,[kind,manual,counts,opened,fields["training_model"]],values+[overrides],**opts)
        shown = [key for names in trainer.ONLY.values() for key in names]
        started = list(trainer.STARTS["sdxl"]) + ["sample_sampler"]
        def switch(model, before):
            """Show what this family uses and, when the family changes, start from its usual values."""
            now = trainer.family({"training_model": model})
            start = {**trainer.STARTS[now], "sample_sampler": "euler"} if now != before else {}
            if start:
                gr.Info(f"{'Anima' if now == 'anima' else 'SDXL'}: learning rate {rhythm.number(start['unet_lr'])}, {start['resolution']} px y alpha {start['network_alpha']}.")
            return [gr.update(visible=key in trainer.ONLY[now]) for key in shown] + [start.get(key, gr.skip()) for key in started] + [now]
        current = gr.State("anima")
        fields["training_model"].change(switch,[fields["training_model"],current],[fields[k] for k in shown+started]+[current],
                                        show_progress="hidden",api_visibility="private")
        def recipe_error(exc):
            return dict(kind="error", stamp=uuid.uuid4().hex, text=str(exc) if isinstance(exc,ValueError) else "No se pudo usar el archivo.")

        def recipe_file(event: gr.EventData,name,tag,repeats,zone,*vals):
            try:
                form, when, now = str(event.form), recipes.moment(zone), dict(zip(fields,vals))
                return dict(kind="file", stamp=uuid.uuid4().hex, name=recipes.file_name(name,now,when,form),
                            text=recipes.write(recipes.record(name,now,tag,repeats,when),form,LABELS))
            except (ValueError, TypeError, OSError) as exc:
                return recipe_error(exc)

        def recipe_check(event: gr.EventData,name,tag,repeats,*vals):
            def exists(path):
                places = [engine.project(name)] + ([Path(drive_root)/name] if drive_root else [])
                return any((place/path).exists() for place in places)
            try:
                return recipe_review(event.text,name,dict(zip(fields,vals)),tag,repeats,exists)
            except (ValueError, TypeError, OSError) as exc:
                return recipe_error(exc)

        def recipe_adopt(event: gr.EventData,name,*vals):
            try:
                plan, same, changed = recipe_plan(event.text,name,dict(zip(fields,vals)))
            except (ValueError, TypeError, OSError) as exc:
                return [gr.skip()]*(len(fields)+3) + [recipe_error(exc)]
            # Saying which family is on screen keeps ``switch`` from putting its starting values over the imported ones.
            now = trainer.family({**dict(zip(fields,vals)), **changed})
            own = [plan["trigger"], plan["repeats"]] if same else [gr.skip()]*2
            return [changed.get(key,gr.skip()) for key in fields] + own + [now, dict(kind="done", stamp=uuid.uuid4().hex,
                    text="Configuración aplicada. Revise el plan antes de entrenar.")]

        def follow_extension(name,group,ext,tag,stamp,text):
            """The imported file may use the other extension for the captions."""
            return [gr.skip()]*(len(slots)+1) if stamp and stamp[3] == ext else browse(name,group,ext,tag,stamp,text)

        recipe_box.save_as(recipe_file,[opened,trigger,overrides,zone]+values,recipe_box,**opts)
        recipe_box.review(recipe_check,[opened,trigger,overrides]+values,recipe_box,**opts)
        recipe_box.adopt(recipe_adopt,[opened]+values,values+[trigger,overrides,current,recipe_box],**opts).then(
            guarded(follow_extension),common+[viewed,caption],slots+[extension],**opts)
        plan_inputs = [counts,manual,overrides]+[fields[k] for k in ("num_repeats","preferred_unit","how_many",
                                                                      "train_batch_size","gradient_accumulation_steps")]
        gr.on(triggers=[i.change for i in plan_inputs],fn=budget,inputs=plan_inputs,outputs=display,
              trigger_mode="always_last",show_progress="hidden",api_visibility="private")
        curve_inputs = plan_inputs + [fields[k] for k in RHYTHM]
        gr.on(triggers=[i.change for i in curve_inputs],fn=rhythm_html,inputs=curve_inputs,outputs=line,
              trigger_mode="always_last",show_progress="hidden",api_visibility="private")
        fields["optimizer"].change(rhythm.note,fields["optimizer"],about,show_progress="hidden",api_visibility="private")
        def execute(dry):
            @guarded
            def go(name, typed, tag, overrides, auto, original, edited, zone, *vals):
                if not name or name != typed.strip():
                    raise ValueError("Abra el proyecto indicado antes de continuar.")
                if original and original[-1] != edited:
                    raise ValueError("Guarde primero el caption editado.")
                if local and not dry:
                    raise ValueError("El modo local no ejecuta entrenamientos.")
                engine.start(name,dict(zip(fields,vals)),overrides,tag,dry,auto,zone)
                return engine.monitor()
            return go
        for btn, dry in ((launch,False),(check,True)):
            btn.click(execute(dry),[opened,project,trigger,overrides,shutdown,viewed,caption,zone]+values,[status,logs],**opts)
        logs.change(None,None,None,js="() => window.followLog?.()",show_progress="hidden",api_visibility="private")
        # Each project offers its own file name again; one typed before opening the first project is kept.
        def recall(name, before, typed):
            last = engine.last_file_name(name) if name else ""
            return last if last or before else typed, name
        named = gr.State("")
        opened.change(recall,[opened,named,fields["output_name"]],[fields["output_name"],named],show_progress="hidden",
                      api_visibility="private")
        quiet = dict(show_progress="hidden", api_visibility="private")
        @guarded
        def remember(first, second):
            if not (first.strip() or second.strip()):
                raise ValueError("Pegue al menos un token.")
            for site, value in (("civitai",first),("huggingface",second)):
                if value.strip():
                    engine.downloads.remember(site,value)
            gr.Info("Tokens guardados para esta sesión.")
            return "", "", accounts_html(engine.downloads.tokens)

        def forget():
            for site in SITES:
                engine.downloads.remember(site,"")
            return "", "", accounts_html(engine.downloads.tokens)

        def run_fetch(name, address, use, model):
            job = engine.downloads
            try:
                if not name:
                    raise ValueError("Abra primero un proyecto: el modelo se guarda en él.")
                engine.download(name,address)
            except (ValueError, OSError) as exc:
                raise gr.Error(str(exc)) from None
            note = lambda text, kind="": f'<p class="fetch-note {kind}" role="status">{escape(text)}</p>'
            still = [gr.skip()]*4
            while job.active():
                yield [gr.update(interactive=False),gr.update(visible=True),note(job.stage or "Terminando"),*still,*engine.monitor()]
                time.sleep(1)
            chosen = still
            if job.result:
                chosen = [True,job.result,gr.skip(),gr.skip()] if use == "checkpoint" else [gr.skip(),gr.skip(),job.result,gr.skip()]
                found = trainer.checkpoint_model(engine.project(name)/job.result) if use == "checkpoint" else ""
                if found and (trainer.family({"training_model": found}) != trainer.family({"training_model": model}) or "Vpred" in found):
                    chosen[3] = found
            text = job.message
            if job.result:
                text += ". Ya está elegido en Ajustes avanzados, «Modelo y continuidad»."
            yield [gr.update(interactive=True),gr.update(visible=False),note(text,"bad" if job.failed else "ok"),*chosen,*engine.monitor()]

        stop.click(engine.stop,None,[status,logs],api_visibility="private")
        gr.Timer(3).tick(lambda: (*engine.monitor(),gr.update(interactive=engine.active()),gr.update(visible=engine.downloads.active())),None,
                         [status,logs,stop,fetch_stop],api_visibility="private",show_progress="hidden")
        keep_tokens.click(remember,[civitai,hugging],[civitai,hugging,accounts],**quiet)
        drop_tokens.click(forget,None,[civitai,hugging,accounts],**quiet)
        custom = [fields[k] for k in ("use_optional_custom_training_model","optional_custom_training_model","continue_from_lora","training_model")]
        gr.on([fetch.click,link.submit],run_fetch,[opened,link,purpose,fields["training_model"]],[fetch,fetch_stop,fetch_view,*custom,status,logs],
              concurrency_id="download",concurrency_limit=1,**quiet)
        fetch_stop.click(engine.downloads.cancel,None,None,**quiet)
        # The date of the output folder is the one of the person, not the one of the machine.
        demo.load(lambda name: str(name)[:64],zone,zone,js="() => Intl.DateTimeFormat().resolvedOptions().timeZone",**quiet)
    return demo


# Gradio writes lang="en" and does not announce HTML that changes by itself.
PAGE_JS = """() => {
  document.documentElement.lang = 'es';
  for (const id of ['coverage', 'bulk-view', 'auto-view']) document.getElementById(id)?.setAttribute('aria-live', 'polite');
  // Gradio leaves the button around the preview without a name.
  const name = () => document.querySelector('#preview .image-frame')?.closest('button')?.setAttribute('aria-label', 'Ampliar la imagen');
  name();
  new MutationObserver(name).observe(document.getElementById('data'), {childList: true, subtree: true});

  // Which jobs of the dataset are running. Very short ones stay long enough to be seen.
  const jobs = new Map();
  window.animaBusy = (on, id, text) => {
    const button = document.getElementById(id), note = document.getElementById('data-busy');
    if (on) jobs.set(id, {text, since: Date.now()});
    const end = () => {
      if (!on) jobs.delete(id);
      button?.classList.toggle('busy', on);
      button?.setAttribute('aria-busy', on);
      document.getElementById('data')?.classList.toggle('loading', jobs.size > 0);
      if (note) note.textContent = [...jobs.values()].at(-1)?.text ?? '';
    };
    const left = on ? 0 : 450 - (Date.now() - (jobs.get(id)?.since ?? 0));
    if (left > 0) setTimeout(end, left); else end();
  };

  window.showCaptions = () => setTimeout(() => document.getElementById('tally')?.scrollIntoView(
    {block: 'start', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth'}), 350);

  // The live log follows its last line until the person scrolls up, and again once they return to the end.
  const box = () => document.querySelector('#console textarea');
  let following = true, place = 0, touched = 0;
  const settle = () => { const b = box(); if (b) { place = b.scrollTop; following = b.scrollHeight - b.scrollTop - b.clientHeight < 30; } };
  const inside = event => { if (event.target === box()) { touched = Date.now(); setTimeout(settle, 120); } };
  for (const type of ['wheel', 'touchmove', 'pointerup', 'keyup']) document.addEventListener(type, inside, {capture: true, passive: true});
  // Replacing the text also moves the scroll, so only the movements that come from the person count.
  document.addEventListener('scroll', event => { if (event.target === box() && Date.now() - touched < 800) settle(); }, true);
  window.followLog = () => setTimeout(() => { const b = box(); if (b) b.scrollTop = following ? b.scrollHeight : place; }, 60);
}"""


def login_page(look):
    """Gradio draws the form and does not load our styles there: they travel with the message."""
    return (f'<style>{themes.login_css(look)}</style><span class="login-brand">{LOGO}<span><b>Anima</b> Studio</span></span>'
            '<span class="login-hint">Escriba el usuario y la clave que aparecen junto al enlace, en la consola de Colab.</span>')


def serve():
    parser = argparse.ArgumentParser()
    parser.add_argument("--colab",action="store_true")
    parser.add_argument("--port",type=int)
    args = parser.parse_args()
    runtime = HOME.parent / "runtime"
    root = runtime / "projects" if args.colab else HOME.parent / "demo-data"
    drive_root = Path("/content/drive/MyDrive/Loras") if args.colab else None
    auth = None
    if args.colab:
        password = sys.stdin.readline().rstrip("\r\n")
        if len(password)<12:
            raise SystemExit("Se requiere una contraseña de al menos 12 caracteres.")
        auth = ("anima",password)
    look = look_file(runtime, drive_root).read()
    theme = themes.make(look["theme"])
    demo = build(root, runtime, local=not args.colab, drive_root=drive_root)
    demo.queue().launch(share=args.colab,auth=auth,auth_message=login_page(look),inline=False,server_name="127.0.0.1",
                        server_port=args.port,theme=theme,js=PAGE_JS,css=(HOME/"style.css").read_text(encoding="utf-8"),
                        blocked_paths=[str(root), str(runtime), str(HOME)] + (["/content/drive"] if args.colab else []),
                        max_file_size="48mb",enable_monitoring=False,footer_links=[],show_error=False,
                        allowed_paths=[],ssr_mode=False,run_history=False)


if __name__ == "__main__":
    serve()

