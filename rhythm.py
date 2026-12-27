"""The curve of the learning rate, drawn from the settings. It only uses the CPU, when a setting changes."""
import math
from html import escape

import lr_curves
import trainer
from trainer import SELF_TUNED

RESTARTS = {"rex", "cosine_warm_restarts"}
NOTES = {
    "AdamW": "Estable. Usted fija el learning rate.",
    "AdamW8bit": "Como AdamW, con menos memoria.",
    "AdamW8bitKahan": "Como AdamW8bit, con menos error de redondeo.",
    "Lion": "Da pasos más bruscos. Suele pedir un learning rate menor.",
    "SGDNesterov": "Clásico y simple. Suele pedir un learning rate mayor.",
    "SGDNesterov8bit": "Clásico, con menos memoria. Suele pedir un learning rate mayor.",
    "AdaFactor": "Ahorra memoria. Usted fija el learning rate.",
    "CAME": "Ahorra memoria. Hay informes de pérdida NaN con Anima: haga antes una prueba corta.",
    "RMSProp": "Clásico y con pocos ajustes. Usted fija el learning rate.",
    "Compass": "Experimental. Refuerza la dirección que se mantiene entre steps. Se descarga al usarlo.",
    "LPFAdamW": "Experimental. AdamW con el gradiente suavizado. Se descarga al usarlo.",
    "RAdamScheduleFree": "No usa scheduler ni warmup: calcula su propio promedio. Usted fija el learning rate.",
    "AdamWScheduleFree": "No usa scheduler, solo warmup. Usted fija el learning rate.",
    "Emosens": "Experimental. No usa scheduler ni warmup: ajusta su ritmo según cómo cambia la pérdida. Pide un learning rate cercano a 0.1 con Anima y a 1 con SDXL. Se descarga al usarlo.",
    **{name: "Busca el learning rate por su cuenta. Escriba 1 o active los argumentos recomendados." for name in SELF_TUNED},
}


def number(value):
    return f"{value:.10f}".rstrip("0").rstrip(".")


def ceiling(peak):
    """Top of the axis: a round number, so the height of the curve also changes with the learning rate."""
    unit = 10 ** math.floor(math.log10(peak) + 1e-9)
    return next(unit * n for n in (1, 2, 4, 6, 10, 20) if unit * n >= peak * (1 - 1e-9))


def strength(scheduler, step, total, warm, cycles, power, peak):
    """Learning rate at a step, as the trainer computes it."""
    if scheduler == "constant":
        return peak
    if step < warm:
        return peak * step / warm
    done = min(1, (step - warm) / max(1, total - warm))
    if scheduler == "constant_with_warmup":
        return peak
    if scheduler == "linear":
        return peak * (1 - done)
    if scheduler == "cosine":
        return peak * .5 * (1 + math.cos(math.pi * done))
    if scheduler == "cosine_with_restarts":
        return 0 if done >= 1 else peak * .5 * (1 + math.cos(math.pi * (cycles * done % 1)))
    if scheduler == "polynomial":
        return min(peak, 1e-7) + max(0, peak - 1e-7) * (1 - done) ** power
    raise ValueError("Scheduler desconocido.")


def warmup(scheduler, total, ratio, cycles):
    if scheduler == "constant":
        return 0
    if scheduler in RESTARTS:
        return lr_curves.cycle_plan(total, cycles, ratio)[1]
    return round(total * ratio)


def note(optimizer):
    return f'<p class="micro">{NOTES[optimizer]}</p>'


def curve(total, unit, amount, settings):
    """HTML of the chart. The labels are outside the drawing, so they keep their size on any screen."""
    used = dict(settings)
    trainer._apply_recommended_values(used)
    scheduler, peak = used["lr_scheduler"], float(used["unet_lr"])
    ratio, power, cycles = float(used["lr_warmup_ratio"]), float(used["lr_scheduler_power"]), int(used["lr_scheduler_number"])
    if scheduler == "adafactor":
        if used["optimizer"] != "AdaFactor":
            raise ValueError("El scheduler adafactor solo funciona con el optimizador AdaFactor.")
        return '<p class="micro">AdaFactor calcula el learning rate en cada step según el tamaño de los pesos. No usa el que usted escribe, así que no hay curva que dibujar.</p>'
    if used["optimizer"] == "Emosens":
        return (f'<p class="micro">Emosens parte de {number(peak)} y ajusta el learning rate en cada step según la pérdida. '
                'No usa el scheduler ni el warmup, así que no hay curva que dibujar.</p>')
    free = used["optimizer"] in trainer.OWN_RHYTHM
    if free:
        scheduler = "constant_with_warmup" if used["optimizer"] == "AdamWScheduleFree" else "constant"
    if not (math.isfinite(peak) and peak > 0):
        raise ValueError("Escriba un learning rate mayor que cero para ver la curva.")
    if not 0 <= ratio < 1:
        raise ValueError("El warmup debe ser una fracción entre 0 y 1.")
    if cycles < 1 or not (math.isfinite(power) and power >= 0):
        raise ValueError("Revise los ciclos y la potencia en «Más opciones».")
    top = ceiling(peak)
    warm = warmup(scheduler, total, ratio, cycles)
    steps = {round(total * i / 240) for i in range(241)} | {warm}
    if scheduler in RESTARTS and cycles <= 40:
        size = max(1, total // cycles)
        steps |= {min(total, max(0, size * c + shift)) for c in range(cycles + 1) for shift in (-1, 0, warm)}
    def height(step):
        if scheduler in RESTARTS:
            return peak * lr_curves.factor(scheduler, step, total, cycles, ratio)
        return strength(scheduler, step, total, warm, cycles, power, peak)
    points = " ".join(f"{100 * s / total:.3f},{100 - 100 * height(s) / top:.3f}" for s in sorted(steps))
    length = amount if unit == "Epochs" else total
    every = max(1, math.ceil(length / 5))
    marks = [m for m in range(0, length, every) if length - m > length * .1]
    ticks = "".join(f'<span style="left:{100 * m / length:.2f}%">{m:,}</span>' for m in marks)
    ticks += f'<span class="end">{length:,}</span>'
    plan = f"{amount:,} epoch{'' if amount == 1 else 's'}, {total:,} steps" if unit == "Epochs" else f"{total:,} steps"
    share = 100 * warm / total
    label = f"Warmup: {warm:,} step{'' if warm == 1 else 's'}" + (" por ciclo" if scheduler in RESTARTS and cycles > 1 else "") if warm else "Sin warmup"
    tuned = ""
    if used["optimizer"] in SELF_TUNED:
        tuned = "El optimizador multiplica esta curva por el learning rate que encuentra."
    if free:
        tuned = f"{used['optimizer']} no usa el scheduler elegido."
    if used != settings and used["unet_lr"] != settings["unet_lr"]:
        tuned = f"Los argumentos recomendados usan learning rate 1 y alpha {used['network_dim']}. " + tuned
    text = f"Curva {scheduler}: máximo {number(peak)}, {total:,} steps, {label.lower()}."
    return f'''<figure class="curve" role="img" aria-label="{escape(text)}"><figcaption><b>{"<i></i>" if warm else ""}{label}</b><span>Máximo {number(peak)}, {plan}</span></figcaption>
    <div class="curve-y"><span>{number(top)}</span><span>{number(top / 2)}</span><span>0</span></div>
    <div class="curve-plot"><i style="width:{share:.2f}%"></i><svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><path class="grid" d="M0 0H100M0 50H100M0 100H100"/>
    <polygon points="0,100 {points} 100,100"/><polyline points="{points}"/></svg></div>
    <div class="curve-x">{ticks}</div></figure>''' + (f'<p class="micro">{tuned.strip()}</p>' if tuned else "")
