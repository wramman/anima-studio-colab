"""Describe images with WD, Canary, PixAI or Florence-2 (natural language).

Runs in its own process and environment, so the GPU memory is free again when it ends. It reads a request
from stdin and prints one "@@" JSON line per event. It never writes to the dataset: studio.py does.
"""
import csv
import json
import re
import sys

from PIL import Image

TAGGER = "SmilingWolf/wd-eva02-large-tagger-v3"
PIXAI_TAGGER = "pixai-labs/pixai-tagger-v1.0"
PIXAI_REVISION = "9fe10addf9326e292da8a85a98ea74cd91b41771"
PIXAI_CODE_REVISION = PIXAI_REVISION
CANARY_TAGGER = "ashen-sensored/wd-eva02-tagger-2026-canary"
CANARY_REVISION = "c45a59a3f17c0ca6066072b1c213e0c12a90e242"
DESCRIBER = "florence-community/Florence-2-large"
PROMPTS = {"breve": "<CAPTION>", "detallado": "<DETAILED_CAPTION>", "extenso": "<MORE_DETAILED_CAPTION>"}
PEOPLE = re.compile(r"(\d\+?(girl|boy|other)s?|multiple (girls|boys|others)|solo|no humans)")
KAOMOJI = {"0_0", "(o)_(o)", "+_+", "+_-", "._.", "<o>_<o>", "<|>_<|>", "=_=", ">_<", "3_3", "6_9", ">_o", "@_@",
           "^_^", "o_o", "u_u", "x_x", "|_|", "||_||"}


def emit(**event):
    print("@@" + json.dumps(event, ensure_ascii=False), flush=True)


def flatten(image):
    """RGB copy with transparency over white, as both models expect."""
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        image = image.convert("RGBA")
        base = Image.new("RGBA", image.size, "white")
        base.alpha_composite(image)
        image = base
    return image.convert("RGB")


def square(image):
    side = max(image.size)
    canvas = Image.new("RGB", (side, side), "white")
    canvas.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    return canvas


def tag_name(raw):
    return raw if raw in KAOMOJI else raw.replace("_", " ")


def pick_tags(scores, labels, threshold, excluded=()):
    """Order tags as people, characters and then the rest by confidence. Ratings (category 9) are ignored."""
    excluded = {tag_name(tag.strip()).casefold() for tag in excluded}
    people, characters, general = [], [], []
    for score, (name, category) in sorted(zip(scores, labels), key=lambda row: -row[0]):
        if name.casefold() in excluded:
            continue
        if category == 4 and score > max(threshold, .75):
            characters.append(name)
        elif category == 0 and score > threshold:
            (people if PEOPLE.fullmatch(name) else general).append(name)
    return ", ".join(people + characters + general)


def load_pixai_tagger(device, options):
    from transformers import pipeline

    # Let Transformers select PixAI's custom task rather than its generic classifier.
    tagger = pipeline(model=PIXAI_TAGGER, image_processor=PIXAI_TAGGER, trust_remote_code=True,
                      revision=PIXAI_REVISION, code_revision=PIXAI_CODE_REVISION,
                      device=0 if device == "cuda" else -1)
    threshold = float(options["threshold"])
    floors = {"general": threshold, "character": .27, "style": .15, "copyright": .24, "meta": .17}
    if threshold > .17:
        floors = {key: max(score, threshold) for key, score in floors.items()}
    denied = {tag_name(tag.strip()).casefold() for tag in options["excluded"]}

    def describe(image):
        results = tagger(image, threshold=floors)["results"]
        tags = []
        for category, floor in floors.items():  # Omit ratings.
            values = results.get(category, {})
            tags.extend(tag_name(name) for name, score in sorted(values.items(), key=lambda item: -item[1])
                        if score > floor and tag_name(name).casefold() not in denied)
        return ", ".join(tags)
    return describe


def load_canary_tagger(device, options):
    return load_tagger(device, options, repo=CANARY_TAGGER, revision=CANARY_REVISION)


def clean_sentence(text):
    text = re.sub(r"<[^>]*>", "", text).strip()
    text = re.sub(r"^(the|this) (image|picture|photo) (shows|depicts|features) ", "", text, flags=re.I)
    return text[:1].upper() + text[1:]


def load_tagger(device, options, *, repo=TAGGER, revision=None):
    import timm
    import torch
    from huggingface_hub import hf_hub_download
    from timm.data import create_transform, resolve_data_config

    ref = f"{repo}@{revision}" if revision else repo
    model = timm.create_model("hf-hub:" + ref, pretrained=True).to(device).eval()
    transform = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))
    with open(hf_hub_download(repo, "selected_tags.csv", revision=revision), encoding="utf-8-sig", newline="") as handle:
        labels = [(tag_name(row["name"]), int(row["category"])) for row in csv.DictReader(handle)]
    if repo == CANARY_TAGGER and len(labels) != 16473:
        raise RuntimeError(f"Canary: se esperaban 16473 etiquetas, se recibieron {len(labels)}.")

    def describe(image):
        pixels = transform(square(image)).unsqueeze(0)[:, [2, 1, 0]].to(device)  # Trained on BGR.
        with torch.inference_mode(), torch.autocast(device, torch.float16, enabled=device == "cuda"):
            scores = torch.sigmoid(model(pixels).float())[0].tolist()
        if len(scores) != len(labels):
            raise RuntimeError("Las salidas del modelo no coinciden con el vocabulario.")
        return pick_tags(scores, labels, options["threshold"], options["excluded"])
    return describe


def load_describer(device, options):
    import torch
    from transformers import AutoProcessor, Florence2ForConditionalGeneration

    dtype = torch.float16 if device == "cuda" else torch.float32
    model = Florence2ForConditionalGeneration.from_pretrained(DESCRIBER, dtype=dtype).to(device).eval()
    processor = AutoProcessor.from_pretrained(DESCRIBER)
    prompt = PROMPTS[options["detail"]]

    def describe(image):
        inputs = processor(text=prompt, images=image, return_tensors="pt").to(device, dtype)
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=512, num_beams=3, do_sample=False)
        return clean_sentence(processor.batch_decode(output, skip_special_tokens=True)[0])
    return describe


def main():
    request = json.load(sys.stdin)
    emit(stage="Cargando el modelo. La primera vez se descarga en el disco de Colab.")
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    load = {"etiquetas": load_tagger, "natural": load_describer,
            "pixai": load_pixai_tagger, "canary": load_canary_tagger}[request["engine"]]
    describe = load(device, request)
    emit(stage="Describiendo las imágenes")
    for index, path in enumerate(request["images"]):
        try:
            with Image.open(path) as source:
                text = describe(flatten(source))
        except (OSError, ValueError) as exc:
            emit(index=index, error=str(exc)[:300])
            continue
        emit(index=index, text=text)


if __name__ == "__main__":
    main()
