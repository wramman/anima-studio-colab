"""Describe each image as a vector with CLIP ViT-B/32, so that maker.py can find the ones that look the same.

Runs in the environment of the captions. Reads {"images": [...]} from stdin and prints one "@@" JSON line per image.
"""
import base64
import json
import sys

from PIL import Image

from captioner import emit, flatten

MODEL = "openai/clip-vit-base-patch32"


def main():
    request = json.load(sys.stdin)
    emit(stage="Cargando el modelo que compara. La primera vez se descarga en el disco de Colab.")
    import torch
    from transformers import AutoImageProcessor, CLIPVisionModelWithProjection
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPVisionModelWithProjection.from_pretrained(MODEL).to(device).eval()
    processor = AutoImageProcessor.from_pretrained(MODEL, use_fast=False)
    emit(stage="Comparando las imágenes")
    paths = request["images"]
    for start in range(0, len(paths), 16):
        ready = []
        for index in range(start, min(start + 16, len(paths))):
            try:
                with Image.open(paths[index]) as source:
                    source.draft("RGB", (448, 448))
                    ready.append((index, flatten(source)))
            except (OSError, ValueError) as exc:
                emit(index=index, error=str(exc)[:300])
        if not ready:
            continue
        with torch.inference_mode():
            pixels = processor(images=[image for _, image in ready], return_tensors="pt")["pixel_values"].to(device)
            vectors = model(pixel_values=pixels).image_embeds
            vectors = torch.nn.functional.normalize(vectors.float(), dim=-1).cpu().numpy().astype("<f4")
        for (index, _), vector in zip(ready, vectors):
            emit(index=index, vector=base64.b64encode(vector.tobytes()).decode())


if __name__ == "__main__":
    main()
