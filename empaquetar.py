"""Build a self-contained Colab notebook (a cover and one code cell) with only the standard library."""
import base64
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILES = ["backend.py", "dataset.py", "planning.py", "trainer.py", "run_trainer.py", "speedup.py", "studio.py", "captioner.py", "autocaption.py", "downloads.py", "maker.py", "keeper.py", "rhythm.py", "lr_curves.py", "fetcher.py", "comparer.py", "themes.py", "recipes.py", "ui.py",
         "style.css", "gallery.js", "settings.js", "maker.js", "recipes.js",
         "GUIA.md", "presets/anime.json", "presets/ilustracion.json", "presets/pintura.json", "presets/3d.json"]


def bundle():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as package:
        for name in FILES:
            data = (ROOT/name).read_bytes()
            if name.endswith(".py"):
                compile(data, name, "exec")
            package.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)
    return buffer.getvalue()


def make(scaffold=None):
    notebook = scaffold or dict(nbformat=4, nbformat_minor=5)
    notebook["metadata"] = {"accelerator":"GPU", "colab":{"gpuType":"T4","provenance":[]},
                            "kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}}
    raw = bundle()
    digest = hashlib.sha256(raw).hexdigest()
    parts = base64.b64encode(raw).decode("ascii")
    template = (ROOT/"launch_colab.py").read_text(encoding="utf-8")
    code = template.replace("__DIGEST__", digest).replace('"__ARCHIVE__"', '"'+parts+'"')
    compile(code, "<colab>", "exec")
    cover = (ROOT/"PORTADA.md").read_text(encoding="utf-8")
    notebook["cells"] = [dict(cell_type="markdown",id="portada",source=cover.splitlines(True),metadata={"id":"portada"}),
                         dict(cell_type="code",id="anima-studio",source=code.splitlines(True),
                             metadata={"id":"anima-studio", "cellView":"form"},
                             outputs=[],execution_count=None)]
    return notebook


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"Anima-Studio.ipynb"
    out.write_text(json.dumps(make(),ensure_ascii=False,indent=1),encoding="utf-8")
    print(out)

