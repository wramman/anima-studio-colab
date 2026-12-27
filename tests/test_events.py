"""Check actual Gradio callback bindings with a disposable project, no HTTP or GPU."""
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path

from PIL import Image

import ui


class EventTests(unittest.TestCase):
    def test_tagger_choices_and_controls(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            app = ui.build(root / "projects", root, drive_root=root / "drive")
            selector = next(c for c in app.blocks.values() if getattr(c, "elem_id", None) == "auto-engine")
            self.assertEqual({k for _, k in selector.choices}, {"etiquetas", "natural", "pixai", "canary"})
            change = next(fn for fn in app.fns.values() if (selector._id, "input") in fn.targets)
            for key, default in (("pixai", .17), ("canary", .61), ("etiquetas", .35), ("natural", None)):
                help_text, slider, excluded, detail = change.fn(key)
                self.assertTrue(help_text)
                self.assertEqual(slider["visible"], key != "natural")
                self.assertEqual(excluded["visible"], key != "natural")
                self.assertEqual(detail["visible"], key == "natural")
                if default is not None:
                    self.assertEqual(slider["value"], default)
            self.assertFalse((root / "drive").exists())

    def test_open_upload_edit_preset_dryrun(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            app = ui.build(root / "Loras",root / "rt")
            def handler(text):
                for dep in (d for d in app.fns.values() if d.fn):
                    for key, event in dep.targets:
                        if event=="click" and getattr(app.blocks[key],"value",None)==text:
                            return dep.fn
                self.fail("Missing callback " + text)
            result = handler("Abrir o crear proyecto")("Nube",".txt","")
            self.assertEqual(result[0], "Nube")
            img = root / "cloud.png"
            Image.new("RGB",(64,64)).save(img)
            sidecar = img.with_suffix(".txt")
            sidecar.write_text("cloud",encoding="utf-8")
            args = ["Nube",".",".txt",""]
            upd = handler("Importar a Colab")(*args,None,None,"",[str(img),str(sidecar)],"",".")
            self.assertEqual(upd[2],{".":1})
            self.assertEqual(upd[8],"cloud")
            updated = handler("Guardar caption")(*args,img.name,upd[9],"cloud, forest",None,"",".")
            self.assertEqual(updated[8],"cloud, forest")
            applied = handler("Aplicar preset Ilustración")("3D",100,{".":100},"Nube","Anima-1.0-Base")
            at = list(app.setting_fields).index
            self.assertEqual(applied[at("resolution")],640)
            applied = handler("Aplicar preset Ilustración")("3D",100,{".":100},"Nube","NoobAI-XL-1.1")
            self.assertEqual([applied[at(key)] for key in ("resolution","unet_lr")],[1024,1e-4])
            values = [c.value for c in app.setting_fields.values()]
            msg, log = handler("Validar sin GPU")("Nube","Nube","","",False,updated[9],updated[8],"America/Bogota",*values)
            self.assertIn("correcta",msg)
            self.assertIn("plan.json",log)
            self.assertEqual(len(list((root/"Loras/Nube/config").glob("*/dataset.toml"))),1)

    def test_draft_survives_navigation_and_buttons_follow_state(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            app = ui.build(root / "Loras",root / "rt")
            fns = {dep.fn.__name__: dep.fn for dep in app.fns.values() if dep.fn}
            click = {getattr(app.blocks[k],"value",None): dep.fn for dep in app.fns.values() for k,e in dep.targets if e=="click" and dep.fn}
            click["Abrir o crear proyecto"]("Nube",".txt","")
            available = fns["available"]
            state = lambda *a: [u["interactive"] for u in available(*a)]
            self.assertFalse(any(state("",{},None)))
            files = []
            for n in ("a","b"):
                img = root / f"{n}.png"
                Image.new("RGB",(64,64),n=="a" and "red" or "blue").save(img)
                files.append(str(img))
            self.assertTrue(state("Nube",{},files)[0])
            self.assertFalse(state("Nube",{},files)[-1])
            upd = click["Importar a Colab"]("Nube",".",".txt","",None,None,"",files,"",".")
            stamp, texts = upd[9], upd[11]
            self.assertTrue(state("Nube",texts,None)[-1])
            self.assertFalse(state("Nube",texts,None)[3], "nothing to undo yet")
            other = next(f for f in texts["."] if f != stamp[2])
            kept = fns["pick"]("Nube",".",other,".txt",stamp,"borrador")
            self.assertEqual(kept[3]["value"],stamp[2])
            self.assertNotIn("value",kept[1])
            moved = fns["pick"]("Nube",".",other,".txt",stamp,stamp[-1])
            self.assertEqual(moved[2][2],other)
            kept = fns["browse"]("Nube",".",".caption","",stamp,"borrador")
            self.assertEqual((kept[4]["value"],kept[-1]["value"]),(stamp[1],stamp[3]))
            self.assertNotIn("value",kept[8])

    def test_gallery_choice_updates_the_dataset_or_returns_to_the_real_state(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            app = ui.build(root / "Loras",root / "rt")
            choose = next(dep.fn for dep in app.fns.values() if dep.fn and dep.fn.__name__ == "choose")
            data = root / "Loras/Nube/dataset"
            data.mkdir(parents=True)
            for n in ("a","b"):
                Image.new("RGB",(64,64)).save(data / f"{n}.png")
            event = SimpleNamespace(include=[],exclude=[[".","a.png"]])
            out = choose("Nube",".",".txt","","a.png",None,"",{},event)
            self.assertEqual(out[2],{".":1})
            self.assertEqual([i["included"] for i in out[-1]["items"]],[False,True])
            event = SimpleNamespace(include=[[".","a.png"]],exclude=[])
            kept = choose("Nube",".",".txt","","b.png",("Nube",".","b.png",".txt",""),"borrador",{},event)
            self.assertNotIn("value",kept[8])
            self.assertEqual([i["included"] for i in kept[-1]["items"]],[False,True])
