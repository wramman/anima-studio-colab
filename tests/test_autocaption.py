"""Automatic captions with a stand-in model: no downloads, no GPU."""
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import autocaption
import captioner
import dataset
import studio
import ui

FAKE = r'''
import json, sys, time
request = json.load(sys.stdin)
print("aviso normal", flush=True)
for i, path in enumerate(request["images"]):
    if "roto" in path:
        print("@@" + json.dumps({"index": i, "error": "x"}), flush=True)
    else:
        print("@@" + json.dumps({"index": i, "text": "1girl, hat"}), flush=True)
    time.sleep(request.get("pause", 0))
if request.get("crash"):
    print("CUDA out of memory", flush=True); sys.exit(3)
'''


class CaptionerTests(unittest.TestCase):
    def test_tags_are_ordered_filtered_and_without_ratings(self):
        labels = [("general", 9), ("long hair", 0), ("1girl", 0), ("princess peach", 4), ("meme", 0), ("daisy", 4), ("hat", 0)]
        scores = [.99, .9, .8, .95, .7, .6, .2]
        self.assertEqual(captioner.pick_tags(scores, labels, .35, [" Meme"]), "1girl, princess peach, long hair")

    def test_text_cleanup_names_and_transparency(self):
        self.assertEqual(captioner.clean_sentence("</s><s>The image shows a cat on a bed.</s>"), "A cat on a bed.")
        self.assertEqual((captioner.tag_name("blue_eyes"), captioner.tag_name("^_^")), ("blue eyes", "^_^"))
        self.assertEqual(captioner.flatten(Image.new("RGBA", (4, 4), (0, 0, 0, 0))).getpixel((0, 0)), (255, 255, 255))
        self.assertEqual(captioner.square(Image.new("RGB", (10, 4))).size, (10, 10))

    def test_merge(self):
        self.assertEqual(autocaption.merge("old, hat", "1girl, hat", "tinta", False), "tinta, 1girl, hat")
        self.assertEqual(autocaption.merge("tinta, old, hat", "1girl, hat", "tinta", True), "tinta, old, hat, 1girl")
        self.assertEqual(autocaption.merge("", "A cat.", "", True), "A cat.")


@unittest.skipUnless(os.name == "posix", "Colab")
class AutoCaptionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "rt").mkdir()
        self.engine = studio.Engine(self.root / "Loras", self.root / "rt")
        self.project = self.engine.project("Nube")
        for name in ("a", "b", "roto"):
            Image.new("RGB", (16, 16)).save(self.project / "dataset" / f"{name}.png")
        (self.project / "dataset" / "b.txt").write_text("old", encoding="utf-8")
        fake = self.root / "home"
        fake.mkdir()
        (fake / "captioner.py").write_text(FAKE, encoding="utf-8")
        import sys
        for target, value in (("HOME", fake),):
            patcher = patch.object(autocaption, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(autocaption.AutoCaption, "_prepare", lambda job, log: sys.executable)
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_job(self, **options):
        texts = dataset.read_captions(self.project, ".txt")["."]
        changes = [dict(folder=".", image=name, before=text) for name, text in texts.items()]
        self.engine.describe("Nube", ".txt", changes, options, "tinta", False)
        return self.engine.captions

    def texts(self):
        return dataset.read_captions(self.project, ".txt")["."]

    def test_batch_is_saved_reported_and_reversible(self):
        job = self.run_job()
        with self.assertRaisesRegex(ValueError, "generando captions"):
            self.engine.idle()
        job.thread.join(10)
        self.engine.idle()
        self.assertEqual(self.texts(), {"a.png": "tinta, 1girl, hat", "b.png": "tinta, 1girl, hat", "roto.png": ""})
        self.assertIn("guardados: 2", job.message)
        status, log = self.engine.monitor()
        self.assertEqual(status, "Captions terminados")
        self.assertIn("[1/3] a.png: tinta, 1girl, hat", log)
        self.assertIn("roto.png: sin descripción", log)
        self.assertIn("roto.png", job.message)
        self.assertFalse(job.failed)
        self.assertEqual(dataset.undo_bulk(self.project), (2, 0))
        self.assertEqual(self.texts()["b.png"], "old")

    def test_error_and_stop_keep_finished_captions(self):
        job = self.run_job(crash=True)
        job.thread.join(10)
        self.assertTrue(job.failed)
        self.assertIn("CUDA out of memory", job.message)
        self.assertEqual(self.texts()["a.png"], "tinta, 1girl, hat")
        dataset.undo_bulk(self.project)
        job = self.run_job(pause=30)
        for _ in range(100):
            if job.done:
                break
            time.sleep(.05)
        job.cancel()
        job.thread.join(10)
        self.assertFalse(job.active())
        self.assertIn("Detenido", job.message)
        self.assertEqual((self.texts()["a.png"], self.texts()["b.png"]), ("tinta, 1girl, hat", "old"))

    def test_an_edited_caption_does_not_discard_the_rest(self):
        self.engine.describe("Nube", ".txt", [dict(folder=".", image="a.png", before=""), dict(folder=".", image="b.png", before="outdated")],
                             {}, "", False)
        job = self.engine.captions
        job.thread.join(10)
        self.assertEqual((self.texts()["a.png"], self.texts()["b.png"]), ("1girl, hat", "old"))
        self.assertIn("mientras tanto: 1.", job.message)
        self.assertFalse(job.failed)

    def test_the_message_says_where_the_captions_are(self):
        drive = self.root / "MyDrive" / "Loras"
        (drive / "Mar" / "dataset").mkdir(parents=True)
        Image.new("RGB", (16, 16)).save(drive / "Mar" / "dataset" / "m.png")
        self.engine = studio.Engine(self.root / "otros", self.root / "rt", drive_root=drive)
        def message(name):
            project = self.engine.project(name)
            if name == "Cielo":
                Image.new("RGB", (16, 16)).save(project / "dataset" / "m.png")
            self.engine.describe(name, ".txt", [dict(folder=".", image="m.png", before="")], {}, "", False)
            self.engine.captions.thread.join(10)
            return self.engine.captions.message
        with patch.object(studio.Keeper, "_wake"):
            self.assertIn("También están en Drive", message("Mar"))
            self.assertIn("Solo están en el disco de Colab", message("Cielo"))
        self.assertEqual((drive / "Mar" / "dataset" / "m.txt").read_text(encoding="utf-8"), "1girl, hat")
        self.assertFalse((drive / "Cielo").exists())

    def test_a_page_that_did_not_follow_the_run_reads_again(self):
        app = ui.build(self.root / "Loras", self.root / "rt", drive_root=self.root / "MyDrive" / "Loras")
        fns = {dep.fn.__name__: dep.fn for dep in app.fns.values() if dep.fn}
        engine = fns["catch_up"].__closure__[[*fns["catch_up"].__code__.co_freevars].index("engine")].cell_contents
        page = ["Nube", ".", ".txt", "", "a.png", None, ""]
        self.assertTrue(all(value == ui.gr.skip() for value in fns["catch_up"](*page, 0)))
        stale = {".": {"a.png": "", "b.png": "old", "roto.png": ""}}
        options = [stale, "vacias", False, "etiquetas", "reemplazar", False, .35, "", "detallado"]
        *_, last = fns["run_auto"](*page, *options)
        self.assertEqual(last[-1], engine.captions.runs)
        fresh = fns["catch_up"](*page, 0)
        self.assertEqual((fresh[11]["."]["a.png"], fresh[-1]), ("1girl, hat", 1))
        self.assertTrue(all(value == ui.gr.skip() for value in fns["catch_up"](*page, 1)))
        *_, last = fns["run_auto"](*page, *options)  # The page still believes that a.png has no caption.
        self.assertFalse(any("a.png" in name for name, *_ in engine.captions.recent))

    def test_ui_groups(self):
        texts = {".": {"a.png": "", "b.png": "x"}, "extra": {"c.png": ""}}
        self.assertEqual(ui.auto_targets(texts, ".", "vacias", None, True), [(".", "a.png"), ("extra", "c.png")])
        self.assertEqual(ui.auto_targets(texts, ".", "abierta", "b.png", False), [(".", "b.png")])
        self.assertEqual(ui.auto_targets(texts, ".", "abierta", None, False), [])




if __name__ == "__main__":
    unittest.main()
