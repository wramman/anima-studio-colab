import tempfile
import unittest
from pathlib import Path

from PIL import Image

import dataset


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "Loras"
        self.project = dataset.project_path(self.root, "style-one")
        self.folder = self.project / "dataset"

    def tearDown(self):
        self.temp.cleanup()

    def make_image(self, path, color=(20, 80, 120)):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (12, 8), color).save(path, format="PNG")

    def test_project_layout_and_folder_listing(self):
        self.assertTrue(self.folder.is_dir())
        self.assertEqual(dataset.folders(self.project), ["."])
        dataset.create_folder(self.project, "portraits")
        self.assertEqual(dataset.folders(self.project), [".", "portraits"])

    def test_upload_rejects_traversal_and_duplicate_stems(self):
        outside = Path(self.temp.name) / "outside.png"
        self.make_image(outside)
        with self.assertRaises(ValueError):
            dataset.upload(self.project, "../escape", [str(outside)], ".txt")
        first, second = Path(self.temp.name) / "one" / "same.png", Path(self.temp.name) / "two" / "same.jpg"
        self.make_image(first)
        second.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (5, 5)).save(second, format="JPEG")
        with self.assertRaises(ValueError):
            dataset.upload(self.project, ".", [str(first), str(second)], ".txt")
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_upload_caption_edit_and_preview(self):
        source = Path(self.temp.name) / "sample.png"
        self.make_image(source)
        dataset.upload(self.project, ".", [str(source)], ".txt")
        self.assertEqual(dataset.images(self.project, "."), ["sample.png"])
        self.assertEqual(dataset.read_caption(self.project, ".", "sample.png", ".txt"), "")
        dataset.save_caption(self.project, ".", "sample.png", ".txt", "blue portrait")
        self.assertEqual(dataset.read_caption(self.project, ".", "sample.png", ".txt"), "blue portrait")
        self.assertEqual(dataset.preview(self.project, ".", "sample.png").size, (12, 8))
        self.assertTrue(list((self.project / ".caption_backups").glob("*.txt")))

    def test_move_archive_and_report_counts(self):
        source = Path(self.temp.name) / "portrait.png"
        self.make_image(source)
        dataset.upload(self.project, ".", [str(source)], ".txt")
        dataset.save_caption(self.project, ".", "portrait.png", ".txt", "portrait")
        (self.folder / "portrait.caption").write_text("alternate sidecar", encoding="utf-8")
        dataset.create_folder(self.project, "archive-candidate")
        dataset.move_pair(self.project, ".", "portrait.png", "archive-candidate")
        self.assertEqual(dataset.images(self.project, "archive-candidate"), ["portrait.png"])
        self.assertTrue((self.folder / "archive-candidate" / "portrait.caption").is_file())
        report = dataset.count_report(self.project, ".txt", "portrait")
        self.assertEqual(report["counts"], {".": 0, "archive-candidate": 1})
        self.assertEqual((report["total"], report["missing"], report["without_trigger"]), (1, 0, 0))
        dataset.archive_pair(self.project, "archive-candidate", "portrait.png")
        self.assertEqual(dataset.images(self.project, "archive-candidate"), [])
        self.assertTrue(any((self.project / ".archive").rglob("portrait.png")))

    def bulk_project(self):
        texts = {"a.png": "", "b.png": "1girl, Tinta, smile", "c.png": "A quiet lake."}
        for name, text in texts.items():
            self.make_image(self.folder / name)
            (self.folder / name).with_suffix(".txt").write_text(text, encoding="utf-8")
        dataset.create_folder(self.project, "extra")
        self.make_image(self.folder / "extra" / "d.png")
        return dataset.read_captions(self.project, ".txt")

    def test_compose_caption_modes_do_not_repeat_tags(self):
        compose = dataset.compose_caption
        self.assertEqual(compose("", "tinta\nink lines,", "inicio"), "tinta, ink lines")
        self.assertEqual(compose("1girl, Tinta, smile", "tinta", "inicio"), "tinta, 1girl, smile")
        self.assertEqual(compose("1girl, smile", "Smile, hat", "final"), "1girl, smile, hat")
        self.assertEqual(compose("A quiet lake.", "Ink style.", "inicio"), "Ink style. A quiet lake.")
        self.assertEqual(compose("1girl, hat, smile", "hat", "quitar"), "1girl, smile")
        self.assertEqual(compose("1girl", "a, b", "reemplazar"), "a, b")
        for mode in ("inicio", "final", "reemplazar", "quitar"):
            once = compose("1girl, x, smile", "smile, new", mode)
            self.assertEqual(compose(once, "smile, new", mode), once)

    def test_bulk_groups(self):
        texts = self.bulk_project()
        pick = lambda *a, **k: [name for _, name in dataset.bulk_targets(texts, ".", *a, **k)]
        self.assertEqual(pick("todas", ""), ["a.png", "b.png", "c.png"])
        self.assertEqual(pick("todas", "", every_folder=True), ["a.png", "b.png", "c.png", "d.png"])
        self.assertEqual(pick("vacias", ""), ["a.png"])
        self.assertEqual(pick("sin_trigger", "tinta"), ["a.png", "c.png"])
        self.assertEqual(pick("todas", "", "B.p"), ["b.png"])
        self.assertEqual(pick("seleccion", "", picks=["c.png", "../x"]), ["c.png"])
        with self.assertRaises(ValueError):
            pick("sin_trigger", "")

    def test_bulk_apply_and_undo_keep_later_edits(self):
        texts = self.bulk_project()
        targets = dataset.bulk_targets(texts, ".", "todas", "", every_folder=True)
        self.assertEqual(dataset.apply_bulk(self.project, ".txt", dataset.plan_bulk(texts, targets, "tinta", "inicio")), 4)
        now = dataset.read_captions(self.project, ".txt")
        self.assertEqual(now["."]["b.png"], "tinta, 1girl, smile")
        self.assertEqual(now["extra"]["d.png"], "tinta")
        self.assertEqual(dataset.plan_bulk(now, targets, "tinta", "inicio"), [])
        dataset.save_caption(self.project, ".", "c.png", ".txt", "edited later")
        self.assertEqual(dataset.undo_bulk(self.project), (3, 1))
        after = dataset.read_captions(self.project, ".txt")
        self.assertEqual(after["."], {**texts["."], "c.png": "edited later"})
        with self.assertRaises(ValueError):
            dataset.undo_bulk(self.project)

    def test_bulk_lines_and_stale_captions(self):
        texts = self.bulk_project()
        targets = dataset.bulk_targets(texts, ".", "todas", "")
        with self.assertRaisesRegex(ValueError, "2 líneas para 3"):
            dataset.plan_bulk(texts, targets, "uno\ndos", "lineas")
        changes = dataset.plan_bulk(texts, targets, "uno, x\n\ndos\ntres", "lineas")
        self.assertEqual([c["after"] for c in changes], ["uno, x", "dos", "tres"])
        dataset.save_caption(self.project, ".", "a.png", ".txt", "other session")
        with self.assertRaisesRegex(ValueError, "cambiaron en el proyecto"):
            dataset.apply_bulk(self.project, ".txt", changes)
        self.assertEqual(dataset.read_caption(self.project, ".", "b.png", ".txt"), "1girl, Tinta, smile")

    def test_excluding_keeps_the_files_and_hides_them_from_training(self):
        self.bulk_project()
        self.assertEqual(dataset.set_included(self.project, [(".", "a.png"), ("extra", "d.png")], False), [])
        self.assertNotIn("a.png", dataset.images(self.project, "."))
        self.assertEqual(dataset.count_report(self.project, ".txt", "")["counts"], {".": 2, "extra": 0})
        outside = [(i["folder"], i["name"]) for i in dataset.gallery(self.project) if not i["included"]]
        self.assertEqual(outside, [(".", "a.png"), ("extra", "d.png")])
        self.assertTrue((self.project / "excluidas" / "a.txt").is_file())
        self.assertTrue(dataset.locate(self.project, "extra", "d.png").is_file())
        (self.project / "dataset" / "a.jpg").write_bytes(b"x")  # The same base name was imported meanwhile.
        problems = dataset.set_included(self.project, [(".", "a.png"), ("extra", "d.png")], True)
        self.assertEqual(len(problems), 1)
        self.assertIn("a.png", problems[0])
        self.assertEqual(dataset.images(self.project, "extra"), ["d.png"])
        with self.assertRaises(ValueError):
            dataset.locate(self.project, "..", "a.png")
        with self.assertRaises(ValueError):
            dataset.locate(self.project, ".", "../secret.png")


if __name__ == "__main__":
    unittest.main()
