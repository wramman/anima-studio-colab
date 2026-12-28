import json
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import recipes
import studio
import trainer
import ui
from PIL import Image


class RecipesTest(unittest.TestCase):
    def setUp(self):
        self.when = recipes.moment("America/Bogota")
        self.settings = {**trainer.defaults(), "unet_lr": 2e-5, "sample_positive_prompt": 'línea "uno"\n\\dos\x7f # tres', "seed": 7}
        self.data = recipes.record("Tinta", self.settings, "tinta_xqv", '{"a": 2}', self.when)

    def test_both_formats_return_the_same(self):
        for form in recipes.FORMATS:
            plan = recipes.read(recipes.write(self.data, form, ui.LABELS))
            self.assertEqual(plan["settings"], self.settings)
            self.assertEqual((plan["project"], plan["trigger"], plan["repeats"]), ("Tinta", "tinta_xqv", '{"a": 2}'))
            self.assertEqual((plan["wrong"], plan["absent"], plan["unknown"]), ([], [], 0))
        self.assertEqual(tomllib.loads(recipes.write(self.data, "toml"))["settings"]["unet_lr"], 2e-5)

    def test_only_settings_are_written(self):
        data = recipes.record("", {**self.settings, "token": "hf_secreto", "output_name": None}, None, None, self.when)
        self.assertNotIn("hf_secreto", json.dumps(data))
        self.assertEqual(data["settings"]["output_name"], "")

    def test_reads_the_files_of_earlier_trainings(self):
        old = {key: value for key, value in self.settings.items() if key != "speed"}
        self.assertEqual(recipes.read(json.dumps({"project": "Tinta", "settings": old}))["absent"], ["speed"])
        self.assertEqual(recipes.read(json.dumps(old))["settings"]["seed"], 7)

    def test_wrong_values_are_left_out(self):
        plan = recipes.read(json.dumps({"settings": {"seed": 3.0, "network_dim": "32", "unet_lr": -1, "optimizer": "Otro",
                                                     "flip_aug": 1, "how_many": 2.5, "resolution": True, "nuevo": 1, "noise_offset": 1e999}}))
        self.assertEqual(plan["settings"], {"seed": 3})
        self.assertEqual(set(plan["wrong"]), {"network_dim", "unet_lr", "optimizer", "flip_aug", "how_many", "resolution", "noise_offset"})
        self.assertEqual(plan["unknown"], 1)

    def test_other_files_are_rejected(self):
        for text in ("", "hola", "{", "[1]", '{"a": 1}', '{"anima_studio": 9, "settings": {"seed": 1}}', "x" * 300000, '{"settings": {"seed": "a"}}', "[" * 5000):
            with self.assertRaises(ValueError, msg=text[:40]):
                recipes.read(text)

    def test_each_training_has_one_copy_and_nothing_is_read_from_outside(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "guardadas"
            first, second = (recipes.store(folder, f"Tinta_{n}.json", self.data) for n in (1, 2))
            recipes.store(folder, second.name, {**self.data, "trigger": "nuevo"})
            self.assertEqual({row["name"] for row in recipes.saved(folder)}, {first.name, second.name})
            self.assertEqual([recipes.read(recipes.load(folder, path.name))["trigger"] for path in (first, second)], ["tinta_xqv", "nuevo"])
            self.assertEqual(len(list(folder.iterdir())), 2)
            (Path(root) / "fuera.json").write_text("{}")
            (folder / "enlace.json").symlink_to(Path(root) / "fuera.json")
            with self.assertRaises(ValueError):
                recipes.store(folder, "enlace.json", self.data)
            self.assertEqual((Path(root) / "fuera.json").read_text(), "{}")
            for name in ("../fuera.json", "enlace.json", "nada.json"):
                with self.assertRaises(ValueError):
                    recipes.load(folder, name)
            self.assertEqual(recipes.read(recipes.load(folder, first.name))["settings"], self.settings)

    def test_review_keeps_what_belongs_to_another_project(self):
        text = recipes.write({**self.data, "settings": {**self.settings, "output_name": "tinta-v2", "continue_from_lora": "output/x.safetensors"}}, "json")
        now = {**self.settings, "output_name": None, "seed": 1}
        labels = lambda value: {change["label"] for change in value["changes"]}
        other = ui.recipe_review(text, "Bosque", now, "bosque", "", lambda path: False)
        self.assertEqual(labels(other), {"Semilla", "LoRA inicial"})
        self.assertTrue(any("no está en este proyecto" in note["text"] for note in other["notes"]))
        same = ui.recipe_review(text, "Tinta", now, "", "", lambda path: True)
        self.assertEqual(labels(same), {"Semilla", "LoRA inicial", "Nombre del archivo (opcional)", "Trigger", "Repeats por carpeta"})

    def test_a_training_leaves_its_configuration_and_a_check_does_not(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            engine = studio.Engine(root / "projects", root / "runtime", drive_root=root / "drive")
            (root / "drive").mkdir()
            data = engine.project("Tinta") / "dataset"
            data.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (64, 64)).save(data / "a.png")
            (data / "a.txt").write_text("tinta")
            settings = {**studio.style("Ilustración", 1), "unet_lr": 3e-5}
            engine.start("Tinta", dict(settings), "", "tinta", True, False)
            self.assertEqual(recipes.saved(engine.recipes), [])
            ready = mock.patch.object(engine, "install_state", return_value="ready")
            with ready, mock.patch.object(studio, "worker_command", return_value=[sys.executable, "-c", "import sys; sys.stdin.read()"]):
                engine.start("Tinta", dict(settings), "", "tinta", False, False)
                engine.process.wait()
            row, = recipes.saved(engine.recipes)
            plan = recipes.read(recipes.load(engine.recipes, row["name"]))
            self.assertEqual((plan["settings"]["unet_lr"], plan["trigger"], plan["project"]), (3e-5, "tinta", "Tinta"))
            self.assertEqual(engine.recipes.parent, root / "drive")

    def test_a_stopped_training_updates_its_configuration_until_it_has_a_lora(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            engine = studio.Engine(root / "projects", root / "runtime", drive_root=root / "drive")
            (root / "drive").mkdir()
            data = engine.project("Tinta") / "dataset"
            Image.new("RGB", (64, 64)).save(data / "a.png")
            (data / "a.txt").write_text("tinta")
            waiting = [sys.executable, "-c", "import sys, time; sys.stdin.read(); time.sleep(60)"]
            def train(rate):
                """The configuration must be there while the training is still running."""
                with mock.patch.object(engine, "install_state", return_value="ready"), mock.patch.object(studio, "worker_command", return_value=waiting):
                    engine.start("Tinta", {**studio.style("Ilustración", 1), "unet_lr": rate}, "", "", False, False)
                name = engine.output.name
                read = lambda path: recipes.read(path.read_text(encoding="utf-8"))["settings"]["unet_lr"]
                found = {read(place / recipes.BESIDE) for place in (engine.output, root / "drive/Tinta/output" / name)} | {read(engine.recipes / f"{name}.json")}
                self.assertTrue(engine.active())
                engine.stop()
                engine.process.wait()
                self.assertEqual(found, {rate})
                return name
            first = train(1e-5)
            sample = engine.output / "sample"
            sample.mkdir()
            (sample / "Tinta_e000000_00_2026_42.png").write_bytes(b"initial")
            self.assertEqual(train(2e-5), first)
            self.assertEqual([row["name"] for row in recipes.saved(engine.recipes)], [first + ".json"])
            (root / "drive/Tinta/output" / first / "Tinta-epoch-1.safetensors").write_bytes(b"lora")
            self.assertEqual(train(3e-5), first + "_2")
            kept = recipes.read((root / "drive/Tinta/output" / first / recipes.BESIDE).read_text(encoding="utf-8"))
            self.assertEqual(kept["settings"]["unet_lr"], 2e-5)

    def test_progress_shows_the_last_captions(self):
        job = SimpleNamespace(active=lambda: True, stage="Generando", done=2, total=4, message="", failed=False,
                              recent=[("a.png", "1girl", True), ("<b>.png", "sin descripción.", False)])
        html = ui.auto_html(job)
        self.assertIn("2 de 4", html)
        self.assertLess(html.index("&lt;b&gt;.png"), html.index("a.png</b> 1girl"))
        job.active, job.message = (lambda: False), "Captions generados y guardados: 2."
        self.assertIn("auto done", ui.auto_html(job))

    def test_the_bar_moves_with_the_captions(self):
        texts = {".": {f"{n}.png": "tinta, mar" if n < 6 else "" for n in range(9)}, "b": {"x.png": "mar"}}
        still = ui.coverage_html(texts, "tinta")
        for piece in ('flex:6"', "6 listas", 'flex:3"', "3 sin caption", 'flex:1"', "1 sin trigger", "De 10 imágenes"):
            self.assertIn(piece, still)
        self.assertNotIn("nueva", still)
        moving = ui.coverage_html(texts, "tinta", {(".", "7.png"), ("b", "x.png"), (".", "0.png")})
        for piece in ("5 listas", "3 nuevas", "2 sin caption"):
            self.assertIn(piece, moving)
        self.assertNotIn("sin trigger", moving)
        self.assertIn("10 imágenes listas", ui.coverage_html({".": {f"{n}.png": "a" for n in range(10)}}, ""))
        self.assertIn("1 imagen lista", ui.coverage_html({".": {"a.png": "a"}}, ""))
        self.assertIn("Sin imágenes", ui.coverage_html({".": {}}, ""))


if __name__ == "__main__":
    unittest.main()
