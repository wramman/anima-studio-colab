import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image

import dataset
import planning
import trainer
import studio


class StudioTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.project = dataset.project_path(self.root, "Bosque 04")
        for name in ("primero", "segundo"):
            path = self.project / "dataset" / (name + ".png")
            Image.new("RGB", (16, 20)).save(path)
            path.with_suffix(".txt").write_text("glass jar, tree", encoding="utf-8")

    def test_each_preset_reaches_cached_dit_only_trainer(self):
        for name in planning.presets():
            cfg = studio.style(name, 100)
            folders, estimate = studio.schedule({".": 100}, cfg, "")
            argv, _ = trainer.prepare(self.project, self.project / "config" / name, cfg, studio.subsets(self.project, folders), self.root, dry_run=True)
            self.assertIn("--network_train_unet_only", argv)
            self.assertIn("--cache_text_encoder_outputs", argv)
            self.assertEqual(estimate["total"], 100 * cfg["num_repeats"] * cfg["how_many"])
            self.assertEqual(argv[argv.index("--mixed_precision") + 1], "fp16")
            flags = [a for a in argv if a.startswith("--")]
            self.assertEqual(len(flags), len(set(flags)))

    def test_weighted_folders_and_step_limit(self):
        cfg = studio.style("Pintura", 100)
        cfg.update(num_repeats=2, train_batch_size=3, gradient_accumulation_steps=2, how_many=15)
        folders, estimate = studio.schedule({".": 50, "b": 25}, cfg, '{"b":4}')
        self.assertEqual(folders["b"], (25, 4))
        self.assertEqual(estimate["total"], 510)
        cfg.update(preferred_unit="Steps", how_many=43)
        self.assertEqual(studio.schedule({".": 70}, cfg, "")[1]["total"], 43)
        with self.assertRaises(ValueError):
            studio.schedule({".": 70}, cfg, '{"unlisted":1}')

    def test_dry_run_does_not_start_a_process(self):
        engine = studio.Engine(self.root, self.root)
        with patch("subprocess.Popen") as spawn:
            run = engine.start("Bosque 04", studio.style("Anime", 50), "", "", True, False)
            self.assertTrue((run / "dataset.toml").exists())
            spawn.assert_not_called()
            self.assertFalse(engine.active())

    def test_log_and_result_are_bound_to_the_launched_process(self):
        engine = studio.Engine(self.root, self.root)
        for code in (0, 7):
            command = [sys.executable, "-u", "-c", f"print('step 1/2');raise SystemExit({code})"]
            with patch("studio.worker_command", return_value=command):
                engine.start("Bosque 04", studio.style("Anime", 50), "", "", False, False)
                engine.process.wait(timeout=8)
            self.assertIn("step 1/2", engine.monitor()[1])
            self.assertFalse(engine.active())
            self.assertIn("Sin archivo" if code == 0 else "Error", engine.monitor()[0])

    def test_training_waits_for_the_background_install(self):
        engine = studio.Engine(self.root, self.root)
        state = self.root / "install.state"
        for value, message in (("installing", "instalando"), ("failed", "falló")):
            state.write_text(value)
            with self.assertRaisesRegex(ValueError, message):
                engine.start("Bosque 04", studio.style("Anime", 50), "", "", False, False)
        state.write_text("installing")
        self.assertIn("Instalando", engine.monitor()[0])
        engine.start("Bosque 04", studio.style("Anime", 50), "", "", True, False)
        self.assertIn("correcta", engine.monitor()[0])

    def test_caption_and_project_safety(self):
        engine = studio.Engine(self.root, self.root)
        with self.assertRaises(ValueError):
            engine.start("../oops", studio.style("3D", 52), "", "", True, False)
        (self.project/"dataset"/"primero.txt").write_text("", encoding="utf-8")
        with self.assertRaises(ValueError):
            engine.start("Bosque 04", studio.style("3D", 52), "", "", False, False)

    def test_ui_covers_training_settings(self):
        from ui import build
        demo = build(self.root, self.root)
        self.assertEqual(set(demo.setting_fields), set(trainer.defaults()))
        self.assertNotIn("discord", str(demo.config).lower())

    def test_file_name_is_offered_again_and_progress_bars_use_one_line(self):
        engine = studio.Engine(self.root, self.root)
        self.assertEqual(engine.last_file_name("Bosque 04"), "")
        engine.start("Bosque 04", {**studio.style("Anime", 50), "output_name": "tinta"}, "", "", True, False)
        self.assertEqual(engine.last_file_name("Bosque 04"), "tinta")
        self.assertIn("tinta-epoch-", engine.monitor()[1])
        log = self.root / "x.log"
        log.write_bytes(b"inicio\n10%\r50%\r100%\nfin\r\n")
        self.assertEqual(studio.tail(log), "inicio\n100%\nfin")
