"""Drive imports and completed epoch exports are isolated from local run data."""
import tempfile
import types
import unittest
from unittest.mock import patch
import sys
import os
from pathlib import Path

import studio
import run_trainer


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.local = self.base / "projects"
        self.drive = self.base / "drive"
        self.remote = self.drive / "Bosque 04"
        self.runtime = self.base / "runtime"
        self.runtime.mkdir()

    def test_imports_dataset_sidecars_and_presets_once_without_overwriting_local_edits(self):
        (self.remote / "dataset" / "portraits").mkdir(parents=True)
        (self.remote / "dataset" / "portraits" / "face.png").write_bytes(b"remote image")
        (self.remote / "dataset" / "portraits" / "face.txt").write_text("remote caption", encoding="utf-8")
        (self.remote / "dataset" / "portraits" / "face.caption").write_text("sidecar", encoding="utf-8")
        (self.remote / "presets").mkdir()
        (self.remote / "presets" / "custom.json").write_text('{"x":1}', encoding="utf-8")
        (self.remote / "excluidas").mkdir()
        (self.remote / "excluidas" / "out.png").write_bytes(b"not for training")
        engine = studio.Engine(self.local, self.runtime, drive_root=self.drive)
        project = engine.project("Bosque 04")
        self.assertTrue((project / "excluidas" / "out.png").is_file())
        edited = project / "dataset" / "portraits" / "face.txt"
        edited.write_text("local edit", encoding="utf-8")
        (self.remote / "dataset" / "portraits" / "new.txt").write_text("later change", encoding="utf-8")
        engine.project("Bosque 04")
        self.assertEqual(edited.read_text(encoding="utf-8"), "local edit")
        self.assertFalse((project / "dataset" / "portraits" / "new.txt").exists())
        self.assertEqual((project / "dataset" / "portraits" / "face.caption").read_text(encoding="utf-8"), "sidecar")
        self.assertEqual((project / "presets" / "custom.json").read_text(encoding="utf-8"), '{"x":1}')
        self.assertFalse((self.remote / "config").exists())

    def test_reopening_after_a_restart_respects_the_gallery(self):
        (self.remote / "dataset").mkdir(parents=True)
        (self.remote / "excluidas").mkdir()
        for name in ("dataset/a.png", "dataset/a.txt", "dataset/b.png", "excluidas/c.png"):
            (self.remote / name).write_bytes(b"x")
        project = studio.Engine(self.local, self.runtime, drive_root=self.drive).project("Bosque 04")
        studio.dataset.set_included(project, [(".", "a.png")], False)
        studio.dataset.set_included(project, [(".", "c.png")], True)
        studio.Engine(self.local, self.runtime, drive_root=self.drive).project("Bosque 04")
        self.assertEqual([(i["name"], i["included"]) for i in studio.dataset.gallery(project)],
                         [("a.png", False), ("b.png", True), ("c.png", True)])
        self.assertFalse((project / "dataset" / "a.txt").exists())

    def test_epoch_folder_has_project_model_and_date(self):
        name = lambda **settings: studio.trainer.model_acronym(settings)
        self.assertEqual(name(training_model="Anima-1.0-Base"), "ANI1B")
        self.assertEqual(name(training_model="Anima-Preview-3"), "ANIP3")
        self.assertEqual([name(training_model=m) for m in ("SDXL-1.0-Base", "Illustrious-XL-1.0", "NoobAI-XL-1.1", "NoobAI-XL-Vpred-1.0")],
                         ["SDX1B", "ILLX1", "NOOX11", "NOOXV1"])
        self.assertEqual(name(use_optional_custom_training_model=True,
                              optional_custom_training_model="models/nova_anima-v2.5.safetensors"), "NOVAV25")
        settings, places = {"training_model": "Anima-1.0-Base"}, [self.local, self.drive]
        folder = lambda: studio.output_folder("Bosque 04", settings, "23-12-2026", places)
        first = folder()
        self.assertEqual(first, "Bosque 04_ANI1B_23-12-2026")
        (self.local / first).mkdir(parents=True)
        self.assertEqual(folder(), first)  # A validation leaves it empty.
        (self.drive / first).mkdir(parents=True)
        (self.drive / first / "a.safetensors").write_bytes(b"x")
        self.assertEqual(folder(), first + "_2")
        self.assertRegex(studio.today("America/Bogota"), r"^\d\d-\d\d-\d{4}$")
        self.assertRegex(studio.today("no/existe"), r"^\d\d-\d\d-\d{4}$")

    def test_local_engine_does_not_create_drive_state(self):
        engine = studio.Engine(self.local, self.runtime)
        engine.project("Local")
        self.assertFalse(self.drive.exists())

    def test_selected_drive_model_is_copied_only_when_requested(self):
        source = self.remote / "output" / "run-a" / "Bosque 04-epoch-2.safetensors"
        source.parent.mkdir(parents=True)
        source.write_bytes(b"selected checkpoint")
        (self.remote / "output" / "run-a" / "Bosque 04-epoch-1.safetensors").write_bytes(b"unselected")
        engine = studio.Engine(self.local, self.runtime, drive_root=self.drive)
        project = engine.project("Bosque 04")
        engine._import_selected_drive_files(project, {"continue_from_lora": "output/run-a/Bosque 04-epoch-2.safetensors"})
        self.assertEqual((project / "output" / "run-a" / "Bosque 04-epoch-2.safetensors").read_bytes(), b"selected checkpoint")
        self.assertFalse((project / "output" / "run-a" / "Bosque 04-epoch-1.safetensors").exists())

    def test_epoch_hook_exports_only_completed_matching_epoch_artifacts(self):
        output = self.local / "Bosque 04" / "output" / "run-a"
        sample = output / "sample"
        sample.mkdir(parents=True)
        (output / "Bosque 04-epoch-1.safetensors").write_bytes(b"checkpoint")
        (output / "Bosque 04-epoch-0.safetensors").write_bytes(b"not an epoch")
        (output / "Bosque 04.safetensors").write_bytes(b"step-limited final")
        (output / "Other-epoch-1.safetensors").write_bytes(b"other project")
        (sample / "Bosque 04_e000001_00_20261222010203_42.png").write_bytes(b"epoch sample")
        (sample / "Bosque 04_e000000_00_20261222010203_42.png").write_bytes(b"initial sample")
        (sample / "Other_e000001_00_20261222010203_42.png").write_bytes(b"other project")

        run_trainer.export_completed_epoch(output, self.drive / "Bosque 04" / "output" / "run-a", "Bosque 04", 1)

        dest = self.drive / "Bosque 04" / "output" / "run-a"
        self.assertEqual((dest / "Bosque 04-epoch-1.safetensors").read_bytes(), b"checkpoint")
        self.assertEqual((dest / "sample" / "Bosque 04_e000001_00_20261222010203_42.png").read_bytes(), b"epoch sample")
        self.assertEqual(sorted(str(p.relative_to(dest)).replace("\\", "/") for p in dest.rglob("*") if p.is_file()),
                         ["Bosque 04-epoch-1.safetensors", "sample/Bosque 04_e000001_00_20261222010203_42.png"])

    def test_export_skips_epoch_without_checkpoint_or_samples(self):
        output = self.local / "Bosque 04" / "output" / "run-a"
        output.mkdir(parents=True)
        run_trainer.export_completed_epoch(output, self.drive / "Bosque 04" / "output" / "run-a", "Bosque 04", 1)
        self.assertFalse(self.drive.exists())

    def test_final_checkpoint_only_after_success(self):
        output = self.local / "out"
        output.mkdir(parents=True)
        final = output / "Bosque 04-epoch-2.safetensors"
        def fork(*args, **kwargs):
            final.write_bytes(b"unfinished" if fail else b"complete")
            (output / "Bosque 04-step-100.safetensors").write_bytes(b"steps")
            if fail:
                raise KeyboardInterrupt
        library = types.ModuleType("library")
        library.train_util = types.ModuleType("library.train_util")
        library.anima_train_utils = types.ModuleType("library.anima_train_utils")
        library.anima_train_utils.sample_images = lambda *args: None
        library.anima_train_utils.save_anima_model_on_epoch_end_or_stepwise = lambda *args: None
        modules = {"library": library, "library.train_util": library.train_util,
                   "library.anima_train_utils": library.anima_train_utils}
        for fail in (True, False):
            argv = ["run_trainer.py", "fake.py", "--output_dir", str(output), "--output_name", "Bosque 04",
                    "--max_train_epochs", "2"]
            with patch.dict(sys.modules, modules), patch.dict(os.environ, {"ANIMA_EPOCH_EXPORT_DIR": str(self.drive)}), \
                    patch.object(sys, "argv", argv), patch.object(sys, "path", sys.path.copy()), \
                    patch("run_trainer.runpy.run_path", side_effect=fork):
                if fail:
                    with self.assertRaises(KeyboardInterrupt):
                        run_trainer.main()
                    self.assertFalse(self.drive.exists())
                else:
                    run_trainer.main()
                    self.assertEqual(list(self.drive.iterdir()), [self.drive / final.name])
                    self.assertEqual((self.drive / final.name).read_bytes(), b"complete")

    def test_native_epoch_and_sample_hooks_export_after_completion(self):
        output = self.local / "Bosque 04" / "output" / "run-a"
        (output / "sample").mkdir(parents=True)
        destination = self.drive / "Bosque 04" / "output" / "run-a"
        train_args = types.SimpleNamespace(output_dir=str(output), output_name="Bosque 04", save_last_n_epochs=None)
        accelerator = types.SimpleNamespace(is_main_process=True)

        def save(args, on_epoch_end, accelerator, save_dtype, epoch, num_train_epochs, global_step, dit):
            (Path(args.output_dir) / f"{args.output_name}-epoch-{epoch}.safetensors").write_bytes(b"saved")

        def sample(accelerator, args, epoch, steps, dit, vae, tokenize_strategy, text_encoding_strategy,
                   sample_prompts_te_outputs=None, prompt_replacement=None):
            (Path(args.output_dir) / "sample" / f"{args.output_name}_e{epoch:06d}_00_date.png").write_bytes(b"sample")

        hooks = types.SimpleNamespace(sample_images=sample)
        run_trainer.install_epoch_exports(hooks, destination, [])
        save(train_args, True, accelerator, None, 1, 1, 1, None)
        hooks.sample_images(accelerator, train_args, 1, 1, None, None, None, None)
        self.assertEqual((destination / "Bosque 04-epoch-1.safetensors").read_bytes(), b"saved")
        self.assertEqual((destination / "sample" / "Bosque 04_e000001_00_date.png").read_bytes(), b"sample")

    def train(self, name, *options, epochs=6, every=1, unlink=None):
        """A whole training whose fork saves and samples as the real one: the last LoRA comes after the last sample."""
        output, destination = self.local / name, self.drive / name
        (output / "sample").mkdir(parents=True)
        library = types.ModuleType("library")
        library.train_util, library.anima_train_utils = types.ModuleType("library.train_util"), types.ModuleType("library.anima_train_utils")
        library.anima_train_utils.sample_images = lambda accelerator, args, epoch, *rest: (
            output / "sample" / f"Bosque_e{epoch:06d}_00.png").write_bytes(b"sample")
        limit = int(options[1]) if options else None
        args = types.SimpleNamespace(output_dir=str(output), output_name="Bosque", save_last_n_epochs=limit)
        def fork(*_, **__):
            for epoch in range(1, epochs + 1):
                if epoch < epochs and not epoch % every:
                    (output / f"Bosque-epoch-{epoch}.safetensors").write_bytes(b"lora")
                library.anima_train_utils.sample_images(types.SimpleNamespace(is_main_process=True), args, epoch)
            (output / f"Bosque-epoch-{epochs}.safetensors").write_bytes(b"last")
        argv = ["run_trainer.py", "anima.py", "--output_dir", str(output), "--output_name", "Bosque", "--max_train_epochs", str(epochs), *options]
        modules = {"library": library, "library.train_util": library.train_util, "library.anima_train_utils": library.anima_train_utils}
        with patch.dict(sys.modules, modules), patch.dict(os.environ, {"ANIMA_EPOCH_EXPORT_DIR": str(destination)}), \
                patch.object(sys, "argv", argv), patch.object(sys, "path", sys.path.copy()), \
                patch("run_trainer.runpy.run_path", side_effect=fork), patch.object(Path, "unlink", unlink or Path.unlink):
            run_trainer.main()
        kept = lambda folder: sorted(int(p.stem.rsplit("-", 1)[1]) for p in folder.glob("Bosque-epoch-*.safetensors"))
        return kept(destination), kept(output), len(list((destination / "sample").iterdir()))

    def test_only_the_last_epochs_stay_in_drive(self):
        other = self.drive / "a" / "Otro-epoch-1.safetensors"
        other.parent.mkdir(parents=True)
        other.write_bytes(b"other")
        self.assertEqual(self.train("a", "--save_last_n_epochs", "3"), ([4, 5, 6], [4, 5, 6], 6))
        self.assertTrue(other.is_file())
        self.assertEqual(self.train("b", "--save_last_n_epochs", "2", epochs=7, every=2), ([6, 7], [6, 7], 7))
        self.assertEqual(self.train("c", "--save_last_n_epochs", "1"), ([6], [6], 6))
        self.assertEqual(self.train("d", "--save_last_n_epochs", "9")[0], [1, 2, 3, 4, 5, 6])
        self.assertEqual(self.train("e")[0], [1, 2, 3, 4, 5, 6])  # 0 in the page: the option is not sent.

    def test_an_epoch_that_drive_does_not_delete_is_tried_again(self):
        original, failures = Path.unlink, [True, True]
        def unlink(path, missing_ok=False):
            if failures and self.drive in path.parents:
                failures.pop()
                raise OSError("Drive no responde")
            original(path, missing_ok=missing_ok)
        self.assertEqual(self.train("a", "--save_last_n_epochs", "2", unlink=unlink)[0], [5, 6])
        self.assertFalse(failures)


class KeeperTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.remote = self.base / "MyDrive" / "Loras" / "Bosque"
        (self.base / "MyDrive").mkdir()
        waker = patch.object(studio.Keeper, "_wake")  # Each test decides when a round happens.
        waker.start()
        self.addCleanup(waker.stop)

    def session(self, name):
        """A new machine: its local disk is empty and Drive is the same."""
        engine = studio.Engine(self.base / name / "projects", self.base / name / "runtime", drive_root=self.base / "MyDrive" / "Loras")
        return engine, engine.project("Bosque")

    def files(self, folder):
        return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file() and p.suffix != ".json"}

    def test_dataset_survives_a_new_session_only_when_asked(self):
        engine, project = self.session("one")
        (project / "dataset" / "a.png").write_bytes(b"image a")
        (project / "dataset" / "a.txt").write_text("first", encoding="utf-8")
        engine.keeper.sync(project) if engine.keeper.state(project)["on"] else None
        self.assertFalse(self.remote.exists())
        engine.keeper.set(project, True)
        engine.keeper.sync(project)
        self.assertEqual(engine.keeper.state(project), dict(available=True, on=True, captions=False, left=0, error=""))
        (project / "dataset" / "a.txt").write_text("second caption", encoding="utf-8")
        engine.keeper.sync(project)
        engine, project = self.session("two")
        self.assertTrue(engine.keeper.state(project)["on"])
        self.assertEqual((project / "dataset" / "a.txt").read_text(encoding="utf-8"), "second caption")
        engine.keeper.set(project, False)
        (project / "dataset" / "a.txt").write_text("not kept", encoding="utf-8")
        engine.keeper.sync(project)
        self.assertEqual(self.files(self.remote), {"dataset/a.png": b"image a", "dataset/a.txt": b"second caption"})
        self.assertFalse(self.session("three")[0].keeper.state(project)["on"])

    def test_what_leaves_the_dataset_is_archived_in_drive_and_does_not_come_back(self):
        (self.remote / "dataset").mkdir(parents=True)
        for name in ("a.png", "a.txt", "b.png", "note.pdf"):
            (self.remote / "dataset" / name).write_bytes(name.encode())
        engine, project = self.session("one")
        studio.dataset.set_included(project, [(".", "a.png")], False)
        (project / "dataset" / "b.png").rename(project / "dataset" / "b.jpg")
        engine.keeper.set(project, True)
        engine.keeper.sync(project)
        live = {name: data for name, data in self.files(self.remote).items() if not name.startswith(".archive")}
        self.assertEqual(live, {"excluidas/a.png": b"a.png", "excluidas/a.txt": b"a.txt", "dataset/b.jpg": b"b.png", "dataset/note.pdf": b"note.pdf"})
        self.assertEqual(sorted(p.name for p in (self.remote / ".archive").rglob("*") if p.is_file()), ["a.png", "a.txt", "b.png"])
        self.assertEqual(sorted(self.files(self.session("two")[1] / "dataset")), ["b.jpg"])

    def test_a_different_file_in_drive_is_archived_before_replacing_it(self):
        engine, project = self.session("one")
        (self.remote / "dataset").mkdir(parents=True)
        (self.remote / "dataset" / "a.txt").write_text("written elsewhere", encoding="utf-8")
        (self.remote / "dataset" / "extra.txt").write_text("unknown", encoding="utf-8")
        (project / "dataset" / "a.txt").write_text("mine", encoding="utf-8")
        engine.keeper.set(project, True)
        engine.keeper.sync(project)
        self.assertEqual((self.remote / "dataset" / "a.txt").read_text(encoding="utf-8"), "mine")
        self.assertEqual([p.read_text(encoding="utf-8") for p in (self.remote / ".archive").rglob("*.txt")], ["written elsewhere"])
        self.assertTrue((self.remote / "dataset" / "extra.txt").is_file())

    def test_captions_go_back_beside_the_images_that_were_in_drive(self):
        (self.remote / "dataset" / "caras").mkdir(parents=True)
        for name in ("a.png", "caras/b.PNG", "caras/b.txt"):
            (self.remote / "dataset" / name).write_bytes(name.encode())
        engine, project = self.session("one")
        self.assertTrue(engine.keeper.state(project)["captions"])
        for name in ("a.txt", "caras/b.txt", "local.txt"):
            (project / "dataset" / name).write_text("new " + name, encoding="utf-8")
        (project / "dataset" / "local.png").write_bytes(b"only here")
        self.assertEqual(engine.keeper.captions(project), {"dataset/local.txt"})
        live = lambda: self.files(self.remote)  # Every file: no other folder may appear.
        self.assertEqual(live(), {"dataset/a.png": b"a.png", "dataset/a.txt": b"new a.txt", "dataset/caras/b.PNG": b"caras/b.PNG",
                                  "dataset/caras/b.txt": b"new caras/b.txt"})
        (project / "dataset" / "caras" / "b.txt").write_text("third", encoding="utf-8")
        engine.keeper.captions(project)
        self.assertEqual(live()["dataset/caras/b.txt"], b"third")
        engine, project = self.session("two")  # Describing it again another day changes the same files.
        self.assertEqual((project / "dataset" / "a.txt").read_text(encoding="utf-8"), "new a.txt")
        for name in ("a.txt", "caras/b.txt"):
            (project / "dataset" / name).write_text("again", encoding="utf-8")
        engine.keeper.captions(project)
        self.assertEqual({name: data for name, data in live().items() if name.endswith(".txt")},
                         {"dataset/a.txt": b"again", "dataset/caras/b.txt": b"again"})
        for name in ("local.png", "local.txt"):
            (project / "dataset" / name).write_bytes(b"only here")
        engine.keeper.set(project, True)  # The rest goes when the whole dataset is asked for.
        engine.keeper.sync(project)
        self.assertEqual({"dataset/local.png", "dataset/local.txt"} - set(live()), set())
        self.assertFalse((self.remote / ".archive").exists())
        engine.keeper.set(project, False)
        self.assertFalse(engine.keeper.follows(project))

    def test_captions_that_fail_to_reach_drive_are_tried_again(self):
        (self.remote / "dataset").mkdir(parents=True)
        (self.remote / "dataset" / "a.png").write_bytes(b"a")
        engine, project = self.session("one")
        (project / "dataset" / "a.txt").write_text("x", encoding="utf-8")
        with patch.object(studio.shutil, "copyfile", side_effect=OSError(28, "No space left on device")):
            engine.keeper.captions(project)
        self.assertEqual(engine.keeper.state(project)["error"], "No space left on device")
        engine.keeper.captions(project)
        self.assertEqual(engine.keeper.state(project)["error"], "")
        self.assertEqual((self.remote / "dataset" / "a.txt").read_text(encoding="utf-8"), "x")

    def test_a_failure_is_told_and_tried_again(self):
        engine, project = self.session("one")
        (project / "dataset" / "a.txt").write_text("x", encoding="utf-8")
        engine.keeper.set(project, True)
        with patch.object(studio.shutil, "copyfile", side_effect=OSError(28, "No space left on device")):
            engine.keeper.sync(project)
        state = engine.keeper.state(project)
        self.assertEqual((state["left"], state["error"]), (1, "No space left on device"))
        self.assertEqual(self.files(self.remote), {})
        engine.keeper.sync(project)
        self.assertEqual(engine.keeper.state(project)["error"], "")
        (self.base / "MyDrive").rename(self.base / "gone")
        (project / "dataset" / "a.txt").write_text("xy", encoding="utf-8")
        engine.keeper.sync(project)
        self.assertIn("Drive no está conectado", engine.keeper.state(project)["error"])
        self.assertFalse((self.base / "MyDrive").exists())

    def test_without_drive_there_is_nothing_to_keep(self):
        engine = studio.Engine(self.base / "l", self.base / "r")
        project = engine.project("Local")
        self.assertFalse(engine.keeper.state(project)["available"])
        with self.assertRaises(ValueError):
            engine.keeper.set(project, True)


if __name__ == "__main__":
    unittest.main()
