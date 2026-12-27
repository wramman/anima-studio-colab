import tempfile
import unittest
import json
import struct
from pathlib import Path
from unittest.mock import patch

import trainer


class TrainerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.root = Path(self.temp.name)
        self.project = self.root / "Loras" / "style-one"
        for name in ("dataset", "output", "config", "logs", "models"):
            (self.project / name).mkdir(parents=True, exist_ok=True)
        self.runtime = self.root / "runtime"
        self.runtime.mkdir()
        self.run = self.project / "config" / "run-001"
        self.settings = trainer.defaults()
        self.settings.update({
            "resolution": 512,
            "num_repeats": 2,
            "how_many": 3,
            "network_dim": 8,
            "network_alpha": 8,
            "optimizer": "AdamW",
            "optimizer_args": "weight_decay=0.01",
            "continue_from_lora": "",
            "gradient_accumulation_steps": 1,
            "seed": 42,
            "blocks_to_swap": 0,
        })
        self.subsets = [{"image_dir": str(self.project / "dataset"), "num_repeats": 2, "count": 3}]

    def tearDown(self):
        self.temp.cleanup()

    def test_defaults_are_flat_and_include_every_original_parameter(self):
        values = trainer.defaults()
        self.assertIsInstance(values, dict)
        for key in ("resolution", "activation_tags", "sample_positive_prompt", "sample_sampler",
                    "continue_from_lora", "gradient_accumulation_steps", "seed", "blocks_to_swap"):
            self.assertIn(key, values)
        self.assertIsInstance(values["activation_tags"], int)
        for excluded in ("project_name", "folder_structure", "auto_off"):
            self.assertNotIn(excluded, values)
        self.assertIn("llm_adapter_path", values)
        for key in ("training_model", "lora_type", "cache_text_encoder_outputs", "caption_extension", "llm_adapter_lr"):
            self.assertIn(key, values)
        self.assertEqual(values["resolution"], 768)
        self.assertEqual(values["unet_lr"], 2e-5)
        self.assertEqual(values["network_dim"], 32)
        self.assertEqual(trainer.CHOICES["training_model"], ["Anima-Preview-2", "Anima-Preview-3", "Anima-1.0-Base", "SDXL-1.0-Base",
                                                              "Illustrious-XL-1.0", "NoobAI-XL-1.1", "NoobAI-XL-Vpred-1.0"])
        for _, file in trainer.MODELS.values():
            self.assertTrue(trainer._OFFICIAL_MODELS[file].endswith("/" + file))

    def test_prepare_writes_config_and_builds_shell_free_invocation(self):
        argv, cwd = trainer.prepare(self.project, self.run, self.settings, self.subsets, self.runtime, dry_run=True)
        self.assertEqual(cwd, self.runtime / "sd-scripts")
        self.assertEqual(argv[0], str(self.runtime / "venv" / "bin" / "python"))
        self.assertIn("--dataset_config", argv)
        self.assertEqual(argv[argv.index("--output_dir") + 1], str(self.project / "output" / self.run.name))
        config_path = self.run / "dataset.toml"
        self.assertTrue(config_path.is_file())
        import tomllib
        config = tomllib.loads(config_path.read_text(encoding="utf-8"))
        self.assertEqual(config["datasets"][0]["subsets"][0]["num_repeats"], 2)
        self.assertNotIn("count", config["datasets"][0]["subsets"][0])
        self.assertEqual(config["datasets"][0]["subsets"][0]["image_dir"], str(self.project / "dataset"))
        self.assertFalse(any(isinstance(item, dict) for item in argv))
        self.assertEqual(Path(argv[1]).name, "run_trainer.py")
        self.assertEqual(argv[2], str(self.runtime / "sd-scripts" / "anima_train_network.py"))
        self.assertEqual(argv[argv.index("--output_name") + 1], "style-one")
        self.assertIn("--llm_adapter_lr", argv)
        self.assertEqual(argv[argv.index("--llm_adapter_lr") + 1], "0")
        self.assertNotIn("accelerate.commands.launch", " ".join(argv))
        self.assertNotIn("--lr_warmup_ratio", argv)
        self.assertNotIn("--sample_cfg_scale", argv)

    def test_automatic_speed_is_only_for_anima_without_blocks_in_the_cpu(self):
        def has(**changes):
            argv, _ = trainer.prepare(self.project, self.run, {**self.settings, **changes}, self.subsets, self.runtime, dry_run=True)
            self.assertIn("--gradient_checkpointing", argv)
            return trainer.speedup.FLAG in argv
        self.assertTrue(has())
        self.assertFalse(has(speed="Ahorrar VRAM"))
        self.assertFalse(has(blocks_to_swap=4))
        self.assertFalse(has(training_model="SDXL-1.0-Base"))

    def test_official_weights_live_in_the_runtime_and_never_in_the_project(self):
        script = self.runtime / "sd-scripts" / "anima_train_network.py"
        python = self.runtime / "venv" / "bin" / "python"
        for path in (script, python):
            path.parent.mkdir(parents=True)
            path.touch()
        def download(name, path):
            with path.open("wb") as handle:
                handle.truncate(1_000_001)
        with patch.object(trainer, "_preflight_options"), patch.object(trainer, "_optional_extensions"), \
                patch.object(trainer, "_download_official_model", side_effect=download) as fetch:
            argv, _ = trainer.prepare(self.project, self.run, self.settings, self.subsets, self.runtime)
            self.assertEqual(fetch.call_count, 3)
            trainer.prepare(self.project, self.run, self.settings, self.subsets, self.runtime)
            self.assertEqual(fetch.call_count, 3)
        for flag in ("--pretrained_model_name_or_path", "--qwen3", "--vae"):
            self.assertEqual(Path(argv[argv.index(flag) + 1]).parent, (self.runtime / "models").resolve())
        self.assertEqual(list((self.project / "models").iterdir()), [])

    def test_checkpoints_are_named_by_project_and_epoch(self):
        """Run the wrapper on a stand-in fork that saves and deletes like train_network.py."""
        import subprocess, sys
        repo = self.root / "fork"
        (repo / "library").mkdir(parents=True)
        (repo / "library" / "__init__.py").touch()
        (repo / "library" / "train_util.py").write_text(
            "EPOCH_FILE_NAME = '{}-{:06d}'\n"
            "def get_epoch_ckpt_name(args, ext, epoch): return EPOCH_FILE_NAME.format(args.output_name, epoch) + ext\n"
            "def get_last_ckpt_name(args, ext): return args.output_name + ext\n", encoding="utf-8")
        (repo / "dataset.py").write_text("OWNER = 'fork'\n", encoding="utf-8")
        (repo / "anima_train_network.py").write_text(
            "import argparse, dataset, library.train_util as t\n"
            "p = argparse.ArgumentParser(); p.add_argument('--output_name')\n"
            "p.add_argument('--max_train_epochs', type=int); p.add_argument('--max_train_steps', type=int)\n"
            "a = p.parse_args(); print(dataset.OWNER)\n"
            "for e in range(1, a.max_train_epochs or 1): print(t.get_epoch_ckpt_name(a, '.safetensors', e))\n"
            "print(t.get_last_ckpt_name(a, '.safetensors'))\n", encoding="utf-8")
        def names(*limit):
            command = [sys.executable, str(Path(trainer.__file__).with_name("run_trainer.py")), str(repo / "anima_train_network.py"),
                       "--output_name", "mi estilo", *limit]
            return subprocess.run(command, cwd=repo, check=True, capture_output=True, text=True).stdout.split("\n")[:-1]
        self.assertEqual(names("--max_train_epochs", "3"),
                         ["fork"] + [f"mi estilo-epoch-{n}.safetensors" for n in (1, 2, 3)])
        self.assertEqual(names("--max_train_steps", "3"), ["fork", "mi estilo-step-3.safetensors"])

    def test_custom_subsets_preserve_repeats_and_output_is_per_run(self):
        second = self.project / "dataset" / "alternate"
        second.mkdir()
        subsets = [
            self.subsets[0],
            {"image_dir": str(second), "num_repeats": 4, "count": 5},
        ]
        trainer.prepare(self.project, self.run, self.settings, subsets, self.runtime, dry_run=True)
        import tomllib
        config = tomllib.loads((self.run / "dataset.toml").read_text(encoding="utf-8"))
        self.assertEqual([x["num_repeats"] for x in config["datasets"][0]["subsets"]], [2, 4])
        self.assertTrue((self.project / "output" / "run-001").is_dir())

    def test_sample_settings_are_json_and_not_emitted_as_unsupported_cli_flags(self):
        settings = dict(self.settings, enable_sample_generation=True, sample_resolution="768x1024", sample_sampler="euler")
        argv, _ = trainer.prepare(self.project, self.run, settings, self.subsets, self.runtime, dry_run=True)
        path = Path(argv[argv.index("--sample_prompts") + 1])
        prompts = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual((prompts[0]["width"], prompts[0]["height"]), (768, 1024))
        self.assertEqual(prompts[0]["sample_steps"], settings["sample_steps"])
        self.assertNotIn("--sample_steps", argv)
        self.assertNotIn("--sample_cfg_scale", argv)

    def test_rejects_path_escape_and_invalid_optimizer_args(self):
        outsider = self.root / "outside"
        outsider.mkdir()
        with self.assertRaises(ValueError):
            trainer.prepare(self.project, self.run, self.settings,
                            [{"image_dir": str(outsider), "num_repeats": 1, "count": 1}],
                            self.runtime, dry_run=True)
        unsafe = dict(self.settings, optimizer_args="weight_decay=0.01;touch /tmp/oops")
        with self.assertRaises(ValueError):
            trainer.prepare(self.project, self.run, unsafe, self.subsets, self.runtime, dry_run=True)

    def test_rejects_incompatible_training_modes(self):
        bad = dict(self.settings, cache_latents=True, text_encoder_lr=0.0001)
        with self.assertRaises(ValueError):
            trainer.prepare(self.project, self.run, bad, self.subsets, self.runtime, dry_run=True)
        bad = dict(self.settings, cache_text_encoder_outputs=True, shuffle_tags=True)
        with self.assertRaises(ValueError):
            trainer.prepare(self.project, self.run, bad, self.subsets, self.runtime, dry_run=True)

    def test_dry_run_never_downloads_and_adapter_fork_mismatch_is_actionable(self):
        with patch.object(trainer, "_download_official_model") as download:
            trainer.prepare(self.project, self.run, self.settings, self.subsets, self.runtime, dry_run=True)
            download.assert_not_called()
        adapter = self.project / "models" / "adapter.safetensors"
        adapter.write_bytes(b"safe")
        custom = dict(self.settings, llm_adapter_path=str(adapter))
        argv, _ = trainer.prepare(self.project, self.run, custom, self.subsets, self.runtime, dry_run=True)
        self.assertEqual(argv[argv.index("--llm_adapter_path") + 1], str(adapter))

    def test_locon_maps_to_lycoris_and_caption_extension_is_configured(self):
        settings = dict(self.settings, lora_type="LoCon", conv_dim=8, conv_alpha=8, caption_extension=".caption")
        argv, _ = trainer.prepare(self.project, self.run, settings, self.subsets, self.runtime, dry_run=True)
        self.assertIn("lycoris.kohya", argv)
        self.assertIn("algo=locon", argv)
        self.assertIn("caption_extension = \".caption\"", (self.run / "dataset.toml").read_text(encoding="utf-8"))

    def test_recommended_came_and_rex(self):
        settings = trainer.defaults()
        argv, _ = trainer.prepare(self.project, self.run, settings, self.subsets, self.runtime, dry_run=True)
        self.assertEqual(argv[argv.index("--optimizer_type") + 1], "pytorch_optimizer.CAME")
        self.assertEqual(argv[argv.index("--lr_scheduler") + 1], "cosine")
        self.assertEqual(argv[argv.index("--lr_scheduler_type") + 1], "lr_curves.Rex")
        self.assertIn("warmup=0.05", argv)
        self.assertIn("weight_decay=0.04", argv)
        flags = [token for token in argv if token.startswith("--")]
        self.assertEqual(len(flags), len(set(flags)))
        self.assertNotIn("--lr_warmup_ratio", argv)
        self.assertNotIn("--sample_cfg_scale", argv)
        self.assertEqual(argv[argv.index("--llm_adapter_lr") + 1], "0")

    def options(self, **changes):
        argv, _ = trainer.prepare(self.project, self.run, dict(trainer.defaults(), **changes), self.subsets, self.runtime, dry_run=True)
        return argv

    def test_sdxl_uses_its_own_script_and_only_its_options(self):
        # The LLM adapter belongs to Anima: a value left on the page must not stop an SDXL run.
        argv = self.options(training_model="Illustrious-XL-1.0", resolution=1024, llm_adapter_lr=1.0, exclude_patterns=".*x.*")
        self.assertEqual(Path(argv[2]).name, "sdxl_train_network.py")
        self.assertEqual(Path(argv[argv.index("--pretrained_model_name_or_path") + 1]).name, "Illustrious-XL-v1.0.safetensors")
        self.assertEqual(argv[argv.index("--network_module") + 1], "networks.lora")
        self.assertEqual(argv[argv.index("--min_snr_gamma") + 1], "5.0")
        for flag in ("--qwen3", "--llm_adapter_lr", "--timestep_sampling", "--sigmoid_scale", "--vae_disable_cache", "--network_args",
                     "--v_parameterization"):
            self.assertNotIn(flag, argv)
        self.assertIn("max_bucket_reso = 2048", (self.run / "dataset.toml").read_text(encoding="utf-8"))
        self.assertIn("--v_parameterization", self.options(training_model="NoobAI-XL-Vpred-1.0"))
        anima = self.options()
        for flag in ("--min_snr_gamma", "--noise_offset", "--max_token_length", "--lowram"):
            self.assertNotIn(flag, anima)

    def test_cached_sdxl_captions_leave_only_the_three_conditions(self):
        import run_trainer
        class Fork:
            def get_noise_pred_and_target(self, args, accelerator, scheduler, latents, batch, conds, masks, is_train=True):
                return conds, masks, is_train
        run_trainer.drop_repeated_masks(Fork)
        self.assertEqual(Fork().get_noise_pred_and_target(0, 0, 0, 0, 0, [1, 2, 3, 4, 5], [4, 5], is_train=False), ([1, 2, 3], [4, 5], False))

    def test_a_checkpoint_of_another_family_is_recognized(self):
        import struct
        def write(name, *tensors):
            head = json.dumps({key: {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]} for key in tensors}).encode()
            (self.project / "models" / name).write_bytes(struct.pack("<Q", len(head)) + head)
        write("xl.safetensors", "conditioner.embedders.1.model.logit_scale")
        write("v.safetensors", "conditioner.embedders.1.model.logit_scale", "v_pred")
        write("a.safetensors", "net.blocks.0.adaln_modulation_cross_attn.1.weight")
        write("other.safetensors", "something")
        use = lambda file, model: self.options(training_model=model, use_optional_custom_training_model=True,
                                               optional_custom_training_model="models/" + file)
        for file, model in (("xl", "Illustrious-XL-1.0"), ("v", "NoobAI-XL-Vpred-1.0"), ("a", "Anima-1.0-Base"), ("other", "SDXL-1.0-Base")):
            use(file + ".safetensors", model)
        for file, model, words in (("xl", "Anima-1.0-Base", "checkpoint de SDXL"), ("a", "SDXL-1.0-Base", "checkpoint de Anima"),
                                   ("v", "NoobAI-XL-1.1", "v-pred")):
            with self.assertRaisesRegex(ValueError, words):
                use(file + ".safetensors", model)

    def test_adafactor_follows_the_chosen_scheduler(self):
        for recommended in (True, False):
            self.assertIn("relative_step=False", [a.title().replace("Relative_Step", "relative_step") for a in self.options(optimizer="AdaFactor", recommended_values=recommended)])
            argv = self.options(optimizer="AdaFactor", lr_scheduler="adafactor", recommended_values=recommended)
            self.assertIn("relative_step=True", argv)
            self.assertNotIn("--lr_warmup_steps", argv)
        with self.assertRaisesRegex(ValueError, "relative_step"):
            self.options(optimizer="AdaFactor", recommended_values=False, optimizer_args="relative_step=true")
        with self.assertRaisesRegex(ValueError, "AdaFactor"):
            self.options(optimizer="AdamW", lr_scheduler="adafactor")

    def test_schedule_free_optimizers_drop_the_scheduler(self):
        argv = self.options(optimizer="AdamWScheduleFree", lr_scheduler="rex")
        self.assertEqual(argv[argv.index("--lr_scheduler") + 1], "constant")
        self.assertNotIn("--lr_scheduler_type", argv)
        self.assertNotIn("--lr_warmup_steps", argv)
        self.assertTrue(any(a.startswith("warmup_steps=") for a in argv))

    def test_full_fp16_is_refused_where_it_breaks_the_training(self):
        for name in ("CAME", "AdamW", "Prodigy"):
            with self.assertRaisesRegex(ValueError, "mixed fp16"):
                self.options(optimizer=name, precision="full fp16")
        self.options(optimizer="Lion", precision="full fp16")

    def test_optimizer_arguments_accept_scientific_notation(self):
        self.assertIn("eps=1e-16", self.options(optimizer="AdamW", recommended_values=False, optimizer_args="eps=1e-16"))
        with self.assertRaises(ValueError):
            self.options(optimizer="AdamW", recommended_values=False, optimizer_args="eps=__import__")

    def test_an_optimizer_that_does_not_load_says_why(self):
        import sys
        repo = self.root / "sd-scripts"
        repo.mkdir()
        trainer._optional_extensions(sys.executable, repo, "AdamW")
        with patch.dict(trainer._EXTRA_SOURCES, clear=True), self.assertRaisesRegex(ValueError, "Falta.*No module named 'nada'"):
            trainer._optional_extensions(sys.executable, repo, "nada.Falta")

    def test_backend_cli_requires_runtime_path_and_does_not_import_ui_dependencies(self):
        import backend
        self.assertTrue(callable(backend.setup_runtime))
        self.assertEqual(backend.FORK_URL, "https://github.com/67372a/sd-scripts.git")
        commands = backend.installation_commands("/isolated/python", self.runtime / "sd-scripts", "/uv")
        self.assertIn("torch==2.7.1", commands[0][0])
        self.assertIn("torchvision==0.22.1", commands[0][0])
        self.assertEqual(commands[0][1], self.runtime / "sd-scripts")
        self.assertEqual(commands[0][0][-1], str(self.runtime / "sd-scripts" / "requirements.txt"))

    def test_download_accepts_official_hf_cdn_and_preserves_existing_file_on_failure(self):
        header = json.dumps({"tensor": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
        payload = struct.pack("<Q", len(header)) + header + b"data"

        class Response:
            def __init__(self, url):
                self.headers = {"Content-Length": str(len(payload))}
                self.url = url
                self.offset = 0

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def geturl(self):
                return self.url

            def read(self, size):
                chunk = payload[self.offset:self.offset + size]
                self.offset += len(chunk)
                return chunk

        target = self.root / "models.safetensors"
        with patch.object(trainer.urllib.request, "urlopen", return_value=Response("https://cas-bridge.xethub.hf.co/blob")):
            trainer._download_official_model("anima-base-v1.0.safetensors", target)
        self.assertEqual(target.read_bytes(), payload)
        target.write_bytes(b"existing-user-file")
        with patch.object(trainer.urllib.request, "urlopen", return_value=Response("https://example.com/redirect")):
            with self.assertRaisesRegex(ValueError, "host oficial"):
                trainer._download_official_model("anima-base-v1.0.safetensors", target)
        self.assertEqual(target.read_bytes(), b"existing-user-file")

    def test_real_prepare_runs_help_preflight_before_any_model_download(self):
        repo = self.runtime / "sd-scripts"
        repo.mkdir()
        (repo / "anima_train_network.py").write_text("", encoding="utf-8")
        python = self.runtime / "venv" / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.write_text("", encoding="utf-8")
        with patch.object(trainer, "_preflight_options", side_effect=ValueError("unsupported flag")) as preflight:
            with patch.object(trainer, "_download_official_model") as download:
                with self.assertRaisesRegex(ValueError, "unsupported flag"):
                    trainer.prepare(self.project, self.run, trainer.defaults(), self.subsets, self.runtime)
        preflight.assert_called_once()
        download.assert_not_called()

    def test_file_name_and_listed_resolutions(self):
        def name(value):
            argv, _ = trainer.prepare(self.project, self.run, {**self.settings, "output_name": value}, self.subsets,
                                      self.runtime, dry_run=True)
            return argv[argv.index("--output_name") + 1]
        self.assertEqual(name(" otro nombre.safetensors "), "otro nombre")
        self.assertEqual(name("estilo-v1.5"), "estilo-v1.5")
        for wrong in ("../fuera", "a/b", "-x", "punto."):
            with self.assertRaisesRegex(ValueError, "Nombre del archivo"):
                name(wrong)
        with self.assertRaisesRegex(ValueError, "resolution"):
            trainer.prepare(self.project, self.run, {**self.settings, "resolution": 800}, self.subsets, self.runtime, dry_run=True)


if __name__ == "__main__":
    unittest.main()
