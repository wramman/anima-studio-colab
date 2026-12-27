"""The curve must follow the same formulas as the schedulers of the trainer."""
import tempfile
import unittest
from pathlib import Path

import lr_curves
import rhythm
import trainer
import ui


class RhythmTests(unittest.TestCase):
    def settings(self, **changes):
        return {"training_model": "Anima-1.0-Base", "optimizer": "AdamW", "recommended_values": False, "unet_lr": 2e-5, "lr_scheduler": "cosine", "lr_warmup_ratio": .05,
                "lr_scheduler_number": 1, "lr_scheduler_power": 1, "text_encoder_lr": 0, "network_dim": 32, "network_alpha": 16, **changes}

    def test_every_choice_has_a_curve_and_a_note(self):
        self.assertEqual(set(rhythm.NOTES), set(trainer.CHOICES["optimizer"]))
        for scheduler in trainer.CHOICES["lr_scheduler"]:
            if scheduler == "adafactor":  # AdaFactor finds its own learning rate.
                self.assertIn("no hay curva", rhythm.curve(9, "Steps", 9, self.settings(lr_scheduler=scheduler, optimizer="AdaFactor")))
                with self.assertRaisesRegex(ValueError, "AdaFactor"):
                    rhythm.curve(9, "Steps", 9, self.settings(lr_scheduler=scheduler))
                continue
            for cycles in (1, 3):
                for total in (1, 7, 480):
                    drawn = rhythm.curve(total, "Steps", total, self.settings(lr_scheduler=scheduler, lr_scheduler_number=cycles))
                    self.assertIn("<polyline", drawn)
                    self.assertNotIn("nan", drawn)
                    heights = [float(p.split(",")[1]) for p in drawn.split('<polyline points="')[1].split('"')[0].split()]
                    self.assertTrue(all(-.001 <= y <= 100.001 for y in heights), (scheduler, cycles, total))

    def test_known_values(self):
        value = lambda name, step, cycles=1, power=1: rhythm.strength(name, step, 100, 10, cycles, power, 1.0)
        self.assertEqual([value(n, 5) for n in ("cosine", "linear", "constant_with_warmup")], [.5] * 3)
        self.assertEqual(value("constant", 0), 1)
        self.assertAlmostEqual(value("cosine", 55), .5)
        self.assertAlmostEqual(value("linear", 55), .5)
        cycle = lambda shape, step, total=100, cycles=1: lr_curves.factor(shape, step, total, cycles, .1)
        for shape, middle in (("rex", .5 / .55), ("cosine_warm_restarts", .5)):
            self.assertEqual(cycle(shape, 5), .5)
            self.assertAlmostEqual(cycle(shape, 55), middle)
            self.assertAlmostEqual(cycle(shape, 55, cycles=2), .9)
            self.assertEqual(cycle(shape, 100, 101, 2), 0)  # The step left over does not start a third cycle.

    def test_schedule_free_optimizers_do_not_follow_the_scheduler(self):
        for name, warm in (("RAdamScheduleFree", "Sin warmup"), ("AdamWScheduleFree", "Warmup: 24 steps")):
            drawn = rhythm.curve(480, "Steps", 480, self.settings(optimizer=name))
            self.assertIn("no usa el scheduler", drawn)
            self.assertIn(warm, drawn)

    def test_cosine_with_restarts_goes_back_to_the_top(self):
        value = lambda name, step, cycles=1, power=1: rhythm.strength(name, step, 100, 10, cycles, power, 1.0)
        self.assertAlmostEqual(value("cosine_with_restarts", 40, 3), 1)

    def test_height_follows_the_learning_rate(self):
        self.assertEqual([round(rhythm.ceiling(v), 9) for v in (2e-5, 3e-5, 5e-5, 1e-4, 1.0, 7e-5)], [2e-5, 4e-5, 6e-5, 1e-4, 1, 1e-4])
        self.assertNotEqual(rhythm.curve(480, "Epochs", 10, self.settings()), rhythm.curve(480, "Epochs", 10, self.settings(unet_lr=3e-5)))

    def test_arrows_move_fractions_in_small_steps(self):
        with tempfile.TemporaryDirectory() as folder:
            fields = ui.build(Path(folder) / "p", Path(folder) / "r").setting_fields
        self.assertEqual([fields[k].step for k in ("unet_lr", "text_encoder_lr", "lr_warmup_ratio", "how_many")], [1e-5, 1e-5, .01, 1])

    def test_recommended_values_are_reflected(self):
        settings = self.settings(optimizer="Prodigy", recommended_values=True)
        drawn = rhythm.curve(480, "Epochs", 10, settings)
        self.assertIn("<span>1</span><span>0.5</span>", drawn)
        self.assertIn("alpha 32", drawn)
        self.assertEqual(settings["unet_lr"], 2e-5)
        drawn = rhythm.curve(480, "Epochs", 10, self.settings(optimizer="Emosens", recommended_values=True))
        self.assertIn("parte de 0.1 y", drawn)
        drawn = rhythm.curve(480, "Epochs", 10, self.settings(optimizer="Emosens", recommended_values=True, training_model="SDXL-1.0-Base"))
        self.assertIn("parte de 1 y", drawn)

    def test_problems_are_explained(self):
        good = [self.settings()[key] for key in ui.RHYTHM]
        plan = [{}, 24, "", 2, "Epochs", 10, 1, 1]
        self.assertIn("Warmup: 24 steps", ui.rhythm_html(*plan, *good))
        for key, bad in (("unet_lr", None), ("unet_lr", 0), ("lr_warmup_ratio", 2), ("lr_scheduler_number", 0), ("lr_scheduler_number", None)):
            self.assertIn("warning", ui.rhythm_html(*plan, *[bad if k == key else v for k, v in zip(ui.RHYTHM, good)]), key)
        for empty in (None, "", "  "):  # Before opening a project the browser sends None for an untouched field.
            self.assertNotIn("warning", ui.rhythm_html(*[empty if part == "" else part for part in plan], *good))
            self.assertNotIn("JSON", ui.budget({}, 100, empty, 2, "Epochs", 10, 1, 1))
        self.assertIn("warning", ui.rhythm_html({}, None, "", 2, "Epochs", 10, 1, 1, *good))


if __name__ == "__main__":
    unittest.main()
