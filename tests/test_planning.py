import unittest

from planning import estimate, preset, presets


class PresetTests(unittest.TestCase):
    def test_loads_four_consistent_style_presets(self):
        values = presets()
        self.assertEqual(set(values), {"Ilustración", "Anime", "Pintura", "3D"})
        for style, config in values.items():
            with self.subTest(style=style):
                self.assertEqual(config["preferred_unit"], "Epochs")
                self.assertEqual(config["train_batch_size"], 1)
                self.assertFalse(config["shuffle_tags"])
                self.assertEqual(config["caption_tag_dropout_rate"], 0)
                self.assertEqual(config["precision"], "mixed fp16")
                self.assertEqual(config["network_alpha"], config["network_dim"])
                self.assertGreater(config["network_dim"], 0)
                self.assertIsInstance(config["resolution"], int)
                self.assertIn(config["resolution"], (640, 768))

    def test_preset_scales_repeats_for_dataset_size(self):
        result = preset("Anime", images=100)
        self.assertEqual(result["how_many"], 10)
        self.assertEqual(result["num_repeats"], 2)
        self.assertEqual(result["activation_tags"], 1)

    def test_preset_epoch_targets_are_reasonable_and_style_specific(self):
        self.assertEqual((preset("Anime", 50)["num_repeats"], preset("Anime", 50)["how_many"]), (4, 7))
        self.assertEqual((preset("Anime", 100)["num_repeats"], preset("Anime", 100)["how_many"]), (2, 10))
        self.assertEqual((preset("Anime", 200)["num_repeats"], preset("Anime", 200)["how_many"]), (1, 13))
        self.assertNotEqual(preset("Ilustración", 100)["how_many"], preset("3D", 100)["how_many"])

    def test_unknown_style_and_invalid_image_count_are_rejected(self):
        with self.assertRaises(ValueError):
            preset("Unknown", images=80)
        with self.assertRaises(ValueError):
            preset("Anime", images=0)


class EstimateTests(unittest.TestCase):
    def test_calculates_epoch_and_total_with_ceil(self):
        result = estimate(images=51, repeats=1, epochs=3, batch_size=2)
        self.assertEqual(result["per_epoch"], 26)
        self.assertEqual(result["total"], 78)
        self.assertEqual(result["raw"], 76.5)
        self.assertIn("51", result["formula"])
        self.assertEqual(result["low"], 1000)
        self.assertEqual(result["high"], 4000)

    def test_custom_weighted_subset_and_max_steps(self):
        result = estimate(100, 2, 15, 3, accumulation=2, weighted_images=200)
        self.assertEqual(result["raw"], 1000)
        self.assertEqual(result["per_epoch"], 34)
        self.assertEqual(result["total"], 510)
        self.assertNotIn("ceil", result["formula"].lower())

    def test_total_uses_per_epoch_and_gradient_accumulation(self):
        result = estimate(100, 2, 15, 3)
        self.assertEqual(result["raw"], 1000)
        self.assertEqual(result["per_epoch"], 67)
        self.assertEqual(result["total"], 1005)
        capped = estimate(100, 2, 15, 3, max_steps=321)
        self.assertEqual(capped["total"], 321)

    def test_rejects_zero_values_and_unsupported_dataset_size(self):
        for args in ((0, 1, 1, 1), (50, 0, 1, 1), (50, 1, 0, 1), (50, 1, 1, 0)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                estimate(*args)
        with self.assertRaises(ValueError):
            estimate(50, 1, 1, 1, accumulation=0)


if __name__ == "__main__":
    unittest.main()
