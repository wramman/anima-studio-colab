import io
import sys
import types
import unittest
from unittest.mock import patch

import captioner


class PixAITaggerTests(unittest.TestCase):
    def test_uses_pinned_official_pipeline_and_filters_categories_and_exclusions(self):
        calls = []
        def pipeline(*args, **kwargs):
            calls.append((args, kwargs))
            def tagger(image, threshold):
                calls.append((image, threshold))
                return {"results": {
                    "general": {"blue_hair": .18, "excluded_tag": .99},
                    "character": {"sakura": .28}, "style": {"watercolor": .16},
                    "copyright": {"series": .25}, "meta": {"highres": .18},
                    "rating": {"rating:e": .99}}}
            return tagger
        with patch.dict(sys.modules, {"transformers": types.SimpleNamespace(pipeline=pipeline)}):
            describe = captioner.load_pixai_tagger("cpu", {"threshold": .2, "excluded": ["excluded tag"]})
        self.assertEqual(describe("image"), "sakura, series")
        args, kwargs = calls[0]
        self.assertEqual(args, ())  # Use the custom tagger task, not a stock classifier.
        self.assertEqual(kwargs["revision"], captioner.PIXAI_REVISION)
        self.assertEqual(kwargs["code_revision"], captioner.PIXAI_CODE_REVISION)
        self.assertTrue(kwargs["trust_remote_code"])
        self.assertEqual(calls[1][1], {"general": .2, "character": .27, "style": .2, "copyright": .24, "meta": .2})
        with patch.dict(sys.modules, {"transformers": types.SimpleNamespace(pipeline=pipeline)}):
            default = captioner.load_pixai_tagger("cuda", {"threshold": .17, "excluded": ["excluded tag"]})
        self.assertEqual(default("image"), "blue hair, sakura, watercolor, series, highres")


class CanaryTests(unittest.TestCase):
    def test_pinned_canary_uses_16473_labels_and_bgr(self):
        self.assertEqual(captioner.CANARY_REVISION, "c45a59a3f17c0ca6066072b1c213e0c12a90e242")
        events = []
        class Pixels:
            def unsqueeze(self, axis): events.append(("unsqueeze", axis)); return self
            def __getitem__(self, key): events.append(("channels", key[1])); return self
            def to(self, device): events.append(("to", device)); return self
        class Scores:
            def float(self): return self
            def __getitem__(self, index): return self
            def tolist(self): return [.9] + [.0] * 16472
        class Model:
            pretrained_cfg = {}
            def to(self, device): return self
            def eval(self): return self
            def __call__(self, pixels): return Scores()
        timm = types.ModuleType("timm")
        timm.create_model = lambda ref, pretrained: (events.append(("model", ref, pretrained)) or Model())
        timm_data = types.ModuleType("timm.data")
        timm_data.create_transform = lambda **kw: (lambda image: Pixels())
        timm_data.resolve_data_config = lambda cfg, model: {}
        torch = types.SimpleNamespace(inference_mode=lambda: __import__("contextlib").nullcontext(),
            autocast=lambda *a, **kw: __import__("contextlib").nullcontext(), sigmoid=lambda scores: scores,
            float16="fp16")
        hub = types.SimpleNamespace(hf_hub_download=lambda *a, **kw: "labels.csv")
        rows = "name,category\ngirl,0\n" + "".join(f"t{i},1\n" for i in range(16472))
        opener = lambda *a, **kw: io.StringIO(rows)
        modules = {"timm": timm, "timm.data": timm_data, "torch": torch,
                   "huggingface_hub": hub}
        with patch.dict(sys.modules, modules), patch("builtins.open", opener):
            describe = captioner.load_canary_tagger("cpu", {"threshold": .6094, "excluded": []})
        image = object()
        with patch.object(captioner, "square", lambda value: value):
            self.assertEqual(describe(image), "girl")
        self.assertEqual(events[0], ("model", f"hf-hub:{captioner.CANARY_TAGGER}@{captioner.CANARY_REVISION}", True))
        self.assertEqual(events[2], ("channels", [2, 1, 0]))


if __name__ == "__main__":
    unittest.main()
