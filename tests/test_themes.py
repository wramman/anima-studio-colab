"""Every theme defines what style.css needs, and our palettes are readable."""
import re
import tempfile
import unittest
from pathlib import Path

import themes


def contrast(first, second):
    def light(color):
        parts = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        parts = [p / 12.92 if p <= .03928 else ((p + .055) / 1.055) ** 2.4 for p in parts]
        return .2126 * parts[0] + .7152 * parts[1] + .0722 * parts[2]
    dark, bright = sorted((light(first), light(second)))
    return (bright + .05) / (dark + .05)


class ThemeTests(unittest.TestCase):
    def test_every_theme_defines_the_variables_of_the_stylesheet(self):
        style = (Path(themes.__file__).parent / "style.css").read_text(encoding="utf-8")
        used = {name for name in re.findall(r"var\((--[a-z-]+)\)", style) if not name.startswith("--button-")}  # Those are from Gradio.
        self.assertGreater(len(used), 12)
        for name in [*themes.OWN, *themes.GRADIO]:
            css = themes.css(name)
            for selector in (":root{", ":root.dark,:root .dark{"):
                block = css[css.index(selector):].split("}", 1)[0]
                self.assertEqual({v for v in used if v + ":" not in block}, set(), name)

    def test_own_palettes_have_enough_contrast(self):
        pairs = [("ink", "page sheet cell field hover", 4.5), ("quiet", "page sheet cell field", 4.5), ("accent", "sheet cell hover", 4.5),
                 ("amber", "sheet cell", 4.5), ("warn_ink", "warn_bg", 4.5), ("tint_ink", "tint", 4.5), ("off_ink", "off", 4.5),
                 ("button_ink", "button button_hover", 4.5), ("console_ink", "console", 4.5), ("edge", "sheet field", 3)]
        for name, (_, *palettes) in themes.OWN.items():
            for palette in palettes:
                for text, grounds, least in pairs:
                    for ground in grounds.split():
                        self.assertGreaterEqual(contrast(palette[text], palette[ground]), least, (name, text, ground))

    def test_login_page_follows_the_chosen_mode(self):
        page = {name: themes.OWN["dracula"][i]["page"] for i, name in ((1, "light"), (2, "dark"))}
        def rules(mode):
            css = themes.login_css({"theme": "dracula", "mode": mode})
            # Gradio also repeats custom_css as the value of a variable: the real rules are the last two.
            return re.findall(r"^(:root[^{}]*)\{--page:(#\w+)", css, re.M)[-2:]
        self.assertEqual([(s.strip(), c) for s, c in rules("dark")][-1], (":root,:root.dark,:root .dark", page["dark"]))
        self.assertEqual([(s.strip(), c) for s, c in rules("light")], [(":root", page["light"]), (":root.unused", page["dark"])])
        self.assertEqual(rules("auto")[-1][0].strip(), ":root.dark,:root .dark")

    def test_look_is_remembered_and_ignores_damaged_files(self):
        with tempfile.TemporaryDirectory() as folder:
            look = themes.Look(Path(folder) / "sub" / "apariencia.json")
            self.assertEqual(look.read(), themes.DEFAULT)
            look.save({"theme": "Soft", "mode": "dark", "open": ["advanced", "otra"], "token": "x"})
            self.assertEqual(look.read(), {"theme": "Soft", "mode": "dark", "open": ["advanced"]})
            with self.assertRaises(ValueError):
                look.save({"theme": "../x"})
            look.path.write_text("[1", encoding="utf-8")
            self.assertEqual(look.read(), themes.DEFAULT)


if __name__ == "__main__":
    unittest.main()
