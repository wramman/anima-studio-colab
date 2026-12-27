"""The published notebook must match the source: README links to it."""
import base64
import io
import json
import re
import unittest
import zipfile

import empaquetar

NOTEBOOK = empaquetar.ROOT / "Anima-Studio.ipynb"
CALL = re.compile(r'^start_studio\("([A-Za-z0-9+/=]+)", "([0-9a-f]{64})"\)', re.MULTILINE)


def parts(notebook):
    """Cover, launcher and packed files. The compressed bytes may change with the version of zlib."""
    cover, code = ("".join(cell["source"]) for cell in notebook["cells"])
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(CALL.search(code)[1]))) as package:
        files = {name: package.read(name) for name in package.namelist()}
    return cover, CALL.sub("start_studio()", code), files


class NotebookTests(unittest.TestCase):
    def setUp(self):
        self.published = json.loads(NOTEBOOK.read_text(encoding="utf-8"))

    def test_is_up_to_date_with_the_source(self):
        hint = "Genere el cuaderno: python empaquetar.py Anima-Studio.ipynb"
        cover, launcher, files = parts(self.published)
        new_cover, new_launcher, new_files = parts(empaquetar.make())
        self.assertEqual(cover, new_cover, hint)
        self.assertEqual(launcher, new_launcher, hint)
        self.assertEqual([name for name in new_files if files.get(name) != new_files[name]], [], hint)
        self.assertEqual(set(files), set(new_files), hint)

    def test_has_no_saved_output(self):
        # The output of a run holds the public link and its password.
        self.assertEqual(self.published["cells"][1]["outputs"], [])


if __name__ == "__main__":
    unittest.main()
