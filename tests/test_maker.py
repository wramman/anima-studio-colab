"""«Crear dataset» against a site of this machine: gallery-dl runs for real, nothing leaves the computer."""
import base64
import io
import json
import struct
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

import numpy
from PIL import Image

import dataset
import fetcher
import maker
import studio
import ui

POSTS = [("1", "forest hills", "jpg", (900, 800)), ("2", "forest loli", "jpg", (900, 800)), ("3", "forest", "png", (800, 900)),
         ("4", "forest", "jpg", (300, 900)), ("5", "forest", "mp4", (900, 800)), ("6", "forest", "jpg", (900, 900)), ("7", "forest", "jpg", (900, 900))]


def picture(size, kind="JPEG", color=(40, 90, 160)):
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, kind)
    return buffer.getvalue()


class Site(BaseHTTPRequestHandler):
    seen = []

    def do_GET(self):
        parts = urlparse(self.path)
        self.seen.append((self.path, self.headers.get("Cookie", "")))
        query = parse_qs(parts.query)
        if parts.path.startswith("/images/"):
            number = Path(parts.path).stem
            body = picture(next(p[3] for p in POSTS if p[0] == number), "PNG" if parts.path.endswith("png") else "JPEG")
        elif "closed" in query.get("tags", [""])[0]:
            body = b'<error>Missing authentication. Go to api.</error>'
        elif int(query.get("pid", ["0"])[0]):
            body = b'<posts count="7" offset="100"></posts>'
        else:
            body = ('<posts count="7" offset="0">' + "".join(
                f'<post id="{n}" md5="{n * 32}" tags=" {tags} " rating="general" file_url="https://safebooru.org/images/{n}.{ext}" created_at="Mon Jan 01 00:00:00 +0000 2024"/>'
                for n, tags, ext, _ in POSTS) + '</posts>').encode()
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg" if parts.path.startswith("/images/") else "text/xml")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


# The worker is the real one; only the network address of the site changes.
WRAPPER = '''
import sys
sys.path.insert(0, {home!r})
import requests
send = requests.Session.request
def local(self, method, url, **more):
    self.trust_env = False
    if not url.startswith("https://safebooru.org/"):
        raise OSError("unexpected address")
    return send(self, method, url.replace("https://safebooru.org", {site!r}), **more)
requests.Session.request = local
import fetcher
fetcher.main()
'''


class MakerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Site)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.engine = studio.Engine(self.root / "projects", self.root / "rt")
        self.maker = self.engine.maker
        self.project = self.engine.project("Nube")
        (self.root / "fetcher.py").write_text(WRAPPER.format(home=str(maker.HOME), site=f"http://127.0.0.1:{self.server.server_port}"))
        change = patch.object(maker, "HOME", self.root)
        change.start()
        self.addCleanup(change.stop)
        Site.seen.clear()

    def download(self, query="forest", limit=10, smallest=600, **more):
        self.engine.gather("Nube", site="safebooru", query=query, limit=limit, smallest=smallest, **more)
        self.maker.thread.join(30)
        return self.maker.message

    def test_download_keeps_only_allowed_still_images_of_the_wanted_size(self):
        message = self.download()
        self.assertEqual([Path(k).stem for k in self.maker.paths(self.project, False)],
                         ["safebooru_1", "safebooru_3", "safebooru_6", "safebooru_7"], self.maker.log.read_text())
        self.assertIn("4 imágenes nuevas. Se descartaron 1: 1 demasiado pequeñas", message)
        self.assertFalse(any("/images/2" in path for path, _ in Site.seen), "forbidden posts are not even requested")
        self.assertEqual(dataset.count_report(self.project, ".txt", "")["total"], 0, "the dataset waits")
        self.assertIn("No hay imágenes nuevas", self.download())

    def test_download_stops_at_the_limit(self):
        self.download(limit=2)
        self.assertEqual(len(self.maker.paths(self.project, False)), 2)

    def test_accounts_travel_in_private(self):
        jar = "# Netscape HTTP Cookie File\n.safebooru.org\tTRUE\t/\tFALSE\t0\tsession\tgalleta123\n.otro.com\tTRUE\t/\tFALSE\t0\tajena\tno\n"
        self.download(limit=1, cookies=jar)
        self.assertNotIn("galleta123", self.maker.log.read_text() + json.dumps(self.maker.state()))
        self.assertFalse(any("galleta123" in p.read_text(errors="ignore") for p in self.root.rglob("*") if p.is_file()))
        self.assertFalse(any("ajena" in cookie for _, cookie in Site.seen))
        with self.assertRaises(ValueError):
            self.maker.remember("safebooru", {}, "<html>")
        self.maker.remember("danbooru", {"username": "ana", "otro": "x"}, "")
        self.assertEqual(self.maker.accounts["danbooru"], {"username": "ana"})

    def test_a_closed_site_is_explained(self):
        self.assertIn("pide una cuenta", self.download("closed"))
        self.assertTrue(self.maker.failed)

    def test_addresses(self):
        for site, row in maker.SITES.items():
            if row[2]:
                url, category = maker.address(site, "blue sky")
                self.assertEqual(category, site, url)
        self.assertEqual(maker.address("", "https://www.reddit.com/r/Art/")[1], "reddit")
        self.assertEqual(maker.address("danbooru", "a b")[0], "https://danbooru.donmai.us/posts?tags=a+b")
        for site, query in (("", "bosque"), ("danbooru", ""), ("danbooru", "loli"), ("danbooru", "https://danbooru.donmai.us/posts?tags=a+shota"),
                            ("", "recursive:http://a.com"), ("", "file:///etc/passwd"), ("", "http://127.0.0.1/x"), ("nada", "x"),
                            ("", "https://lolibooru.moe/post?tags=a")):
            with self.assertRaises(ValueError, msg=query):
                maker.address(site, query)

    def test_labels_of_each_site(self):
        self.assertTrue(fetcher.forbidden({"tag_string": "a shota b"}))
        self.assertTrue(fetcher.forbidden({"tags": [{"name": "Loli"}]}))
        self.assertFalse(fetcher.forbidden({"tags": ["lollipop"], "description": "loli"}))

    def test_reduce(self):
        noise = Image.effect_noise((2400, 1500), 90).convert("RGB")
        png, small = self.root / "a.png", self.root / "b.jpg"
        noise.save(png)
        Image.new("RGB", (800, 800)).save(small)
        self.assertIsNone(maker.encode(small, True, True, 95))
        self.assertIsNone(maker.encode(png, False, False, 95))
        with Image.open(io.BytesIO(maker.encode(png, True, False, 90))) as image:
            self.assertEqual((image.format, image.size), ("JPEG", (2400, 1500)))
        with Image.open(io.BytesIO(maker.encode(png, True, True, 95))) as image:
            self.assertEqual(image.size, (1638, 1024), "never under the largest training size")
        clear = self.root / "c.png"
        Image.effect_noise((300, 300), 90).convert("RGBA").save(clear)
        with Image.open(clear) as image:
            image.putalpha(0)
            image.save(clear)
        with Image.open(io.BytesIO(maker.encode(clear, True, True, 95))) as image:
            self.assertEqual(image.getpixel((5, 5)), (255, 255, 255))

    def test_groups_keep_the_largest(self):
        data = self.project / "dataset"
        for name, size, vector in (("a", 64, (1, 0)), ("b", 128, (.999, .0447)), ("c", 64, (0, 1))):
            Image.new("RGB", (size, size)).save(data / f"{name}.png")
            self.maker.vectors[self.maker._key(data / f"{name}.png")] = numpy.array(vector, "<f4")
        self.assertEqual(self.maker.groups(self.project, True, .98), [["./b.png", "./a.png"]])
        self.assertEqual(self.maker.groups(self.project, True, 1), [])

    def test_compare_reads_the_worker(self):
        for name in "ab":
            Image.new("RGB", (64, 64)).save(self.project / f"dataset/{name}.png")
        (self.root / "comparer.py").write_text(
            "import json,sys,base64,struct\nfor i,_ in enumerate(json.load(sys.stdin)['images']):\n"
            " print('@@'+json.dumps(dict(index=i,vector=base64.b64encode(struct.pack('<2f',1,0)).decode())),flush=True)\n")
        import sys
        with patch.object(maker.Maker, "_prepare", lambda *_: sys.executable):
            self.engine.compare("Nube", True)
            with self.assertRaises(ValueError):
                self.engine.idle()
            self.maker.thread.join(20)
        self.assertEqual(self.maker.message, "Comparación terminada.")
        self.assertEqual(self.maker.groups(self.project, True, .98), [["./a.png", "./b.png"]])

    def test_store_downloads(self):
        self.download()
        Image.new("RGB", (64, 64)).save(self.project / "dataset/safebooru_1.png")
        keys = list(self.maker.paths(self.project, False))
        plan = self.maker.estimate(self.project, False, keys, True, True, 95)
        self.assertEqual((plan["count"], plan["affected"], plan["exact"]), (4, 1, True))
        self.engine.store("Nube", own=False, chosen=keys[:3], convert=True, shrink=True, quality=95, folder=".", ext=".txt")
        self.assertFalse(self.maker.failed, self.maker.message)
        names = dataset.images(self.project, ".")
        self.assertIn("safebooru_1_2.jpg", names)
        self.assertEqual(len(names), 4)
        self.assertEqual(dataset.count_report(self.project, ".txt", "")["missing"], 4)
        self.assertEqual(self.maker.paths(self.project, False), {})

    def test_store_the_images_of_the_project(self):
        data = self.project / "dataset"
        Image.effect_noise((500, 500), 90).convert("RGB").save(data / "a.png")
        (data / "a.txt").write_text("forest")
        Image.new("RGB", (64, 64)).save(data / "b.jpg")
        self.engine.store("Nube", own=True, chosen=["./a.png"], convert=True, shrink=True, quality=80, folder=".", ext=".txt")
        self.assertEqual(dataset.images(self.project, "."), ["a.jpg"])
        self.assertEqual(dataset.read_caption(self.project, ".", "a.jpg", ".txt"), "forest")
        self.assertTrue((self.project / "excluidas/b.jpg").is_file())
        self.assertEqual(len(list((self.project / ".archive").rglob("a.png"))), 1)

    def test_the_page_stores_and_keeps_an_open_draft(self):
        self.engine.maker  # The page has its own engine.
        app = ui.build(self.root / "projects", self.root / "rt")
        fns = {dep.fn.__name__: dep.fn for dep in app.fns.values() if dep.fn}
        waiting = self.root / "rt/maker/Nube"
        waiting.mkdir(parents=True)
        (waiting / "x.jpg").write_bytes(picture((64, 64)))
        Image.new("RGB", (64, 64)).save(self.project / "dataset/a.png")
        event = SimpleNamespace(project="Nube", own=False, chosen=["x.jpg"], convert=True, shrink=True, quality=95, folder=".")
        out = fns["keep"]("Nube", ".", ".txt", "", "a.png", ("Nube", ".", "a.png", ".txt", ""), "borrador", event)
        self.assertEqual(out[2], {".": 2})
        self.assertNotIn("value", out[8])
        self.assertFalse(out[-1]["end"]["error"])
        event = SimpleNamespace(**{**vars(event), "own": True, "chosen": ["./a.png"]})
        out = fns["keep"]("Nube", ".", ".txt", "", "a.png", ("Nube", ".", "a.png", ".txt", ""), "borrador", event)
        self.assertTrue(out[-1]["end"]["error"])
        self.assertEqual(len(dataset.images(self.project, ".")), 2)


if __name__ == "__main__":
    unittest.main()
