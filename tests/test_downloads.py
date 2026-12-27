"""Model downloads against a local stand-in: nothing leaves the machine."""
import hashlib
import io
import json
import struct
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

import downloads

TOKEN = "secreto_1234567890"
HEADER = json.dumps({"t": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
WEIGHTS = struct.pack("<Q", len(HEADER)) + HEADER + b"data"


class Response(io.BytesIO):
    def __init__(self, data, url="https://b2.civitai.com/file", size=None):
        super().__init__(data)
        self.url, self.headers = url, {"Content-Length": str(len(data) if size is None else size)}

    def geturl(self):
        return self.url


class DownloadTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.project = self.root / "proyecto"
        self.job = downloads.Downloader(self.root / "runtime")
        self.calls = []

    def civitai(self, data=WEIGHTS, digest=None, failure=None, size=None):
        version = {"id": 456, "baseModel": "Anima", "files": [
            {"name": "../otro modelo.safetensors", "primary": True, "downloadUrl": "https://civitai.com/api/download/models/456",
             "hashes": {"SHA256": (digest or hashlib.sha256(WEIGHTS).hexdigest()).upper()}}]}
        def open_url(url, token="", timeout=60):
            self.calls.append((url, token))
            if failure:
                raise failure
            if "/api/v1/models/" in url:
                return Response(json.dumps({"modelVersions": [{"id": 456}]}).encode())
            if "/api/v1/model-versions/" in url:
                return Response(json.dumps(version).encode())
            return Response(data, size=size)
        return patch.object(downloads, "open_url", open_url)

    def run_job(self, link="https://civitai.com/models/123/nombre"):
        self.job.start(self.project, link)
        self.job.thread.join(10)
        return self.job.log.read_text(encoding="utf-8")

    def test_links(self):
        self.assertEqual(downloads.parse("civitai.com/models/12/x?modelVersionId=34"), ("civitai", "civitai.com", "12", "34"))
        self.assertEqual(downloads.parse("https://civitai.red/api/download/models/9?type=Model"), ("civitai", "civitai.red", "", "9"))
        self.assertEqual(downloads.parse("https://huggingface.co/a/b/blob/main/split/m.safetensors"),
                         ("huggingface", "a/b", "main", "split/m.safetensors"))
        for wrong in ("", "https://example.com/m.safetensors", "https://civitai.com.example.com/models/1", "https://huggingface.co/a/b",
                      "https://huggingface.co/a/b/blob/main/../../m.safetensors", "https://civitai.com/user/x"):
            with self.subTest(wrong), self.assertRaises(ValueError):
                downloads.parse(wrong)

    def test_civitai_model_lands_in_the_project_and_the_token_stays_out_of_the_log(self):
        self.job.remember("civitai", f" {TOKEN} ")
        with self.civitai():
            log = self.run_job()
        self.assertEqual(self.job.result, "models/otro modelo.safetensors")
        self.assertEqual((self.project / self.job.result).read_bytes(), WEIGHTS)
        self.assertEqual({token for _, token in self.calls}, {TOKEN})
        self.assertFalse(any(TOKEN in url for url, _ in self.calls))
        self.assertNotIn(TOKEN, log + self.job.message)

    def test_bad_files_are_discarded(self):
        for options in (dict(digest="0" * 64), dict(size=len(WEIGHTS) + 5),
                        dict(data=b"<html>login</html>", digest=hashlib.sha256(b"<html>login</html>").hexdigest())):
            with self.subTest(options), self.civitai(**options):
                self.run_job()
                self.assertTrue(self.job.failed)
                self.assertEqual(list((self.project / "models").iterdir()), [])

    def test_refused_access_explains_the_token(self):
        refused = urllib.error.HTTPError("https://civitai.com/x", 401, "no", {}, None)
        with self.civitai(failure=refused):
            self.assertIn("guarde su token de Civitai", self.run_job())
        self.job.remember("civitai", TOKEN)
        with self.civitai(failure=refused):
            self.assertIn("Revise que el token", self.run_job())

    def test_the_token_does_not_follow_a_redirect_to_another_host(self):
        handler = downloads._Redirects()
        first = downloads.request("https://civitai.com/api/download/models/1", TOKEN)
        def follow(url):
            return handler.redirect_request(first, None, 302, "Found", {}, url)
        self.assertEqual(follow("https://civitai.com/otra").get_header("Authorization"), "Bearer " + TOKEN)
        self.assertIsNone(follow("https://b2.civitai.com/f?sig=1").get_header("Authorization"))
        with self.assertRaises(ValueError):
            follow("http://civitai.com/x")
        with self.assertRaises(PermissionError):
            follow("https://civitai.com/login?returnUrl=x")

    def test_malformed_tokens_are_rejected(self):
        for wrong in ("corto", "con espacio dentro", "salto\nX-Otro: 1"):
            with self.subTest(wrong), self.assertRaises(ValueError):
                self.job.remember("huggingface", wrong)


if __name__ == "__main__":
    unittest.main()
