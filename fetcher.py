"""Download images with gallery-dl (https://github.com/mikf/gallery-dl, GPL-2.0), as a separate process.

Reads one request from stdin, so accounts never appear in a command line, and prints one "@@" JSON line per event.
"""
import io
import json
import logging
import re
import sys
from pathlib import Path

from PIL import Image

SUFFIXES = {"jpg": ".jpg", "jpeg": ".jpeg", "png": ".png", "webp": ".webp", "bmp": ".bmp"}
# Sexualised minors: these posts are skipped on every site, whatever was searched.
FORBIDDEN = {"loli", "lolicon", "shota", "shotacon", "toddlercon", "ロリ", "ロリコン", "ショタ", "ショタコン"}


def emit(**event):
    print("@@" + json.dumps(event, ensure_ascii=False), flush=True)


def words(value):
    if isinstance(value, dict):
        value = list(value.values()) + list(value)
    if isinstance(value, (list, tuple, set)):
        return set().union(*map(words, value)) if value else set()
    return set(re.split(r"[\s,;]+", value.casefold())) if isinstance(value, str) else set()


def forbidden(info):
    """Whether the labels of a post, under any of the names each site uses, include one that is not allowed."""
    return any(key.startswith(("tag", "hashtag", "keyword")) and words(value) & FORBIDDEN for key, value in info.items())


def check(path, smallest):
    """Reject what is not a still image of the wanted size. Returns the reason, or an empty string."""
    try:
        with Image.open(path) as image:
            if getattr(image, "n_frames", 1) > 1:
                return "animadas"
            if min(image.size) < smallest:
                return "demasiado pequeñas"
            image.load()
    except Exception:  # Pillow raises many kinds of errors with damaged files.
        return "ilegibles"
    return ""


class Messages(logging.Handler):
    """Send warnings to the live log without addresses that carry keys, nor the keys themselves."""

    def __init__(self, secrets):
        super().__init__(logging.WARNING)
        self.secrets = [secret for secret in secrets if len(secret) > 3]

    def emit(self, record):
        text = re.sub(r"(https?://[^\s?'\"]+)\?[^\s'\"]*", r"\1?…", record.getMessage())
        for secret in self.secrets:
            text = text.replace(secret, "***")
        emit(warning=text[:400], error=record.levelno >= logging.ERROR)


def make_job(request, exception, DownloadJob):
    limit, smallest = request["limit"], request["smallest"]
    tally = {"kept": 0, "seen": 0}

    class Job(DownloadJob):
        def handle_url(self, url, kwdict):
            tally["seen"] += 1
            # Few images pass the filters of some searches: this ends them instead of reading a whole site.
            if tally["seen"] > max(200, limit * 12):
                raise exception.TerminateExtraction
            extension = str(kwdict.get("extension") or "").lower()
            if extension and extension not in SUFFIXES or forbidden(kwdict):
                return
            before = {path.name for path in Path(request["folder"]).iterdir()}
            super().handle_url(url, kwdict)
            path = Path(self.pathfmt.path or "")
            if path.name in before or not path.is_file():
                return
            problem = check(path, smallest) if path.suffix.lower() in SUFFIXES.values() else "de otro formato"
            if problem:
                path.unlink()
                emit(rejected=problem)
                return
            tally["kept"] += 1
            emit(image=path.name)
            if tally["kept"] >= limit:
                raise exception.TerminateExtraction
    return Job


def main():
    request = json.load(sys.stdin)
    from gallery_dl import config, exception, extractor, util
    from gallery_dl.job import DownloadJob
    for keys, name, value in [
            (("extractor",), "base-directory", request["folder"]), (("extractor",), "directory", []),
            (("extractor",), "filename", "{category}_{id|hash|filename[:80]}{num:?_//}.{extension}"),
            (("extractor",), "path-restrict", "^0-9A-Za-z_.-"),
            (("extractor",), "videos", False), (("extractor",), "ugoira", False), (("extractor",), "cookies-update", False),
            (("cache",), "file", ":memory:"), (("output",), "mode", "null"), (("downloader",), "part", True),
            (("downloader",), "filesize-max", "64M"), (("downloader",), "progress", None)]:
        config.set(keys, name, value)
    for name, value in request["account"].items():
        config.set(("extractor", request["category"]), name, value)
    logger = logging.getLogger()
    logger.handlers[:] = [Messages(request["account"].values())]
    logger.setLevel(logging.WARNING)
    if request["cookies"]:
        # The original only reads them from a file or from a browser, and these stay in memory.
        jar = util.cookiestxt_load(io.StringIO(request["cookies"]))
        def load(self, _source):
            for cookie in jar:
                self.cookies.set_cookie(cookie)
        extractor.common.Extractor.cookies_load = load
        config.set(("extractor",), "cookies", {"-": "-"})
    try:
        make_job(request, exception, DownloadJob)(request["url"]).run()
    except exception.TerminateExtraction:
        pass
    except exception.NoExtractorError:
        emit(warning="Unsupported URL", error=True)


if __name__ == "__main__":
    main()
