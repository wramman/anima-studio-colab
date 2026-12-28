import io
import re
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import backend


def git(folder, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=folder,
                          check=True, capture_output=True, text=True).stdout.strip()


class FixedForkTests(unittest.TestCase):
    """The fork is a local repository here: nothing is downloaded."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.origin, self.repo = self.root/"origin", self.root/"runtime"/"sd-scripts"
        self.origin.mkdir()
        self.repo.parent.mkdir()
        git(self.origin, "init", "-q")
        git(self.origin, "config", "uploadpack.allowAnySHA1InWant", "true")
        self.fixed, self.latest = self.commit("fijada"), self.commit("posterior")
        for name, value in (("FORK_URL", self.origin.as_uri()), ("REVISION", self.fixed)):
            change = patch.object(backend, name, value)
            change.start()
            self.addCleanup(change.stop)

    def commit(self, text):
        (self.origin/"requirements.txt").write_text(text, encoding="utf-8")
        git(self.origin, "add", "-A")
        git(self.origin, "commit", "-q", "-m", text)
        return git(self.origin, "rev-parse", "HEAD")

    def fetch(self):
        output = io.StringIO()
        with redirect_stdout(output):
            backend.fetch_fork(self.repo)
        self.assertEqual(git(self.repo, "rev-parse", "HEAD"), self.fixed)
        self.assertEqual((self.repo/"requirements.txt").read_text(encoding="utf-8"), "fijada")
        return output.getvalue()

    def test_installs_the_fixed_revision_and_reuses_it(self):
        self.assertIn(self.fixed[:8], self.fetch())
        self.assertIn("Se reutiliza", self.fetch())

    def test_replaces_the_copy_of_an_earlier_notebook_and_its_options(self):
        git(self.root, "clone", "-q", str(self.origin), str(self.repo))
        listed = [self.repo.parent/"options.txt", self.repo.parent/"options-sdxl_train_network.txt"]
        for path in listed:
            path.write_text("--antigua", encoding="utf-8")
        self.fetch()
        self.assertFalse(any(path.exists() for path in listed))

    def test_replaces_an_interrupted_download(self):
        self.repo.mkdir()
        git(self.repo, "init", "-q")
        (self.repo/".git/index.lock").touch()
        self.fetch()

    def test_a_missing_revision_says_which_step_failed(self):
        with patch.object(backend, "REVISION", "0"*40), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "5.1 · Revisión 00000000"):
                backend.fetch_fork(self.repo)


class FixedPackagesTests(unittest.TestCase):
    def test_every_source_is_a_full_commit(self):
        for revision in (backend.REVISION, *(value[1] for value in backend.FORK_PACKAGES.values())):
            self.assertRegex(revision, r"^[0-9a-f]{40}$")
        lines = backend.fork_pins().splitlines()
        self.assertEqual(len(lines), len(backend.FORK_PACKAGES))
        for line in lines:
            self.assertTrue(re.fullmatch(r"[\w-]+ @ git\+https://github\.com/67372a/[\w-]+@[0-9a-f]{40}", line), line)

    def test_the_installation_uses_the_fixed_packages(self):
        repo = Path("/runtime")/backend.REPO_DIR
        command = backend.installation_commands("/python", repo, "/uv")[0][0]
        self.assertEqual(command[command.index("--overrides")+1], str(repo.parent/backend.PINS_FILE))


if __name__ == "__main__":
    unittest.main()
