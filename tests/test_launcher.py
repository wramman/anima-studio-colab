"""Exercise only local processes and fake Colab modules, never install anything."""
import ast
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import empaquetar


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        notebook = empaquetar.make()
        self.assertEqual([cell["cell_type"] for cell in notebook["cells"]], ["markdown", "code"])
        self.source = "".join(notebook["cells"][1]["source"])
        tree = ast.parse(self.source)
        tree.body.pop()  # Don't execute the real start_studio invocation.
        self.ns = {}
        fake = types.ModuleType("google.colab")
        fake.drive, fake.runtime = object(), object()
        with patch.dict(sys.modules, {"google.colab":fake}):
            exec(compile(tree, "<cell>", "exec"), self.ns)

    def launch(self, program):
        self.ns["stream_install"]("Prueba", [sys.executable, "-u", "-c", program],
                                  self.root, self.ns["installer_env"](self.root), interval=0.12)

    def test_download_caches_do_not_follow_drive_overrides(self):
        keys = ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE",
                "HF_MODULES_CACHE", "HF_XET_CACHE", "TORCH_HOME", "XDG_CACHE_HOME",
                "UV_CACHE_DIR", "PIP_CACHE_DIR", "GRADIO_TEMP_DIR")
        with patch.dict(os.environ, dict.fromkeys(keys, "/content/drive/MyDrive/cache")):
            env = self.ns["installer_env"](self.root)
            for name in keys:
                self.assertTrue(name not in env or Path(env[name]).is_relative_to(self.root), name)

    def test_colab_inline_backend_is_not_inherited_by_children(self):
        inline = "module://matplotlib_inline.backend_inline"
        with patch.dict(os.environ, {"MPLBACKEND": inline}):
            with redirect_stdout(io.StringIO()):
                self.launch("import os; assert os.environ['MPLBACKEND'] == 'Agg'")
            self.assertEqual(os.environ["MPLBACKEND"], inline)

    def test_output_is_visible_before_the_child_exits(self):
        gate = self.root / "ack"
        class Feedback(io.StringIO):
            def write(self, text):
                if "output ready" in text:
                    gate.touch()
                return super().write(text)
        output = Feedback()
        with redirect_stdout(output):
            self.launch("import pathlib,sys,time\nprint('output ready', flush=True)\n"
                        "for i in range(75):\n if pathlib.Path('ack').exists(): break\n time.sleep(0.02)\n"
                        "else: sys.exit(8)\nprint('second stream',file=sys.stderr)\ntime.sleep(.4)")
        log = output.getvalue()
        self.assertIn("output ready",log)
        self.assertIn("second stream",log)
        self.assertIn("sigue en curso",log)

    def test_no_prompts_and_nonzero_exit_is_visible(self):
        self.assertNotIn("getpass", self.source)
        self.assertNotIn("--quiet", self.source)
        output = io.StringIO()
        with redirect_stdout(output), self.assertRaisesRegex(RuntimeError, "Prueba.*17"):
            self.launch("import sys, os; assert sys.stdin.read()==''; "
                        "assert os.environ['PIP_NO_INPUT']=='1' and os.environ['GIT_TERMINAL_PROMPT']=='0'; "
                        "print('missing package', file=sys.stderr);sys.exit(17)")
        self.assertIn("missing package",output.getvalue())

    def test_inner_error_survives_outer_exit_one(self):
        output = io.StringIO()
        with redirect_stdout(output), self.assertRaises(RuntimeError) as error:
            self.launch("import sys;print('5.3 ERROR: missing wheel',file=sys.stderr);sys.exit(1)")
        self.assertIn("5.3 ERROR: missing wheel", str(error.exception))

    def test_backend_reports_exact_failed_step(self):
        import backend
        import subprocess
        with patch.object(backend, "_run", side_effect=subprocess.CalledProcessError(
                1, ["python"], output="detail", stderr="ImportError: missing dependency")):
            with self.assertRaisesRegex(RuntimeError,"5.4.*ImportError"):
                backend.checked_step("5.4 · CUDA", ["python"], capture_output=True)

    def test_backend_installs_everything_with_one_resolver_and_verifies_once(self):
        import backend
        install, verify = backend.installation_commands("/python", self.root, "/uv")
        self.assertEqual(install[0][:3], ["/uv","pip","install"])
        self.assertIn("torch==2.7.1", install[0])
        self.assertEqual(install[0][install[0].index("--torch-backend")+1], "cu128")
        self.assertEqual(install[1], self.root)
        self.assertNotIn("--quiet", install[0])
        self.assertEqual(verify[0][1], "-c")

    def trainer_install(self, program):
        """Run install_trainer with a stand-in backend and a ready-made virtual environment."""
        app, envdir = self.root/"app", self.root/"runtime"
        app.mkdir(exist_ok=True)
        (envdir/"venv/bin").mkdir(parents=True, exist_ok=True)
        if not (envdir/"venv/bin/python").exists():
            (envdir/"venv/bin/python").touch()
        (envdir/"sd-scripts").mkdir(exist_ok=True)
        if not (envdir/"sd-scripts/anima_train_network.py").exists():
            (envdir/"sd-scripts/anima_train_network.py").touch()
        (app/"backend.py").write_text(program, encoding="utf-8")
        output = io.StringIO()
        with redirect_stdout(output):
            job = self.ns["Background"](lambda watch: self.ns["install_trainer"](
                self.root, app, envdir, "uv", self.ns["installer_env"](self.root), watch))
            job.join()
        return job, (envdir/"install.state").read_text(), output.getvalue()

    def test_trainer_state_ready_reuse_and_reinstall_when_recipe_changes(self):
        job, state, log = self.trainer_install("print('instalado')")
        self.assertEqual((job.error, state), (None, "ready"))
        self.assertIn("instalado", log)
        self.assertIn("Se reutiliza", self.trainer_install("print('instalado')")[2])
        self.assertIn("receta nueva", self.trainer_install("print('receta nueva')")[2])

    def test_failed_background_install_is_published(self):
        job, state, log = self.trainer_install("raise SystemExit('falta una rueda')")
        self.assertEqual(state, "failed")
        self.assertIn("falta una rueda", str(job.error))
        self.assertIn("falta una rueda", (self.root/"runtime/install.log").read_text(encoding="utf-8"))

    @unittest.skipUnless(os.name == "posix", "process groups")
    def test_cancel_also_stops_the_children(self):
        import time
        program = ("import subprocess,sys,time;p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)']);"
                   "open('child','w').write(str(p.pid));print('lanzado',flush=True);time.sleep(60)")
        with redirect_stdout(io.StringIO()):
            job = self.ns["Background"](lambda watch: self.ns["stream_install"](
                "Prueba", [sys.executable, "-c", program], self.root, self.ns["installer_env"](self.root), watch=watch))
            for _ in range(100):
                if (self.root/"child").exists() and (self.root/"child").read_text():
                    break
                time.sleep(.05)
            job.cancel()
        self.assertFalse(job.is_alive())
        child = int((self.root/"child").read_text())
        for _ in range(40):
            stat = Path(f"/proc/{child}/stat")
            if not stat.exists() or stat.read_text().split()[2] == "Z":
                return
            time.sleep(.05)
        self.fail("El proceso hijo sigue activo")

    def test_interface_opens_while_the_trainer_is_still_installing(self):
        """Orchestration only: installers, Drive and the server are replaced by stand-ins in a temporary folder."""
        import base64, hashlib, threading
        from contextlib import contextmanager
        output = io.StringIO()
        events, release, ns = [], threading.Event(), self.ns
        payload = empaquetar.bundle()
        real_path = Path
        def fake_path(value):
            return self.root if value == "/content" else real_path(value)
        def installer(stage, command, base, env, interval=15, watch=None):
            events.append(stage)
        def trainer(base, app, envdir, uv, env, watch):
            release.wait(10)
            events.append("trainer")
        class Login(io.StringIO):
            def close(self):
                self.sent = self.getvalue()
        class Server:
            stdin = Login()
            def wait(self):
                return 0
        @contextmanager
        def server(command, cwd, env, *, send_login=False):
            events.append("server")
            messages = ns["queue"].Queue()
            messages.put("* Running on public URL: https://abc123.gradio.live")
            messages.put(None)
            release.set()
            yield Server(), messages
        def mount(path):
            events.append("drive")
            (self.root/"drive/MyDrive").mkdir(parents=True)
        with patch.dict(ns, {"Path":fake_path, "stream_install":installer, "install_trainer":trainer,
                             "monitored_process":server, "drive":types.SimpleNamespace(mount=mount)}), \
                patch.object(ns["shutil"], "which", return_value="nvidia-smi"), redirect_stdout(output):
            ns["start_studio"](base64.b64encode(payload), hashlib.sha256(payload).hexdigest())
        self.assertIn("drive", events)
        self.assertLess(events.index("4/6 · Instalar Gradio y gallery-dl"), events.index("server"))
        self.assertLess(events.index("server"), events.index("trainer"))
        password = Server.stdin.sent.strip()
        self.assertGreaterEqual(len(password), 12)
        shown = output.getvalue()
        self.assertRegex(shown, r"\n   https://abc123\.gradio\.live\n")  # Alone in its line, so Colab makes a clean link.
        self.assertIn("Clave:    " + password, shown)
        self.assertEqual(list(self.root.rglob("Anima-acceso-*")), [])
