import tempfile
import subprocess
import sys
import unittest
from pathlib import Path

import speedup
from speedup import GIB, Pace


class Card:
    """A 14.6 GiB card with a model that behaves like the estimate, times ``cost``."""

    def __init__(self, cost=1.0, used=5 * GIB):
        self.cost, self.used, self.top, self.now = cost, used, used, 0.0

    def mem_get_info(self):
        return 14.6 * GIB - self.used, 15 * GIB

    def memory_reserved(self):
        return self.used

    memory_allocated = memory_reserved

    def max_memory_allocated(self):
        return self.top

    def reset_peak_memory_stats(self):
        self.top = self.used

    def synchronize(self):
        pass

    def step(self, pace, tokens, blocks=28, slow=1.0):
        kept = pace.next(tokens, 1, blocks)
        self.top = self.used + 4e-4 * GIB * tokens + kept * self.cost * speedup.block_bytes(tokens, 1)
        self.now += tokens / 1000 * (1 - .3 * kept / blocks * slow)
        return kept


class SpeedTests(unittest.TestCase):
    def run_steps(self, card, tokens, count=60, slow=1.0, accumulation=1):
        said = []
        pace = Pace(card, accumulation, clock=lambda: card.now, say=said.append)
        kept, peaks = [], []
        for step in range(count):
            kept.append(card.step(pace, tokens[step % len(tokens)], slow=slow))
            peaks.append(card.top)
        return pace, kept, peaks, said

    def test_starts_as_before_then_uses_the_free_memory_and_compares(self):
        pace, kept, peaks, said = self.run_steps(Card(), [2304])
        self.assertEqual(kept[:10], [0] * 10)
        self.assertTrue(0 < kept[10] < kept[11] <= 28)
        self.assertLess(max(peaks), 14.6 * GIB)
        self.assertEqual(len(said), 1)
        self.assertRegex(said[0], r"de 2\.30 a 1\.\d\d s por step \(\d\d % menos\)")

    def test_the_memory_limit_holds_when_blocks_cost_more_and_sizes_mix(self):
        for cost in (.8, 1, 1.4, 1.9):
            for tokens in ([1024], [4096], [1024, 4096, 2304], [16384, 1024]):
                with self.subTest(cost=cost, tokens=tokens):
                    self.assertLess(max(self.run_steps(Card(cost), tokens)[2]), 14.6 * GIB)

    def test_stays_as_before_without_room_or_gain(self):
        for card, slow, text in ((Card(used=13.5 * GIB), 1, "no sobra VRAM"), (Card(), -1, "no acelera")):
            pace, kept, _, said = self.run_steps(card, [2304], slow=slow)
            self.assertEqual(kept[-1], 0)
            self.assertIn(text, said[0])

    def test_the_first_measure_includes_an_optimizer_step(self):
        self.assertEqual(self.run_steps(Card(), [1024], accumulation=6)[1][:15], [0] * 15)

    def test_a_sample_or_a_lack_of_memory_does_not_spoil_the_measure(self):
        card = Card()
        pace, kept, _, said = self.run_steps(card, [2304])
        card.top = 14 * GIB
        pace.forget()
        self.assertEqual(card.step(pace, 2304), kept[-1])
        pace.say = said.append
        pace.ran_out()
        self.assertLess(card.step(pace, 2304), kept[-1])

    def test_the_wrapper_keeps_the_flag_from_the_fork(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            (repo / "library").mkdir()
            (repo / "library" / "__init__.py").touch()
            (repo / "library" / "train_util.py").touch()
            (repo / "torch.py").write_text("class cuda:\n    is_available = staticmethod(lambda: False)\n", encoding="utf-8")
            (repo / "anima_train_network.py").write_text("import sys; print(sys.argv[1:])\n", encoding="utf-8")
            wrapper = Path(speedup.__file__).with_name("run_trainer.py")
            done = subprocess.run([sys.executable, str(wrapper), str(repo / "anima_train_network.py"), "--seed", "1", speedup.FLAG],
                                  capture_output=True, text=True, check=True)
        self.assertEqual(done.stdout.strip(), "['--seed', '1']")


if __name__ == "__main__":
    unittest.main()
