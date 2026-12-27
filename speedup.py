"""«Velocidad automática»: use the free VRAM of the GPU to compute the blocks of Anima only once.

The trainer always runs with gradient checkpointing, which saves VRAM by computing every block twice. Here the
last blocks keep their activations instead, as many as fit. The gradients are the same, so the LoRA is too.
Each run starts with a few steps as before, to measure their time and memory, and then compares.
"""
import statistics
import time

FLAG = "--studio_speed"  # From trainer.py to run_trainer.py, which removes it: the fork does not know it.
GIB = 2**30
# Memory that a block keeps for the backward pass: per token and per image. Measured with the fork's own model
# at full width (rank 32, FP16 with the residual stream in FP32): 0.135 GiB at 512 px and 0.50 GiB at 1024 px.
PER_TOKEN, PER_IMAGE = 1.19e-4 * GIB, .013 * GIB
RESERVE = 1.0 * GIB  # Left free for fragmentation and for what the estimate does not cover.
WARMUP, TIMED = 2, 8  # Steps left out of the comparison and steps timed, before and after.


def block_bytes(tokens, images):
    return PER_TOKEN * tokens + PER_IMAGE * images


class Pace:
    """Decides, before each training step, how many blocks keep their activations."""

    def __init__(self, cuda, accumulation=1, clock=time.perf_counter, say=print):
        self.cuda, self.clock, self.say = cuda, clock, say
        # The optimizer takes its memory in its first step, so the first measure must include one.
        self.warmup = max(WARMUP, accumulation + 1)
        self.stage, self.count = "before", 0
        self.times = {"before": [], "after": []}
        self.fixed = 0.0  # Peak per token with every block computed twice, over what is always in memory.
        self.factor = 1.0  # Measured cost of a block compared with the estimate.
        self.last = None  # Tokens, images, blocks kept, start time and memory at the start of the previous step.
        self.reserve, self.peak, self.kept, self.total = RESERVE, 0, 0, 0
        self.summary = ""

    def limit(self):
        free, _ = self.cuda.mem_get_info()
        return free + self.cuda.memory_reserved()

    def next(self, tokens, images, total):
        """Called when a step starts. Returns how many blocks keep their activations in it."""
        timing = self.stage != "done"
        if timing:
            self.cuda.synchronize()
        now = self.clock()
        self._learn(now)
        kept = 0 if self.stage == "before" else self._fit(tokens, images, total)
        if self.stage == "after" and not self.count:
            kept //= 2  # The first time, to measure the real cost of a block before using all the room.
        self.kept, self.total = max(self.kept, kept), total
        self.cuda.reset_peak_memory_stats()
        self.last = (tokens, images, kept, now, self.cuda.memory_allocated())
        return kept

    def _learn(self, now):
        if self.last is None:
            return
        tokens, images, kept, started, base = self.last
        peak = self.cuda.max_memory_allocated()
        self.peak = max(self.peak, peak)
        if self.stage == "off":
            return
        if not kept:
            self.fixed = max(self.fixed, (peak - base) / tokens)
        else:
            cost = (peak - base - self.fixed * tokens) / (kept * block_bytes(tokens, images))
            # Rises at once and never falls below the estimate: running out of memory would stop the training.
            self.factor = max(self.factor, cost)
        if self.stage == "done":
            return
        self.count += 1
        if self.count > self.warmup:
            self.times[self.stage].append((now - started) / tokens)
        if self.count >= self.warmup + TIMED:
            self.count = 0
            self.stage = {"before": "after", "after": "done"}[self.stage]
            if self.stage == "done":
                self._compare(tokens)

    def _fit(self, tokens, images, total):
        if self.stage == "off":
            return 0
        room = self.limit() - self.reserve - self.cuda.memory_allocated() - self.fixed * tokens
        return max(0, min(total, int(room / (self.factor * block_bytes(tokens, images)))))

    def _compare(self, tokens):
        before, after = (statistics.median(self.times[name]) * tokens for name in ("before", "after"))
        if not self.kept:
            self.stage = "off"
            self.summary = "Velocidad automática: no sobra VRAM con esta resolución y este batch. Se entrena como siempre."
        elif after >= before:
            self.stage = "off"
            self.summary = f"Velocidad automática: no acelera aquí ({before:.2f} s por step antes, {after:.2f} s después). Se entrena como siempre."
        else:
            self.summary = (f"Velocidad automática: de {before:.2f} a {after:.2f} s por step ({100 * (1 - after / before):.0f} % menos), "
                            f"con {self.kept} de {self.total} bloques acelerados. Pico de VRAM: {self.peak / GIB:.1f} de {self.limit() / GIB:.1f} GB.")
        self.say(self.summary)

    def forget(self):
        """Something else used the GPU, such as a sample: the step before it is not measured."""
        self.last = None

    def ran_out(self):
        """A step did not fit: leave more memory free from now on."""
        self.reserve += 1.5 * GIB
        self.forget()
        self.say("Velocidad automática: faltó VRAM en un step. Se repite y se reduce el número de bloques acelerados.")


def install(models, torch, accumulation=1):
    """Choose the blocks at the start of every training step of the fork's Anima model."""
    pace = Pace(torch.cuda, accumulation, say=lambda text: print("\n" + text, flush=True))
    original = models.Anima.forward

    def forward(self, x, *rest, **kwargs):
        first = self.blocks[0]
        if not getattr(self, "_studio_checkpointing", False):
            if not (first.gradient_checkpointing and not first.cpu_offload_checkpointing
                    and not first.unsloth_offload_checkpointing and not self.blocks_to_swap):
                return original(self, x, *rest, **kwargs)
            self._studio_checkpointing = True
        if not (self.training and torch.is_grad_enabled()):  # Samples keep nothing for a backward pass.
            pace.forget()
            return original(self, x, *rest, **kwargs)
        images, total = x.shape[0], len(self.blocks)
        tokens = images * x.shape[2] * (x.shape[-2] // self.patch_spatial) * (x.shape[-1] // self.patch_spatial)

        def run(kept):
            # The last blocks: the backward pass starts there and frees them before it computes the others again.
            for index, block in enumerate(self.blocks):
                block.gradient_checkpointing = index < total - kept
            return original(self, x, *rest, **kwargs)

        kept = pace.next(tokens, images, total)
        if not kept:
            return run(0)
        random = torch.get_rng_state(), torch.cuda.get_rng_state()
        try:
            return run(kept)
        except torch.OutOfMemoryError:
            pass  # Outside this block, the error no longer holds the tensors of the failed attempt.
        pace.ran_out()
        torch.cuda.empty_cache()
        torch.set_rng_state(random[0])
        torch.cuda.set_rng_state(random[1])
        return run(0)

    models.Anima.forward = forward
    return pace
