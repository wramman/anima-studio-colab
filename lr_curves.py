"""Schedulers with warm restarts, for the trainer and for the curve of the interface.

Every cycle has its own warmup and starts at 90 % of the previous one. torch is imported only by the
trainer: the interface runs without it.
"""
import math

DECAY = .9


def cycle_plan(total, cycles, ratio):
    """Steps of a cycle and of its warmup."""
    size = max(1, total // cycles)
    return size, min(size - 1, round(size * ratio))


def factor(shape, step, total, cycles, ratio):
    """Fraction of the learning rate at a step."""
    size, warm = cycle_plan(total, cycles, ratio)
    cycle = min(step // size, cycles - 1)  # The steps left over by the division end the last cycle.
    step -= cycle * size
    if step < warm:
        return DECAY ** cycle * step / warm
    left = max(0, 1 - (step - warm) / (size - warm))
    if shape == "rex":
        left = left / (.1 + .9 * left)
    else:
        left = .5 * (1 - math.cos(math.pi * left))
    return DECAY ** cycle * left


def _scheduler(shape, optimizer, total, cycles, warmup):
    from torch.optim.lr_scheduler import LambdaLR
    return LambdaLR(optimizer, lambda step: factor(shape, step, total, cycles, warmup))


def Rex(optimizer, total, cycles=1, warmup=0.0):
    return _scheduler("rex", optimizer, total, cycles, warmup)


def CosineWarmRestarts(optimizer, total, cycles=1, warmup=0.0):
    return _scheduler("cosine_warm_restarts", optimizer, total, cycles, warmup)


def give_total(train_util):
    """Pass the real number of steps, which the fork only knows after grouping the images by size."""
    original = train_util.get_scheduler_fix

    def get_scheduler(args, optimizer, num_processes):
        if (args.lr_scheduler_type or "").startswith(__name__ + "."):
            args.lr_scheduler_args = [*(args.lr_scheduler_args or []), f"total={args.max_train_steps * num_processes}"]
        return original(args, optimizer, num_processes)

    train_util.get_scheduler_fix = get_scheduler
