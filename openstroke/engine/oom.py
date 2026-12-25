"""What training does when a window does not fit the GPU: save memory for that window, then go back to the fast settings (F385).

One dense window in ~4 000 used to leave the whole rest of the run at the slowest level (T4: 10.4 -> 12.9 s a step)."""
from __future__ import annotations

import gc
import os

import torch

from ..models.lean import LEAN_ENV, set_auto_lean
from ..models.openstroke51 import effective_grad_ckpt, set_auto_grad_ckpt

NEXT = {"0": "light", "light": "1", "1": "max"}


def drop_kept_outputs(model) -> None:
    """The ``last_*`` tensors a stopped forward left on the modules hold its whole graph: without this the retry has less room."""
    for m in model.modules():
        for k, v in vars(m).items():
            if k.startswith("last_") and v is not None and not isinstance(v, (bool, int, float, str)):
                setattr(m, k, None)


class MemoryLevels:
    """``lean`` / ``ckpt``: the settings of the run. ``step_down`` leaves them for the current step (``for_good=False``) or the rest of the
    run; the third step that needs it makes it permanent, since every retry costs a forward."""

    def __init__(self, say, lean: str, ckpt: str, times: int = 3):
        self.say, self.lean, self.ckpt, self.times = say, lean, ckpt, times
        self.base = (lean, ckpt)
        self.count, self.lowered = 0, False
        set_auto_lean(lean)
        set_auto_grad_ckpt(ckpt)

    def _set(self, lean: str, ckpt: str) -> None:
        self.lean, self.ckpt = lean, ckpt
        set_auto_lean(lean)
        set_auto_grad_ckpt(ckpt)

    def step_down(self, where: str, for_good: bool = True) -> bool:
        """One level less memory. False: nothing left to give up."""
        cur = effective_grad_ckpt()
        if self.lean != "1" and not os.environ.get(LEAN_ENV):     # first give up the settings that trade memory for speed
            what, level = "saving memory in the link blocks", ("1", self.ckpt)
        elif (nxt := NEXT.get(cur)) is None:
            return False
        else:
            what, level = f"grad_ckpt={cur} -> {nxt}", (self.lean, nxt)
        if not for_good and not self.lowered:
            self.count += 1
        self.lowered = True
        for_good = for_good or self.count >= self.times
        self._set(*level)
        if for_good:
            self.base = level
        self.say(f"WARNING: CUDA OOM during {where}: {what}, " + ("slower from now on" if for_good else
                 f"for this step only ({self.count} of {self.times} before it stays)"))
        return True

    def step_done(self) -> None:
        """After an optimizer step: back to the settings of the run."""
        if self.lowered:
            self.lowered = False
            self._set(*self.base)


def free(model) -> None:
    """Call it outside the ``except`` block: inside it the traceback still holds the failed forward."""
    drop_kept_outputs(model)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
