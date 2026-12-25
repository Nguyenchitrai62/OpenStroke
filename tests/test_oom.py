"""F385: a window that does not fit saves memory for its own step only."""
import torch

from openstroke.engine import oom
from openstroke.models import lean
from openstroke.models.openstroke51 import effective_grad_ckpt, set_auto_grad_ckpt


def _levels(monkeypatch, *start, times=3):
    monkeypatch.delenv(lean.LEAN_ENV, raising=False), monkeypatch.delenv("OPENSTROKE_GRAD_CKPT", raising=False)
    said = []
    return oom.MemoryLevels(said.append, *start, times=times), said


def test_one_dense_window_does_not_slow_the_rest(monkeypatch):
    try:
        lv, said = _levels(monkeypatch, "norm", "0")
        assert lv.step_down("forward", for_good=False) and (lv.lean, effective_grad_ckpt()) == ("1", "0")
        assert lv.step_down("forward", for_good=False) and (lv.lean, effective_grad_ckpt()) == ("1", "light")
        lv.step_done()
        assert (lv.lean, effective_grad_ckpt()) == ("norm", "0") and lv.count == 1      # one step, however many levels
        assert all("for this step only" in s for s in said)
        lv.step_done()
        lv.step_down("forward", for_good=False), lv.step_done()
        lv.step_down("forward", for_good=False), lv.step_done()                         # the third time it stays
        assert "slower from now on" in said[-1] and (lv.lean, effective_grad_ckpt()) == ("1", "0")
    finally:
        set_auto_grad_ckpt(None), lean.set_auto_lean(None)


def test_backward_and_warm_up_step_down_for_good_until_nothing_is_left(monkeypatch):
    try:
        lv, said = _levels(monkeypatch, "1", "0")
        assert [lv.step_down("backward") for _ in range(4)] == [True, True, True, False]
        lv.step_done()
        assert effective_grad_ckpt() == "max" and len(said) == 3
    finally:
        set_auto_grad_ckpt(None), lean.set_auto_lean(None)


def test_outputs_of_a_stopped_forward_are_dropped():
    m = torch.nn.Sequential(torch.nn.Linear(2, 2))
    m[0].last_h, m[0].last_edge, m[0].last_scale, m[0].other = torch.ones(3), (torch.ones(2), 1), 2.0, torch.ones(1)
    oom.free(m)
    assert m[0].last_h is None and m[0].last_edge is None and m[0].last_scale == 2.0 and m[0].other is not None
