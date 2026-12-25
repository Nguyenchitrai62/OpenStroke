"""Closed-polygon proposals of several pages at once (OpenStroke69).

Building the candidate faces of a page is exact CAD geometry on one CPU core: up to 15 s on a page with many objects, while the network
needs about 1 s. ``PolyPool`` runs that part in worker processes; the head then scores the faces on the GPU in the calling process, page
by page and in order. The result is the one ``run_poly_v68_page`` gives on its own.
"""

from __future__ import annotations

import os
from concurrent.futures import Future, ProcessPoolExecutor

import numpy as np

#: links kept in saved score files: at least one end with this stroke probability (the others join two background strokes, 99 % of them)
LINK_KEEP_P = 0.003
_PAGE: dict = {}   # last pages read by a worker (validation scores the same pages every epoch)


def keep_links(prob: np.ndarray, pairs: np.ndarray, logits: np.ndarray, p_min: float = LINK_KEEP_P) -> tuple[np.ndarray, np.ndarray]:
    """Links with a stroke the model gives any chance; ``pairs`` index ``prob``. Shrinks ``all_scores.npz`` about ten times."""
    if not len(pairs):
        return pairs, logits
    m = np.maximum(prob[pairs[:, 0]], prob[pairs[:, 1]]) >= p_min
    return pairs[m], logits[m]


def _page(path: str):
    from ..relabel import page_segments_of

    got = _PAGE.get(path)
    if got is None:
        with np.load(path, allow_pickle=True) as z:
            segs = page_segments_of(z)
            n = len(segs.shape_offsets) - 1
            curved = (z["op_counts"][:, 1] > 0) if "op_counts" in z.files else np.zeros(n, dtype=bool)
            attrs = {k: z[k] for k in ("width", "stroke_rgb", "type_code") if k in z.files}
        got = (segs, curved, attrs if len(attrs) == 3 else None)
        while len(_PAGE) >= 4:
            _PAGE.pop(next(iter(_PAGE)))
        _PAGE[path] = got
    return got


def propose_page_v69(segs, prob, curved, edges, length, attrs, center_xy, prop_thr: float, max_polys: int):
    """(polygons, is_open, graph) of one page: everything ``predict_poly_v69`` does before the network."""
    from ..poly_brep_v69 import build_poly_brep_graph_v69, propose_with_candidate_edges_v69

    polys, is_open, picked, rescued, is_rescue = propose_with_candidate_edges_v69(
        segs, prob, curved, thr=prop_thr, edges=edges, edges_are_probs=True, length=length, attrs=attrs,
        allow_open_corridors=True, use_promote_dash=True, use_f261=True, max_polys=max_polys,
    )
    if not polys:
        return [], is_open, None
    return polys, is_open, build_poly_brep_graph_v69(
        polys, is_open, segs, picked, curved, center_xy=center_xy, n_shapes=len(prob), rescued=rescued, is_rescue=is_rescue)


def _job(path: str, index, prob, pairs, link_p, center_xy, prop_thr: float, max_polys: int):
    segs, curved, attrs = _page(path)
    full = np.zeros(max(len(segs.shape_offsets) - 1, int(index.max()) + 1), np.float32)
    full[index] = prob
    edges = (index[pairs], link_p) if pairs is not None else None
    return propose_page_v69(segs, full, curved, edges, segs.shape_length().astype(np.float64), attrs, center_xy, prop_thr, max_polys)


def _start_worker() -> None:
    os.environ["OPENSTROKE_SIDE_WORKER"] = "0"   # every core already has a page
    os.environ["CUDA_VISIBLE_DEVICES"] = ""   # geometry only
    os.environ["OPENSTROKE_GEOM_THREADS"] = "1"   # one core per page


class PolyPool:
    """``submit`` a page's stroke scores, ``finish`` with the network on the calling process. ``workers=0``: everything in ``finish``."""

    def __init__(self, workers: int | None = None):
        self.workers = min(16, (os.cpu_count() or 2) - 2) if workers is None else int(workers)
        self._ex: ProcessPoolExecutor | None = None

    def submit(self, model, page, prob, escore) -> Future | None:
        """None when the page has to be done in ``finish`` (other heads, no page file, too few cores)."""
        if self.workers < 2 or getattr(model, "poly_head_v69", None) is None or not getattr(page, "npz_path", None) or not len(page):
            return None
        if self._ex is None:
            import multiprocessing as mp

            for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                os.environ.setdefault(k, "1")
            # spawn: the parent already runs CUDA and threads, which a fork would copy half-way
            self._ex = ProcessPoolExecutor(self.workers, mp_context=mp.get_context("spawn"), initializer=_start_worker)
        from ..poly_brep_v69 import POLY69_PROP_THR

        pairs = link_p = None
        if escore is not None and len(escore[0]):
            pairs = np.asarray(escore[0], np.int32)
            link_p = (1.0 / (1.0 + np.exp(-np.clip(np.asarray(escore[1], np.float64), -20.0, 20.0)))).astype(np.float32)
        xy = np.asarray(page.xy, np.float64)
        return self._ex.submit(_job, str(page.npz_path), np.asarray(page.index), np.asarray(prob, np.float32), pairs, link_p,
                               (xy.min(axis=0) + xy.max(axis=0)) * 0.5, POLY69_PROP_THR, 2500)

    def finish(self, job: Future | None, model, page, prob, oprob, h_info, escore, device) -> dict:
        from .trainer import run_poly_v68_page

        return run_poly_v68_page(model, page, prob, oprob, h_info, escore, device, proposals=job.result() if job is not None else None)

    def run(self, model, pages, probs, oprobs, h_infos, escores, device) -> list[dict]:
        """``run_poly_v68_page`` of every page, in order. A ``None`` page gives ``None``."""
        at = lambda xs, i: xs[i] if xs else None  # noqa: E731
        jobs = [self.submit(model, p, probs[i], at(escores, i)) if p is not None else None for i, p in enumerate(pages)]
        return [None if p is None else self.finish(jobs[i], model, p, probs[i], at(oprobs, i), at(h_infos, i), at(escores, i), device)
                for i, p in enumerate(pages)]

    def close(self) -> None:
        if self._ex is not None:
            self._ex.shutdown(wait=False, cancel_futures=True)
            self._ex = None
