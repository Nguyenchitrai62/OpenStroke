"""OpenStroke52: end-contact completion. OpenStroke51 with its rescue channel opened to how the missed sides actually touch.

Research card: ``docs/OPENSTROKE52_POLY.md`` (hypothesis ``H187``, finding ``F284``).

F284 (research/probes/object_completeness_probe.py, Val13, 0 GPU): E155 / E164 leave 10.8 % / 12.1 % of the GT objects partial (some
member shapes picked, some not). Of the missed members, 79 % are short (< 0.35 x the object's longest member), 84-87 % have an end on
a picked member's body (end-to-end, corner or T, <= 2.5 pt), but only 35-41 % touch end to end and only 38-44 % share the picked
members' visual style. OpenStroke51 lets belief flow only along ``same visual layer_1 AND end-to-end touch`` links: 17-19 % of the
missed members. In the link graph (g3) 58 % of the missed members have a link to a picked member of their object (endpoint 34 %,
dash gap 24 %, tee 47 %).

OpenStroke52 changes one thing in the network, the channel the OpenStroke51 rescue blocks read (``Layer1EndpointBlock`` channel A,
``Layer1BeliefRefiner`` two-end belief):

- **end slots** (``a_i_end0/1``, ``a_j_end0/1``): end ``e`` of stroke ``i`` is in contact with ``j`` when that end lies on ``j``'s
  polyline (true endpoints, ``exact_endpoints_from_pts``; within 2.5 pt) or OpenStroke51 already gave the link that end slot
  (end-to-end / dash gap). A message from ``j`` reaches only the end of ``i`` that touches ``j``: a cap teed into a wall hears the
  wall, the wall does not hear the cap (nor the hatch lines ending on it, which diluted the walls in OpenStroke51's tee channel).
- **any visual style**: style is no longer a gate; it stays a learned input (``geo_l1`` same/near layer_1 in the attention keys, and
  the affinity ``a_ij`` that weights every belief message, supervised by ``l1_affinity_loss``).
- channel B (different-style endpoint) folds into A; the tee channel keeps the links with no end slot (crossings, body contacts).
  The leave-one-out EP-CC keeps OpenStroke51's strict same-layer_1 rule (no bleed through mixed-style contacts).

Training side (same hypothesis): belief masking also hides the short members of GT objects (the missed caps) on top of OpenStroke51's
wall / instance drops, so the refiner sees the error it must fix.

Same parameters and names as OpenStroke51 (a v51 checkpoint loads verbatim; from E155 every new projection is zero-init, so Step 0
equals E155). Activation recompute of the per-link blocks is on in training (F284 VRAM, ``grad_ckpt_on``).
"""
from __future__ import annotations

import torch

from .openstroke49 import _ep_to_polyline_min
from .openstroke51 import (
    _CLOSED_ENDS_I,
    OPENSTROKE51_ARCH,
    Layer1BeliefRefiner,
    OpenStroke51,
    directed_junction_geometry_v51,
    exact_endpoints_from_pts,
)

#: Architecture switches defining OpenStroke52 in ``openstroke.models.ARCHS``.
OPENSTROKE52_ARCH = {**OPENSTROKE51_ARCH, "contact_v52": True}

#: End-on-polyline contact distance (pt), as the F284 probe.
CONTACT_TOL = 2.5
#: Short member of a GT object (belief masking): shorter than this share of the object's longest member, as the F284 probe.
SHORT_SHARE = 0.35


@torch.no_grad()
def end_contacts(b: dict, i: torch.Tensor, j: torch.Tensor, x_raw: torch.Tensor, *, tol: float = CONTACT_TOL,
                 chunk: int | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(i_end0, i_end1, j_end0, j_end1) of every link: that true endpoint of the stroke lies within ``tol`` of the other stroke's
    polyline ``[ep0, pts[1:-1], ep1]``. Closed shapes (``closed_ends``) have no free end: their slots stay False. Reversal-invariant
    (swaps end 0 / end 1) and dihedral-invariant (distances only)."""
    B, N = b["mask0"].shape
    BN = B * N
    E = i.numel()
    dev = i.device
    if E == 0:
        z = torch.zeros(0, device=dev, dtype=torch.bool)
        return z, z, z, z
    if chunk is None:
        chunk = 131072 if dev.type == "cuda" else 32768
    xy = b["xy0"].reshape(BN, 2).float()
    pts = b["pts"].reshape(BN, -1, 2).float()
    xr = x_raw.reshape(BN, -1).float()
    ep0, ep1 = exact_endpoints_from_pts(xy, pts, xr)
    P = pts.shape[1]
    poly = torch.cat([ep0[:, None, :], xy[:, None, :] + pts[:, 1:-1, :], ep1[:, None, :]], dim=1) if P >= 3 else torch.stack([ep0, ep1], 1)
    free = xr[:, _CLOSED_ENDS_I] <= 0.5
    out = [torch.zeros(E, device=dev, dtype=torch.bool) for _ in range(4)]
    for s0 in range(0, E, chunk):
        ii, jj = i[s0:s0 + chunk], j[s0:s0 + chunk]
        pj, pi = poly[jj], poly[ii]
        out[0][s0:s0 + chunk] = (_ep_to_polyline_min(ep0[ii], pj)[0] <= tol) & free[ii]
        out[1][s0:s0 + chunk] = (_ep_to_polyline_min(ep1[ii], pj)[0] <= tol) & free[ii]
        out[2][s0:s0 + chunk] = (_ep_to_polyline_min(ep0[jj], pi)[0] <= tol) & free[jj]
        out[3][s0:s0 + chunk] = (_ep_to_polyline_min(ep1[jj], pi)[0] <= tol) & free[jj]
    return tuple(out)


@torch.no_grad()
def directed_junction_geometry_v52(b: dict, i: torch.Tensor, j: torch.Tensor, kind: torch.Tensor, x_raw: torch.Tensor, *,
                                   style: bool = True):
    """OpenStroke51 geometry (``geo6``, ``geo_ext6``, ``geo_dir4``, ``geo_l1`` unchanged) + OpenStroke52 end-contact channels."""
    geo6, geo_ext6, geo_dir4, geo_l1, ep_meta = directed_junction_geometry_v51(b, i, j, kind, x_raw, style=style)
    if i.numel() == 0:
        e = torch.zeros(0, device=i.device, dtype=torch.bool)
        ep_meta.update(chan_a=e, chan_b=e, chan_t=e, a_i_end0=e, a_i_end1=e, a_j_end0=e, a_j_end1=e)
        return geo6, geo_ext6, geo_dir4, geo_l1, ep_meta
    # only links whose nearest endpoint-to-polyline distance (geo_l1[:, 4] = log1p(d_poly_true) / 4) is within the contact distance
    # can have an end slot: the rest are skipped (same result, F289 speed)
    if "d_i0" in ep_meta:   # per-end endpoint-to-polyline distances already measured by the v51 geometry (same polylines)
        B, N = b["mask0"].shape
        free = x_raw.reshape(B * N, -1)[:, _CLOSED_ENDS_I].float() <= 0.5
        ci0 = (ep_meta["d_i0"] <= CONTACT_TOL) & free[i]
        ci1 = (ep_meta["d_i1"] <= CONTACT_TOL) & free[i]
        cj0 = (ep_meta["d_j0"] <= CONTACT_TOL) & free[j]
        cj1 = (ep_meta["d_j1"] <= CONTACT_TOL) & free[j]
    else:
        cand = torch.expm1(4.0 * geo_l1[:, 4].float()) <= CONTACT_TOL + 0.01
        ci0 = torch.zeros_like(cand)
        ci1, cj0, cj1 = ci0.clone(), ci0.clone(), ci0.clone()
        ci = torch.nonzero(cand, as_tuple=False).flatten()
        if ci.numel():
            r = end_contacts(b, i[ci], j[ci], x_raw)
            ci0[ci], ci1[ci], cj0[ci], cj1[ci] = r
    is_ep = ep_meta["is_ep_touch"]
    # OpenStroke51's end slots of its endpoint / dash-gap links stay (a dash gap is longer than the contact distance)
    a_i0 = ci0 | (is_ep & ep_meta["i_end0"])
    a_i1 = ci1 | (is_ep & ep_meta["i_end1"])
    a_j0 = cj0 | (is_ep & ep_meta["j_end0"])
    a_j1 = cj1 | (is_ep & ep_meta["j_end1"])
    chan_a = a_i0 | a_i1 | a_j0 | a_j1
    ep_meta.update(
        chan_a=chan_a,
        chan_b=torch.zeros_like(chan_a),
        chan_t=~chan_a,
        a_i_end0=a_i0, a_i_end1=a_i1, a_j_end0=a_j0, a_j_end1=a_j1,
    )
    return geo6, geo_ext6, geo_dir4, geo_l1, ep_meta


class Layer1BeliefRefinerV52(Layer1BeliefRefiner):
    """OpenStroke51's refiner (same parameters) whose training-only belief masking also hides short GT object members (F284)."""

    short_window_p = 0.35   # share of windows where short members are hidden
    short_drop_p = 0.60     # share of the short members of those windows

    @torch.no_grad()
    def _apply_belief_masking(self, b0, b, sid, S):
        b_in, sid_eff, S_eff = super()._apply_belief_masking(b0, b, sid, S)
        if self.belief_mask_p <= 0.0 or "oinst" not in b or b["oinst"] is None:
            return b_in, sid_eff, S_eff
        B, N = b0.shape
        dev = b0.device
        oinst = b["oinst"].to(torch.int64)
        L = b["length"].float()
        pos = (b["label"] > 0) & (b["mask0"] > 0) & (oinst >= 0)
        if not bool(pos.any()):
            return b_in, sid_eff, S_eff
        stride = int(oinst.max().clamp(min=0)) + 2
        key = torch.where(pos, oinst + 1 + torch.arange(B, device=dev)[:, None] * stride, torch.zeros_like(oinst)).reshape(-1)
        n_key = B * stride + 1
        lmax = torch.zeros(n_key, device=dev).scatter_reduce(0, key, torch.where(pos.reshape(-1), L.reshape(-1), 0.0),
                                                              reduce="amax", include_self=True)
        cnt = torch.zeros(n_key, device=dev).index_add_(0, key, pos.reshape(-1).float())
        short = pos & ((L < SHORT_SHARE * lmax[key].reshape(B, N)) & (cnt[key].reshape(B, N) >= 2))
        win = (torch.rand(B, device=dev) < self.short_window_p)[:, None]
        drop = short & win & (torch.rand((B, N), device=dev) < self.short_drop_p)
        fake_neg = -4.5 + 4.0 * torch.rand((B, N), device=dev, dtype=torch.float32)
        return torch.where(drop, fake_neg, b_in), sid_eff, S_eff


class OpenStroke52(OpenStroke51):
    """OpenStroke51 + end-contact rescue channel (any visual style, end on the other stroke's polyline) + short-member masking."""

    def __init__(self, n_features: int, *args, contact_v52: bool = True, **kwargs):
        super().__init__(n_features, *args, **kwargs)
        self.contact_v52 = bool(contact_v52)
        if self.contact_v52 and self.belief_refiner is not None:
            old = self.belief_refiner
            new = Layer1BeliefRefinerV52(dim=old.dim, morph_dim=old.morph_dim, steps=old.steps, sv_iters=old.sv_iters,
                                         belief_mask_p=old.belief_mask_p)
            new.load_state_dict(old.state_dict())
            self.belief_refiner = new
        self.config.update(arch="openstroke52-poly", contact_v52=self.contact_v52)

    def _junction_geometry(self, b: dict, links):
        if not self.contact_v52:
            return super()._junction_geometry(b, links)
        return directed_junction_geometry_v52(b, links[0], links[1], links[2], b["x"], style=self.edge_style)
