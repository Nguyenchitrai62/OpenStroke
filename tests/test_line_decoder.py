"""Tests for openstroke.line_decoder (FIRE & PLUMBING direct vector-to-pipe-line decoding, 0 layers)."""
from types import SimpleNamespace

import numpy as np

from openstroke.line_decoder import decode_lines, score_lines_length


def _segs(rows):
    arr = np.asarray(rows, np.float64).reshape(-1, 4)
    return SimpleNamespace(seg=arr, owner=np.arange(len(arr), dtype=np.int64))


def test_dashed_pipe_merges_and_t_junction_splits_cleanly():
    # Horizontal trunk dashed into 3 segments (gap=10pt each): (0,0)-(30,0), (40,0)-(70,0), (80,0)-(110,0)
    # Vertical branch meeting trunk at (55,0)-(55,40) -> must split trunk into 2 halves + produce 1 Tee!
    segs = _segs([
        [0, 0, 30, 0],
        [40, 0, 70, 0],
        [80, 0, 110, 0],
        [55, 0, 55, 40],
        [200, 200, 220, 200],  # background stroke (prob 0.1 -> ignored)
    ])
    prob = np.array([0.9, 0.9, 0.9, 0.9, 0.1])
    out = decode_lines(segs, prob, thr=0.5, mode="fire", gap=12.0)
    assert len(out["lines"]) == 3   # left trunk (0..55), right trunk (55..110), vertical branch (55,0..40)
    fittings = [f["shape_name"] for f in out["fittings"]]
    assert fittings == ["Tee"]

    gt = [{"vertices": [[0, 0], [55, 0]]}, {"vertices": [[55, 0], [110, 0]]}, {"vertices": [[55, 0], [55, 40]]}]
    sc = score_lines_length(out["lines"], gt)
    assert sc["f2"] == 1.0 and sc["precision"] == 1.0 and sc["recall"] == 1.0


def test_x_crossing_is_not_split_and_elbow_is_detected():
    # Two pipes crossing in X (no endpoint at intersection -> NOT split, NOT a Cross)
    # Plus an L-bend at (100, 0) -> 1 Elbow!
    segs = _segs([
        [0, 20, 40, 20],      # horizontal crossing
        [20, 0, 20, 40],      # vertical crossing
        [80, 0, 100, 0],      # elbow arm 1
        [100, 0, 100, 25],    # elbow arm 2
        [100, 25, 100, 26.2], # tiny 1.2pt dangling tick -> pruned (< MIN_STUB)
    ])
    prob = np.ones(5)
    out = decode_lines(segs, prob, thr=0.5, mode="plumbing")
    assert len(out["lines"]) == 4   # 2 crossing lines (uncut!) + 2 elbow arms; tiny tick pruned
    fittings = [f["shape_name"] for f in out["fittings"]]
    assert fittings == ["Elbow"]


def test_plumbing_wide_dash_gaps_up_to_20pt_bridge_cleanly():
    segs = _segs([
        [0, 0, 15, 0],
        [33, 0, 48, 0],   # 18 pt gap!
        [66, 0, 81, 0],   # 18 pt gap!
    ])
    prob = np.ones(3)
    out = decode_lines(segs, prob, thr=0.5, mode="plumbing")
    assert len(out["lines"]) == 1
    assert abs(out["lines"][0]["length"] - 81.0) < 0.1


def test_short_1_8pt_dashes_near_corner_merge_without_collapsing():
    """F234: 1.8pt dashes (shorter than NODE_TOL=2.0) approaching a 90-deg corner must bridge cleanly and not collapse."""
    segs = _segs([
        [0.0, 0.0, 1.8, 0.0],
        [2.7, 0.0, 4.5, 0.0],
        [5.4, 0.0, 7.2, 0.0],
        [8.1, 0.0, 9.9, 0.0],
        [9.9, 0.0, 9.9, 1.8],
        [9.9, 2.7, 9.9, 4.5],
        [9.9, 5.4, 9.9, 7.2],
        [0.0, 0.0, 0.2, 0.1],   # tiny 0.22pt chamfer dot must NOT block dash merge
    ])
    out = decode_lines(segs, np.ones(8), thr=0.5, mode="fire")
    lens = sorted(round(l["length"], 1) for l in out["lines"])
    assert lens == [7.2, 9.9]
    assert [f["shape_name"] for f in out["fittings"]] == ["Elbow"]


def test_filled_double_wall_pipe_collapses_to_centerline():
    """F234: two opposite edges of a 1.8pt thick filled pipe average to exact centerline (not outer wall)."""
    segs = _segs([
        [0.0, 0.0, 100.0, 0.0],
        [0.0, 1.8, 100.0, 1.8],
    ])
    out = decode_lines(segs, np.ones(2), thr=0.5, mode="fire")
    assert len(out["lines"]) == 1
    v = out["lines"][0]["vertices"]
    assert abs(v[0][1] - 0.9) < 0.05 and abs(v[1][1] - 0.9) < 0.05


def test_thin_line_counts_and_summarize_lines(tmp_path):
    """F234: object_eval.thin_line_counts scores collinear pipe-length F2 on fire/plumbing npz without SQLite."""
    from types import SimpleNamespace

    from openstroke.object_eval import line_f2, summarize_lines, thin_line_counts

    npz = tmp_path / "doc1_p0001_gt1.npz"
    segs = np.array([[0.0, 0.0, 50.0, 0.0], [55.0, 0.0, 100.0, 0.0], [0.0, 50.0, 40.0, 50.0]], dtype=np.float32)
    np.savez(npz, segments=segs, shape_offsets=np.array([0, 1, 2, 3], np.int32), label=np.array([1, 1, 0], np.uint8))
    page = SimpleNamespace(stem="doc1_p0001_gt1", mode="fire", index=np.array([2, 0, 1], np.int64))
    # Permuted token order: shape 2 -> 0.1, shape 0 -> 0.9, shape 1 -> 0.9
    cnt = thin_line_counts(page, np.array([0.1, 0.9, 0.9]), 0.5, npz)
    assert cnt is not None
    f2_val, prec, rec = line_f2(cnt)
    assert f2_val > 0.999 and prec > 0.999 and rec > 0.999
    s = summarize_lines({"doc1_p0001_gt1": cnt}, {"doc1_p0001_gt1": "fire:gt"})
    assert s["fire:gt"]["f2"] == 1.0 and s["all"]["gt_len"] == 100.0


def test_decode_fire_network_3class_and_closed_perimeter_pruning():
    """FIRE 3-class post-processing preserves main/branch classes & fittings and prunes isolated closed 0-leaf frames."""
    from openstroke.line_decoder import decode_fire_network

    segs = _segs([
        # Real sprinkler network: horizontal main trunk (0..100, y=0) + vertical branch off Tee at x=50 + elbow at x=100
        [0.0, 0.0, 100.0, 0.0],       # 0: main trunk
        [50.0, 0.0, 50.0, 40.0],      # 1: branch off Tee
        [100.0, 0.0, 100.0, 30.0],    # 2: main elbow turn
        # Isolated closed 200x100 site-boundary frame far away (600 pt perimeter, pure main, 0 branches, 0 leaf nodes)
        [300.0, 300.0, 500.0, 300.0], # 3
        [500.0, 300.0, 500.0, 400.0], # 4
        [500.0, 400.0, 300.0, 400.0], # 5
        [300.0, 400.0, 300.0, 300.0], # 6
        # Background stroke
        [0.0, 200.0, 50.0, 200.0],    # 7
    ])
    cls_prob = np.array([
        [0.05, 0.90, 0.05],  # 0: main
        [0.05, 0.10, 0.85],  # 1: branch
        [0.05, 0.88, 0.07],  # 2: main
        [0.05, 0.92, 0.03],  # 3: frame main FP
        [0.05, 0.92, 0.03],  # 4: frame main FP
        [0.05, 0.92, 0.03],  # 5: frame main FP
        [0.05, 0.92, 0.03],  # 6: frame main FP
        [0.95, 0.03, 0.02],  # 7: other
    ], dtype=np.float32)
    prob = 1.0 - cls_prob[:, 0]
    length = np.array([100.0, 40.0, 30.0, 200.0, 100.0, 200.0, 100.0, 50.0], dtype=np.float64)

    out = decode_fire_network(segs, prob, cls_prob, length, thr=0.30, class_names=("other", "main", "branch"))
    assert out["dropped_loops"] == 1
    assert out["counts"]["main"] == 3   # split trunk (0..50, 50..100) + main elbow arm (100,0..30)
    assert out["counts"]["branch"] == 1
    assert out["counts"].get("Tee") == 1 and out["counts"].get("Elbow") == 1
    assert abs(out["lengths"]["main"] - 130.0) < 0.2
    assert abs(out["lengths"]["branch"] - 40.0) < 0.2
    # Frame strokes (3..6) and background (7) must have cls == 0 and inst == -1
    assert np.all(out["cls"][3:] == 0) and np.all(out["inst"][3:] == -1)
    assert out["cls"][0] == 1 and out["cls"][1] == 2 and out["cls"][2] == 1

    # Negative page (all below threshold) -> clean empty response
    empty = decode_fire_network(segs, np.zeros(8), cls_prob, length, thr=0.30)
    assert empty["lines"] == [] and empty["fittings"] == [] and empty["dropped_loops"] == 0


def test_decode_fire_network_v2_hysteresis_and_2core_ring_smoothing():
    """FIRE Post-Proc v2 recovers weak bridging strokes [0.10, thr) and closes majority-main 2-core rings without leaking to perpendicular walls."""
    from openstroke.line_decoder import decode_fire_network

    segs = _segs([
        # 120x80 main ring with 3 confident main sides + 1 weak-main/branch-flipped top gap + 1 branch drop + 1 perpendicular wall (weak)
        [0.0, 0.0, 120.0, 0.0],       # 0: bottom main (conf)
        [120.0, 0.0, 120.0, 80.0],    # 1: right main (conf)
        [0.0, 80.0, 0.0, 0.0],        # 2: left main (conf)
        [0.0, 80.0, 60.0, 80.0],      # 3: top-left weak bridge (p=0.18 < 0.30, bridges node (0,80) & (60,80)!)
        [60.0, 80.0, 120.0, 80.0],    # 4: top-right mislabeled branch (p_main=0.25, p_branch=0.65)
        [120.0, 40.0, 160.0, 40.0],   # 5: real sprinkler branch sticking out right (leaf -> MUST stay branch!)
        [60.0, 0.0, 60.0, -50.0],     # 6: perpendicular weak wall touching bottom main (p=0.18 -> MUST NOT be rescued!)
    ])
    cls_prob = np.array([
        [0.05, 0.90, 0.05],  # 0: main
        [0.05, 0.90, 0.05],  # 1: main
        [0.05, 0.90, 0.05],  # 2: main
        [0.82, 0.14, 0.04],  # 3: weak bridge p=0.18 (rescued by hysteresis!)
        [0.10, 0.25, 0.65],  # 4: ring gap mislabeled branch (repaired to main by 2-core / main-bridge!)
        [0.05, 0.05, 0.90],  # 5: leaf branch (stays branch!)
        [0.82, 0.09, 0.09],  # 6: perpendicular weak wall (stays dropped!)
    ], dtype=np.float32)
    prob = 1.0 - cls_prob[:, 0]
    length = np.array([120.0, 80.0, 80.0, 60.0, 60.0, 40.0, 50.0], dtype=np.float64)

    out = decode_fire_network(
        segs, prob, cls_prob, length, thr=0.30, class_names=("other", "main", "branch"),
        hysteresis=True, smooth_topo=True,
    )
    assert out["dropped_loops"] == 0   # has real branch -> NOT dropped!
    assert out["cls"][3] == 1          # weak bridge rescued AND classified main!
    assert out["cls"][4] == 1          # ring/bridge segment repaired from branch -> main!
    assert out["cls"][5] == 2          # leaf branch stays branch!
    assert out["cls"][6] == 0          # perpendicular weak wall NOT rescued!
    assert abs(out["lengths"]["main"] - 400.0) < 0.5
    assert abs(out["lengths"]["branch"] - 40.0) < 0.5


def test_hvac_app_fire_logic_schema():
    """Web viewer backend run_logic() supports selectable post-processing systems (fire / plumbing / none) for any class set."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("hvac_app_test", Path(__file__).resolve().parents[1] / "app" / "hvac_app.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    try:
        segs = _segs([[0.0, 0.0, 80.0, 0.0], [40.0, 0.0, 40.0, 30.0]])
        cls_prob = np.array([[0.05, 0.90, 0.05], [0.05, 0.08, 0.87]], dtype=np.float32)
        job = {
            "doc": "d0", "page": 1,
            "data": {
                "prob": (1.0 - cls_prob[:, 0]).astype(np.float32),
                "cls_prob": cls_prob,
                "class_names": ["other", "main", "branch"],
                "segs": segs,
                "length": np.array([80.0, 30.0], dtype=np.float64),
            },
        }
        mod.DOCS["d0"] = {"name": "test.pdf", "dir": str(mod.WORK)}
        mod.APP["info"] = {"is_multiclass": True, "is_object_model": False, "class_names": ["other", "main", "branch"]}
        # Default post_system is 'none' (user picks HVAC / FIRE / PLUMBING explicitly)
        res_def = mod.run_logic(job, 0.30)
        assert res_def["kind"] == "none" and res_def["objects"] == 0

        res = mod.run_logic(job, 0.30, system="fire")
        assert res["kind"] == "line" and res["system"] == "fire"
        assert res["objects"] == 3 and res["fittings_count"] == 1
        assert res["counts"]["main"] == 2 and res["counts"]["branch"] == 1 and res["counts"]["Tee"] == 1
        assert len(res["lines"]) == 3 and len(res["fittings"]) == 1
        assert res["classes"] == ["other", "main", "branch"]

        # Selectable plumbing mode works even on custom class names (model-agnostic)
        job["data"]["class_names"] = ["other", "cold", "hot"]
        res_p = mod.run_logic(job, 0.30, system="plumbing")
        assert res_p["kind"] == "line" and res_p["system"] == "plumbing"
        assert res_p["counts"]["cold"] == 2 and res_p["counts"]["hot"] == 1

        # Selectable none mode disables post-processing cleanly
        res_n = mod.run_logic(job, 0.30, system="none")
        assert res_n["kind"] == "none" and res_n["objects"] == 0
    finally:
        import shutil
        shutil.rmtree(mod.WORK, ignore_errors=True)


def test_v3_auto_accept_style_elbow_midspan_tee_dash_gap_and_guards():
    """FIRE Post-Proc v3 auto-accepts same-style dash-gap, 90-deg elbow, mid-span Tee & filled ribbon,
    while blocking different-style walls, 4th-harmonic circles, and isolated low-conf FP anchor growth."""
    import math
    from openstroke.line_decoder import decode_fire_network

    # Build a 16-segment circle of radius 15pt centered at (50, 15) touching (50, 0)
    circle_segs = []
    for k in range(16):
        a0 = 2.0 * math.pi * k / 16.0
        a1 = 2.0 * math.pi * (k + 1) / 16.0
        circle_segs.append([50.0 + 15.0 * math.cos(a0), 15.0 + 15.0 * math.sin(a0),
                            50.0 + 15.0 * math.cos(a1), 15.0 + 15.0 * math.sin(a1)])

    rows = [
        [0.0, 0.0, 100.0, 0.0],     # 0: confident red trunk anchor (main)
        [100.0, 0.0, 100.0, 40.0],  # 1: confident red elbow arm (makes anchor component n_segs >= 2!)
        [110.0, 0.0, 150.0, 0.0],   # 2: missing same-style collinear dash across 10pt gap (prob=0.05 -> RESCUE)
        [150.0, 0.0, 150.0, 35.0],  # 3: missing same-style 90-deg elbow at end of rescued dash (prob=0.05 -> RESCUE)
        [50.0, 0.0, 50.0, -40.0],   # 4: missing same-style mid-span Tee branch (prob=0.05 -> RESCUE)
        [30.0, 0.0, 30.0, -50.0],   # 5: thin black architectural wall touching mid-span (prob=0.08 -> BLOCK!)
        [0.0, 0.0, -40.0, 0.0],     # 6: filled red main ribbon (tc=2, w=0.0) touching trunk (prob=0.04 -> RESCUE!)
        [400.0, 400.0, 440.0, 400.0],  # 7: isolated weak FP seed (prob=0.35 -> NOT trusted anchor!)
        [440.0, 400.0, 480.0, 400.0],  # 8: same-style neighbor of isolated FP seed (prob=0.06 -> MUST NOT GROW!)
    ] + circle_segs                 # 9: 16-seg red coverage circle touching (50,0) (prob=0.06 -> BLOCK by coh4!)

    owners = [0, 1, 2, 3, 4, 5, 6, 7, 8] + [9] * 16
    segs = SimpleNamespace(seg=np.asarray(rows, np.float64), owner=np.asarray(owners, np.int64))
    n_sh = 10
    cls_prob = np.array([
        [0.05, 0.90, 0.05],  # 0: conf main
        [0.05, 0.85, 0.10],  # 1: conf main
        [0.95, 0.04, 0.01],  # 2: weak dash gap
        [0.95, 0.01, 0.04],  # 3: weak elbow
        [0.95, 0.01, 0.04],  # 4: weak midspan tee
        [0.92, 0.04, 0.04],  # 5: thin black wall
        [0.96, 0.035, 0.005],# 6: filled red ribbon
        [0.65, 0.10, 0.25],  # 7: isolated FP seed (p=0.35)
        [0.94, 0.02, 0.04],  # 8: neighbor of FP seed (p=0.06)
        [0.94, 0.03, 0.03],  # 9: coverage circle (p=0.06)
    ], dtype=np.float32)
    prob = 1.0 - cls_prob[:, 0]
    dxy = segs.seg[:, 2:4] - segs.seg[:, 0:2]
    sl = np.hypot(dxy[:, 0], dxy[:, 1])
    length = np.bincount(segs.owner, weights=sl, minlength=n_sh)
    attrs = {
        "type_code": np.array([0, 0, 0, 0, 0, 0, 2, 0, 0, 0], dtype=np.int8),
        "stroke_rgb": np.array([
            [1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0],
            [0, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0],
        ], dtype=np.float32),
        "fill_rgb": np.array([
            [1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0],
            [0, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0],
        ], dtype=np.float32),
        "width": np.array([0.8, 0.8, 0.8, 0.8, 0.8, 0.15, 0.0, 0.8, 0.8, 0.8], dtype=np.float32),
    }

    out = decode_fire_network(
        segs, prob, cls_prob, length, thr=0.30, class_names=("other", "main", "branch"), attrs=attrs,
        hysteresis=True,
    )
    assert out["cls"][2] > 0, "Collinear dash across 10pt gap must be auto-accepted"
    assert out["cls"][3] > 0, "90-deg same-style elbow off rescued dash must be auto-accepted"
    assert out["cls"][4] > 0, "Mid-span same-style Tee branch must be auto-accepted"
    assert out["cls"][6] > 0, "Same-color filled ribbon touching stroked pipe must be auto-accepted"
    assert out["cls"][5] == 0, "Different-style perpendicular wall must NOT be rescued"
    assert out["cls"][8] == 0, "Isolated low-confidence FP must NOT seed auto-accept growth"
    assert out["cls"][9] == 0, "16-segment circle must be rejected by 4th-harmonic coherence guard"


def test_v3_class_barrier_and_contributed_length_weighting():
    """Giant multi-segment main shapes must NOT contaminate inline touching branches via shape-total length weighting."""
    from openstroke.line_decoder import decode_fire_network

    # Shape 0 is a giant 4-segment main path (1,000pt total) ending collinearly at (100, 0)
    # Shape 1 is a 40pt branch continuing collinearly from (100, 0) to (140, 0)
    rows = [
        [0.0, 0.0, 100.0, 0.0],       # shape 0 seg 0
        [0.0, 0.0, 0.0, 300.0],       # shape 0 seg 1
        [0.0, 300.0, 300.0, 300.0],   # shape 0 seg 2
        [300.0, 300.0, 300.0, 0.0],   # shape 0 seg 3
        [100.0, 0.0, 140.0, 0.0],     # shape 1: collinear inline branch continuation!
    ]
    segs = SimpleNamespace(seg=np.asarray(rows, np.float64), owner=np.array([0, 0, 0, 0, 1], np.int64))
    cls_prob = np.array([[0.01, 0.98, 0.01], [0.01, 0.01, 0.98]], dtype=np.float32)
    prob = 1.0 - cls_prob[:, 0]
    length = np.array([1000.0, 40.0], dtype=np.float64)

    out = decode_fire_network(segs, prob, cls_prob, length, thr=0.30, class_names=("other", "main", "branch"))
    assert out["cls"][0] == 1 and out["cls"][1] == 2
    assert abs(out["lengths"]["branch"] - 40.0) < 0.2
    assert abs(out["lengths"]["main"] - 1000.0) < 0.5
    # Straight 180-deg main->branch transition must NOT emit a spurious Elbow at (100, 0)
    elbow_pts = [f["point"] for f in out["fittings"] if f["shape_name"] == "Elbow"]
    assert not any(abs(p[0] - 100.0) < 1.0 and abs(p[1] - 0.0) < 1.0 for p in elbow_pts)


def test_v3_virtual_valve_gap_2core_ring_and_collinear_chain_bridge():
    """Virtual valve-gap (<= 8pt) closes 2-core hydraulic ring mains without synthesizing fake geometry,
    and collinear multi-edge main-to-main chain bridges repair split mains while preserving exact Oracle."""
    from openstroke.line_decoder import decode_fire_network

    # 120x80 ring main (3 sides main = 280/395 = 71% >= 60%) with a 5pt open valve gap at top-center (57.5..62.5, y=80);
    # top-left + top-right are uncertain misclassified branch (pM=0.18, pB=0.72 -> ratio=0.25 >= 0.10).
    # Plus 3 leaf sprinkler branches hanging off the ring -> MUST stay branch!
    # Plus a horizontal 2-edge uncertain branch chain (pM=0.28, pB=0.64 -> ratio=0.44 >= 0.30) split by a Tee between two main stubs.
    segs = _segs([
        [0.0, 0.0, 120.0, 0.0],       # 0: bottom main (120)
        [120.0, 0.0, 120.0, 80.0],    # 1: right main (80)
        [0.0, 0.0, 0.0, 80.0],        # 2: left main (80)
        [0.0, 80.0, 57.5, 80.0],      # 3: top-left uncertain branch (57.5) -- 5pt valve gap to #4!
        [62.5, 80.0, 120.0, 80.0],    # 4: top-right uncertain branch (57.5)
        [40.0, 0.0, 40.0, -35.0],     # 5: leaf branch 1
        [80.0, 0.0, 80.0, -35.0],     # 6: leaf branch 2
        [0.0, 40.0, -35.0, 40.0],     # 7: leaf branch 3
        # Collinear 2-edge chain bridge from (120, 40) -> (180, 40) -> (240, 40) -> main stub (240, 40..90)
        [120.0, 40.0, 180.0, 40.0],   # 8: chain edge 1 (uncertain branch)
        [180.0, 40.0, 240.0, 40.0],   # 9: chain edge 2 (uncertain branch)
        [180.0, 40.0, 180.0, 10.0],   # 10: intermediate Tee leaf branch (MUST stay branch!)
        [240.0, 40.0, 240.0, 90.0],   # 11: far main anchor
    ])
    cls_prob = np.array([
        [0.05, 0.90, 0.05],  # 0: main
        [0.05, 0.90, 0.05],  # 1: main
        [0.05, 0.90, 0.05],  # 2: main
        [0.10, 0.18, 0.72],  # 3: ring gap -> main
        [0.10, 0.18, 0.72],  # 4: ring gap -> main
        [0.05, 0.01, 0.94],  # 5: leaf branch
        [0.05, 0.01, 0.94],  # 6: leaf branch
        [0.05, 0.01, 0.94],  # 7: leaf branch
        [0.08, 0.28, 0.64],  # 8: chain edge 1 -> main
        [0.08, 0.28, 0.64],  # 9: chain edge 2 -> main
        [0.05, 0.01, 0.94],  # 10: Tee leaf branch
        [0.05, 0.90, 0.05],  # 11: far main anchor
    ], dtype=np.float32)
    prob = 1.0 - cls_prob[:, 0]
    length = np.hypot(segs.seg[:, 2] - segs.seg[:, 0], segs.seg[:, 3] - segs.seg[:, 1])

    out = decode_fire_network(
        segs, prob, cls_prob, length, thr=0.30, class_names=("other", "main", "branch"),
        hysteresis=False, smooth_topo=True,
    )
    for idx_m in (0, 1, 2, 3, 4, 8, 9, 11):
        assert out["cls"][idx_m] == 1, f"Edge {idx_m} should be promoted to main"
    for idx_b in (5, 6, 7, 10):
        assert out["cls"][idx_b] == 2, f"Leaf branch {idx_b} must stay branch"

    # Exact Oracle check: when GT branch has p_main == 0.0, ZERO GT branch edges may ever flip!
    gt_y = np.array([1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1], dtype=np.int64)
    oh = np.zeros((len(gt_y), 3), dtype=np.float32)
    oh[np.arange(len(gt_y)), gt_y] = 1.0
    ora = decode_fire_network(segs, np.ones(len(gt_y)), oh, length, thr=0.50, class_names=("other", "main", "branch"))
    assert np.array_equal(ora["cls"], gt_y)


def test_v3_postprocess_lines_extracts_visual_style_layer_free():
    """postprocess_lines automatically extracts visual style (0 PDF layers) from payload shapes for style-verified auto-accept."""
    from openstroke.line_decoder import postprocess_lines

    pay = {
        "shapes": [
            {"items": [["l", [0.0, 0.0], [100.0, 0.0]]], "type": "s", "width": 0.9, "color": [1.0, 0.0, 0.0]},
            {"items": [["l", [100.0, 0.0], [100.0, 40.0]]], "type": "s", "width": 0.9, "color": [1.0, 0.0, 0.0]},
            {"items": [["l", [50.0, 0.0], [50.0, -35.0]]], "type": "s", "width": 0.9, "color": [1.0, 0.0, 0.0]},
            {"items": [["l", [25.0, 0.0], [25.0, -45.0]]], "type": "s", "width": 0.15, "color": [0.0, 0.0, 0.0]},
        ]
    }
    raw = {
        "path": "test.json", "arch": "openstroke46", "n_shapes": 4, "kept": 4, "threshold": 0.30,
        "format": "dense",
        "prob": [0.95, 0.95, 0.05, 0.08],
        "valid": [True, True, True, True],
        "cls_prob": [[0.05, 0.90, 0.05], [0.05, 0.85, 0.10], [0.95, 0.01, 0.04], [0.92, 0.04, 0.04]],
        "class_names": ["other", "main", "branch"],
    }
    out = postprocess_lines(pay, raw, thr=0.30, mode="fire", hysteresis=True)
    assert out["cls"][2] > 0, "Same-style weak branch must be auto-accepted via payload visual style"
    assert out["cls"][3] == 0, "Different-style thin black wall must be rejected"


def test_v4_zero_kink_trunk_and_non_transitive_recompute_fittings():
    """v4 M1: T-junction snapping never tilts straight CAD trunks perpendicular to their axis, and
    _recompute_fittings uses radius-bounded non-collapsing nodes (no transitive mega-node collapse)."""
    from openstroke.line_decoder import _recompute_fittings, decode_fire_network

    # Horizontal main trunk at exact y=100.0 with two vertical branches stopping 0.9pt below (y=100.9)
    # Plus two adjacent short 1.8pt stubs at x=50 and x=51.8 (must NOT transitively merge into 1 node)
    rows = [
        [0.0, 100.0, 200.0, 100.0],    # 0: straight horizontal trunk
        [60.0, 100.9, 60.0, 140.0],    # 1: vertical branch 0.9pt below trunk
        [140.0, 100.9, 140.0, 140.0],  # 2: vertical branch 0.9pt below trunk
    ]
    segs = _segs(rows)
    cls_prob = np.array([
        [0.02, 0.95, 0.03],
        [0.02, 0.03, 0.95],
        [0.02, 0.03, 0.95],
    ], dtype=np.float32)
    out = decode_fire_network(segs, 1.0 - cls_prob[:, 0], cls_prob, np.array([200.0, 39.1, 39.1]), thr=0.30)
    # Every decoded main sub-segment must stay strictly horizontal at y=100.0 (zero perpendicular kink!)
    main_lns = [ln for ln in out["lines"] if ln["pipe_class"] == "main"]
    assert len(main_lns) == 3
    for ln in main_lns:
        assert abs(ln["vertices"][0][1] - 100.0) < 1e-3 and abs(ln["vertices"][1][1] - 100.0) < 1e-3
    assert [f["shape_name"] for f in out["fittings"]].count("Tee") == 2

    # Standalone _recompute_fittings must NOT collapse a chain of 1.8pt segments into 1 mega-node
    chain_lines = [
        {"vertices": [[0.0, 0.0], [1.8, 0.0]], "length": 1.8, "pipe_class": "branch"},
        {"vertices": [[1.8, 0.0], [1.8, 1.8]], "length": 1.8, "pipe_class": "branch"},
        {"vertices": [[1.8, 1.8], [3.6, 1.8]], "length": 1.8, "pipe_class": "branch"},
    ]
    _, fts = _recompute_fittings(chain_lines, snap_tol=2.0)
    assert len(fts) == 2 and all(f["shape_name"] == "Elbow" for f in fts)


def test_v4_chromatic_color_prior_and_line_level_foreign_color_pruning():
    """v4 M3+M4: On chromatic color-disjoint drawings (Magenta Main vs Red Branch), foreign-color black FP
    lines touching the pipe network are pruned WITHOUT dropping any Red/Magenta pipe, and chromatic
    Main/Branch colors resolve misclassified runs while staying 100% exact-Oracle safe."""
    from openstroke.line_decoder import decode_fire_network

    # Build a >= 2,500pt Red/Magenta sprinkler network + 2 mislabeled lines + 1 touching Black FP + background Black
    rows = [
        [0.0, 0.0, 800.0, 0.0],      # 0: Magenta confident main (800pt -> 80% of conf main anchors)
        [800.0, 0.0, 800.0, 200.0],  # 1: Magenta mislabeled branch (200pt -> must fix to main!)
        [100.0, 0.0, 100.0, 500.0],  # 2: Red confident branch (500pt)
        [200.0, 0.0, 200.0, 500.0],  # 3: Red confident branch (500pt)
        [500.0, 0.0, 500.0, 500.0],  # 4: Red confident branch (500pt)
        [300.0, 0.0, 300.0, 200.0],  # 5: Red mislabeled main (200pt -> must fix to branch!)
        [200.0, 250.0, 500.0, 250.0],# 6: Touching Black FP (300pt, p=0.55 -> MUST prune without dropping Red #3!)
    ] + [[0.0, 800.0 + k * 20.0, 2000.0, 800.0 + k * 20.0] for k in range(10)]  # 7..16: 20,000pt Black background (rho_black ~ 0)
    segs = _segs(rows)
    n = len(rows)
    cls_prob = np.zeros((n, 3), dtype=np.float32)
    cls_prob[:, 0] = 0.99
    cls_prob[0] = [0.02, 0.95, 0.03]  # Magenta main
    cls_prob[1] = [0.05, 0.10, 0.85]  # Magenta mislabeled branch
    cls_prob[2] = [0.02, 0.02, 0.96]  # Red branch
    cls_prob[3] = [0.02, 0.02, 0.96]  # Red branch
    cls_prob[4] = [0.02, 0.02, 0.96]  # Red branch
    cls_prob[5] = [0.05, 0.80, 0.15]  # Red mislabeled main
    cls_prob[6] = [0.45, 0.40, 0.15]  # Black FP touching Red #3
    prob = 1.0 - cls_prob[:, 0]
    length = np.hypot(segs.seg[:, 2] - segs.seg[:, 0], segs.seg[:, 3] - segs.seg[:, 1])
    rgb = np.zeros((n, 3), dtype=np.float32)
    rgb[0] = rgb[1] = [1.0, 0.0, 1.0]  # Magenta
    rgb[2] = rgb[3] = rgb[4] = rgb[5] = [1.0, 0.0, 0.0]  # Red
    attrs = {"type_code": np.zeros(n, np.int8), "stroke_rgb": rgb, "fill_rgb": rgb, "width": np.full(n, 0.5, np.float32)}

    out = decode_fire_network(
        segs, prob, cls_prob, length, thr=0.20, class_names=("other", "main", "branch"), attrs=attrs,
        style_prior=True,
    )
    assert out["cls"][0] == 1 and out["cls"][1] == 1, "Magenta pipes must resolve to main"
    assert out["cls"][2] == 2 and out["cls"][3] == 2 and out["cls"][4] == 2 and out["cls"][5] == 2, "Red pipes must resolve to branch (never dropped!)"
    assert out["cls"][6] == 0, "Touching low-rho Black FP on chromatic page must be pruned"

    # Exact Oracle check (p_target == 0.0 -> ZERO flips!)
    gt_y = np.array([1, 2, 2, 2, 2, 1] + [0] * (n - 6), dtype=np.int64)
    oh = np.zeros((n, 3), dtype=np.float32)
    oh[np.arange(n), gt_y] = 1.0
    ora = decode_fire_network(segs, (gt_y > 0).astype(float), oh, length, thr=0.50, attrs=attrs)
    assert np.array_equal(ora["cls"], gt_y)


def test_v4_short_sprinkler_drop_low_rho_wall_guard_and_single_shape_consistency():
    """v4 M2+M5+M6: Short 5pt sprinkler T-drop is rescued, long 120pt monochrome wall at p=0.10 is blocked on low-rho
    pages, filled-main parallel companion header promotes cleanly, and multi-segment polyline shape keeps one class."""
    from openstroke.line_decoder import decode_fire_network

    # 1. Monochrome low-rho page: 100pt trunk + 40pt elbow + 5pt short sprinkler T-drop (p=0.06 -> RESCUE!)
    #    + 120pt long perpendicular wall (p=0.10 -> BLOCK by low-rho wall guard!) + 5,000pt background walls (rho ~ 0.03)
    rows = [
        [0.0, 0.0, 100.0, 0.0],       # 0: confident pipe trunk
        [100.0, 0.0, 100.0, 40.0],    # 1: confident elbow arm
        [50.0, 0.0, 50.0, -5.0],      # 2: short 5pt sprinkler T-drop (p=0.06 -> RESCUE!)
        [30.0, 0.0, 30.0, -120.0],    # 3: long 120pt monochrome architectural wall (p=0.10 -> BLOCK!)
    ] + [[0.0, 400.0 + k * 20.0, 1000.0, 400.0 + k * 20.0] for k in range(5)]
    segs = _segs(rows)
    n = len(rows)
    cls_prob = np.zeros((n, 3), dtype=np.float32)
    cls_prob[:, 0] = 0.995
    cls_prob[0] = [0.02, 0.90, 0.08]
    cls_prob[1] = [0.02, 0.88, 0.10]
    cls_prob[2] = [0.94, 0.01, 0.05]   # p=0.06 short sprinkler drop
    cls_prob[3] = [0.90, 0.02, 0.08]   # p=0.10 long wall
    prob = 1.0 - cls_prob[:, 0]
    length = np.hypot(segs.seg[:, 2] - segs.seg[:, 0], segs.seg[:, 3] - segs.seg[:, 1])
    rgb = np.zeros((n, 3), dtype=np.float32)
    attrs = {"type_code": np.zeros(n, np.int8), "stroke_rgb": rgb, "fill_rgb": rgb, "width": np.full(n, 0.15, np.float32)}
    out = decode_fire_network(segs, prob, cls_prob, length, thr=0.20, attrs=attrs, hysteresis=True)
    assert out["cls"][2] > 0, "Short 5pt sprinkler drop at p=0.06 must be rescued"
    assert out["cls"][3] == 0, "Long 120pt monochrome wall at p=0.10 must be blocked on low-rho page"

    # 2. Filled-main parallel companion header + multi-segment single-shape consistency
    #    Shape 0 (tc=2 filled main ribbon, 250pt); Shape 1 (tc=0 solid stroked parallel companion 3.5pt away, uncertain pM=0.18, pB=0.81)
    #    Shape 2 (multi-segment polyline: 150pt parallel to main + 80pt tail -> BOTH segments must unify to main!)
    rows2 = [
        [0.0, 0.0, 250.0, 0.0],       # shape 0: filled main ribbon (tc=2)
        [0.0, 3.5, 250.0, 3.5],       # shape 1: parallel companion header 3.5pt away
        [0.0, -3.5, 150.0, -3.5],     # shape 2 seg 0: parallel to main (promoted!)
        [150.0, -3.5, 150.0, -83.5],  # shape 2 seg 1: tail of SAME polyline shape 2 -> must unify to main!
        [100.0, 0.0, 100.0, 60.0],    # shape 3: real perpendicular sprinkler branch -> MUST stay branch!
    ]
    segs2 = SimpleNamespace(seg=np.asarray(rows2, np.float64), owner=np.array([0, 1, 2, 2, 3], np.int64))
    cp2 = np.array([
        [0.01, 0.98, 0.01],  # 0: filled main
        [0.01, 0.18, 0.81],  # 1: uncertain parallel companion
        [0.01, 0.18, 0.81],  # 2: uncertain multi-seg polyline
        [0.01, 0.01, 0.98],  # 3: perpendicular branch
    ], dtype=np.float32)
    len2 = np.array([250.0, 250.0, 230.0, 60.0], dtype=np.float64)
    attrs2 = {
        "type_code": np.array([2, 0, 0, 0], np.int8),
        "stroke_rgb": np.zeros((4, 3), np.float32),
        "fill_rgb": np.zeros((4, 3), np.float32),
        "width": np.array([0.0, 1.0, 1.0, 1.0], np.float32),
    }
    out2 = decode_fire_network(segs2, 1.0 - cp2[:, 0], cp2, len2, thr=0.20, attrs=attrs2, hysteresis=False, smooth_topo=True)
    assert out2["cls"][0] == 1 and out2["cls"][1] == 1 and out2["cls"][2] == 1
    assert out2["cls"][3] == 2, "Perpendicular leaf branch must stay branch"
    # Verify BOTH segments of shape 2 (including the 80pt tail!) have pipe_class == 'main' in decoded lines
    sh2_lines = [ln for ln in out2["lines"] if 2 in ln["members"]]
    assert len(sh2_lines) >= 2 and all(ln["pipe_class"] == "main" for ln in sh2_lines)


def test_v5_pass_a_connected_guard_leader_fan_drop_and_x_crossing_rescue():
    """FIRE v5:
    1) Pass A preserves connected high-conf foreign-color pipe (max_p>=0.95 & deg>=1) while dropping low-score foreign FP;
    2) Pass C drops >=3 low-score >=35pt spokes inside <=28 deg cone + dangling <=20pt callout shelf;
    3) _extend_orthogonal_crossings rescues same-style chromatic X-crossings at p in [0.022, thr) + collinear tail.
    """
    from openstroke.line_decoder import decode_fire_network

    rows = [
        # Anchored Red main trunk >= 1500pt (chromatic dominant style)
        [0.0, 0.0, 1600.0, 0.0],       # 0: Red anchor (p=0.98)
        [1600.0, 0.0, 1600.0, 60.0],   # 1: Red anchor leg (p=0.98)
        # X-crossing same-style Red branch + reverse-T orthogonal pipe (both weak probs < 0.20)
        [800.0, -30.0, 800.0, 30.0],   # 2: Red X-crossing across anchor 0 mid-body (p=0.06 -> RESCUE!)
        [1570.0, 60.0, 1630.0, 60.0],  # 3: Red reverse-T hit mid-body by anchor 1 end (1600, 60) (p=0.05 -> RESCUE!)
        # Connected high-conf Black pipe touching Red trunk vs low-conf Black FP touching trunk
        [200.0, 0.0, 200.0, 50.0],     # 4: Black connected pipe p=0.96 -> MUST SURVIVE Pass A!
        [400.0, 0.0, 400.0, 50.0],     # 5: Black low-conf FP p=0.55 -> MUST DROP in Pass A!
        # Detached Red 3-spoke acute callout leader fan (cone = 16 deg <= 28 deg, score=0.45 < 0.75) + 15pt shelf
        [100.0, 300.0, 150.0, 308.8],  # 6: spoke 1 (~10 deg, 50.8pt)
        [100.0, 300.0, 150.0, 316.2],  # 7: spoke 2 (~18 deg, 52.6pt)
        [100.0, 300.0, 150.0, 324.4],  # 8: spoke 3 (~26 deg, 55.6pt)
        [150.0, 324.4, 165.0, 324.4],  # 9: 15pt callout shelf at outer tip of spoke 3
        # Black background walls so black stroke purity rho < 0.04
        [0.0, 600.0, 1500.0, 600.0],   # 10: background wall
        [0.0, 650.0, 1500.0, 650.0],   # 11: background wall
    ]
    segs = _segs(rows)
    n = len(rows)
    cls_prob = np.array([
        [0.02, 0.95, 0.03],  # 0
        [0.02, 0.95, 0.03],  # 1
        [0.94, 0.01, 0.05],  # 2: X-cross
        [0.95, 0.01, 0.04],  # 3: reverse-T
        [0.04, 0.04, 0.92],  # 4: Black p=0.96
        [0.45, 0.05, 0.50],  # 5: Black p=0.55
        [0.55, 0.05, 0.40],  # 6: spoke 1
        [0.55, 0.05, 0.40],  # 7: spoke 2
        [0.55, 0.05, 0.40],  # 8: spoke 3
        [0.55, 0.05, 0.40],  # 9: shelf
        [0.99, 0.005, 0.005],  # 10: bg
        [0.99, 0.005, 0.005],  # 11: bg
    ], dtype=np.float32)
    prob = 1.0 - cls_prob[:, 0]
    length = np.hypot(segs.seg[:, 2] - segs.seg[:, 0], segs.seg[:, 3] - segs.seg[:, 1])
    rgb = np.zeros((n, 3), dtype=np.float32)
    rgb[:4] = [1.0, 0.0, 0.0]
    rgb[6:10] = [1.0, 0.0, 0.0]
    attrs = {"type_code": np.zeros(n, np.int8), "stroke_rgb": rgb, "fill_rgb": rgb, "width": np.full(n, 0.5, np.float32)}

    out = decode_fire_network(segs, prob, cls_prob, length, thr=0.20, attrs=attrs, hysteresis=True)
    assert out["cls"][2] > 0 and out["cls"][3] > 0, "Both X-crossing and reverse-T same-style pipes must be rescued"
    assert out["cls"][4] > 0, "Connected high-conf pipe (max_p=0.96, deg>=1) must survive Pass A"
    assert out["cls"][5] == 0, "Low-score foreign-color FP must be dropped by Pass A"
    assert np.all(out["cls"][6:10] == 0), f"Acute leader fan spokes + shelf must all be dropped, got {out['cls'][6:10]}"


def _tri_ribbon(path, w):
    """CAD thick polyline (global width ``w``) exported as a fill of triangle pairs: 3 segments per triangle."""
    rows = []
    p = np.asarray(path, np.float64)
    for a, b in zip(p[:-1], p[1:]):
        d = (b - a) / np.hypot(*(b - a))
        n = np.array([-d[1], d[0]]) * (0.5 * w)
        a0, a1, b0, b1 = a + n - d * 0.5 * w, a - n - d * 0.5 * w, b + n + d * 0.5 * w, b - n + d * 0.5 * w
        for t in ((a0, b0, a1), (b0, b1, a1)):
            rows += [[*t[0], *t[1]], [*t[1], *t[2]], [*t[2], *t[0]]]
    return np.asarray(rows, np.float64)


def _page(shape_rows):
    from openstroke.geometry import PageSegments

    counts = [len(r) for r in shape_rows]
    off = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    seg = np.vstack(shape_rows).astype(np.float64)
    return PageSegments(seg=seg, owner=np.repeat(np.arange(len(counts)), counts), shape_offsets=off)


def test_fill_ribbon_ring_collapses_to_centerline_with_four_elbows():
    """F277: a filled thick-polyline ring (triangle pairs) decodes to 4 axis lines + 4 Elbows: no diagonals, ticks or Tees."""
    from openstroke.line_decoder import canonicalize_fill_ribbons, decode_fire_network

    ring = _tri_ribbon([[0, 0], [400, 0], [400, 13], [0, 13], [0, 0]], 0.54)
    drops = [np.array([[150, 0, 150, -60]], np.float64), np.array([[250, 13, 250, 70]], np.float64)]   # two stroked branches
    segs = _page([ring, *drops])
    tc = np.array([2, 0, 0], np.int8)
    canon, conv = canonicalize_fill_ribbons(segs, tc)
    assert conv.tolist() == [True, False, False]
    r = slice(canon.shape_offsets[0], canon.shape_offsets[1])
    total = float(np.hypot(canon.seg[r, 2] - canon.seg[r, 0], canon.seg[r, 3] - canon.seg[r, 1]).sum())
    assert abs(total - 2 * (400 + 13)) < 6.0   # centerline length, not the 2x wall perimeter
    attrs = {"stroke_rgb": np.zeros((3, 3)), "fill_rgb": np.zeros((3, 3)), "width": np.array([0.0, 0.36, 0.36]), "type_code": tc}
    cp = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    out = decode_fire_network(segs, np.ones(3), cp, thr=0.5, attrs=attrs)
    names = sorted(f["shape_name"] for f in out["fittings"])
    assert names == ["Elbow"] * 4 + ["Tee"] * 2
    assert sum(ln["pipe_class"] == "main" for ln in out["lines"]) == 6   # 4 sides, 2 of them split at the Tees
    for ln in out["lines"]:
        (x0, y0), (x1, y1) = ln["vertices"]
        assert min(abs(x1 - x0), abs(y1 - y0)) < 0.05   # axis-aligned, no triangle diagonal


def test_fill_ribbon_l_shape_and_non_ribbons_untouched():
    from openstroke.line_decoder import canonicalize_fill_ribbons, decode_lines

    ell = _tri_ribbon([[0, 0], [100, 0], [100, 60]], 2.0)
    blob = np.array([[0, 0, 10, 0], [10, 0, 10, 10], [10, 10, 0, 10], [0, 10, 0, 0]], np.float64) + 300.0   # 10x10 filled box
    back_forth = np.array([[500, 0, 560, 0], [560, 0, 500, 0], [500, 0, 500, 0]], np.float64)               # zero-area fill
    segs = _page([ell, blob, back_forth])
    tc = np.array([1, 1, 1], np.int8)
    _, conv = canonicalize_fill_ribbons(segs, tc)
    assert conv.tolist() == [True, False, False]
    out = decode_lines(segs, np.array([1.0, 0.0, 0.0]), thr=0.5, type_code=tc)
    assert len(out["lines"]) == 2 and [f["shape_name"] for f in out["fittings"]] == ["Elbow"]


def _ln(p, q, cls, pm, pb, mem):
    L = float(np.hypot(q[0] - p[0], q[1] - p[1]))
    return {"shape_name": "Line", "vertices": [list(p), list(q)], "length": L, "members": [mem], "_member_lengths": {mem: L},
            "pipe_class": cls, "class_id": 1 if cls == "main" else 2, "class_scores": {"main": pm, "branch": pb}}


def _ring_page(loop_pm):
    # big main ring 300x300, a 50 pt branch path off its right side, then a 100x100 branch loop
    sq = [(0, 0), (300, 0), (300, 300), (0, 300)]
    lines = [_ln(sq[i], sq[(i + 1) % 4], "main", 0.99, 0.01, i) for i in range(4)]
    lines.append(_ln((300, 150), (350, 150), "branch", loop_pm, 0.99, 4))
    lp = [(350, 100), (450, 100), (450, 200), (350, 200)]
    lines += [_ln(lp[i], lp[(i + 1) % 4], "branch", loop_pm, 0.99, 5 + i) for i in range(4)]
    # split the ring side and the loop side at the path's T-junctions
    lines[1] = _ln((300, 0), (300, 150), "main", 0.99, 0.01, 1)
    lines.append(_ln((300, 150), (300, 300), "main", 0.99, 0.01, 9))
    lines[8] = _ln((350, 200), (350, 150), "branch", loop_pm, 0.99, 8)
    lines.append(_ln((350, 150), (350, 100), "branch", loop_pm, 0.99, 10))
    return lines


def test_ring_closure_hybrid_keeps_confident_branch_loop_off_main_ring():
    """F277 + F339: a branch loop hanging off a big main ring is its own biconnected block; confident branches stay branch."""
    from openstroke.line_decoder import _smooth_fire_topology

    old = _ring_page(0.003)
    _smooth_fire_topology(old, ring_mode="core", ring_ratio=1e-4)
    assert sum(ln["pipe_class"] == "main" for ln in old[4:9]) >= 4          # legacy loose core mode flipped loop + path
    new = _ring_page(0.003)
    _smooth_fire_topology(new)
    assert all(ln["pipe_class"] == "branch" for ln in new[4:9] + new[10:])
    unsure = _ring_page(0.25)                                                # genuinely uncertain (pm/pb >= 0.20): promoted
    _smooth_fire_topology(unsure)
    assert sum(ln["pipe_class"] == "main" for ln in unsure[5:9]) >= 3


def test_ring_closure_hybrid_still_repairs_mislabeled_side_of_main_ring():
    """F339: repairs genuinely uncertain side of a >=60% main ring, while protecting confident 99.7% branch sides."""
    from openstroke.line_decoder import _smooth_fire_topology

    sq = [(0, 0), (300, 0), (300, 300), (0, 300)]
    lines = [_ln(sq[i], sq[(i + 1) % 4], "main", 0.99, 0.01, i) for i in range(4)]
    lines[2] = _ln(sq[2], sq[3], "branch", 0.15, 0.85, 2)                   # uncertain mislabeled side (ratio=0.176 >= 0.10)
    lines.append(_ln((150, 0), (150, -40), "branch", 0.01, 0.99, 7))
    lines.append(_ln((0, 150), (-40, 150), "branch", 0.01, 0.99, 8))
    _smooth_fire_topology(lines)
    assert lines[2]["pipe_class"] == "main"
    assert lines[4]["pipe_class"] == "branch" and lines[5]["pipe_class"] == "branch"

    # Confident branch side (pM=0.003, pB=0.99 -> ratio=0.003 << 0.10) must NOT be overridden!
    lines_conf = [_ln(sq[i], sq[(i + 1) % 4], "main", 0.99, 0.01, i) for i in range(4)]
    lines_conf[2] = _ln(sq[2], sq[3], "branch", 0.003, 0.99, 2)
    _smooth_fire_topology(lines_conf)
    assert lines_conf[2]["pipe_class"] == "branch"


def test_f339_parallel_dashed_pipes_never_collapse_or_spawn_fake_tees():
    """F339: Two parallel dashed branch pipes 1.56 pt apart (7. FP_page 16.pdf geometry) entering a filled main
    rectangle must remain strictly separate with clean Elbows (0 fake Tees, 0 deg-2 fragmentation, 0 branch->main flip)."""
    from openstroke.line_decoder import decode_fire_network

    def _dashes(p0, p1, dash=1.8, gap=0.9):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        v = p1 - p0
        L = float(np.hypot(v[0], v[1]))
        u = v / L
        out = []
        t = 0.0
        while t < L - 1e-4:
            t2 = min(L, t + dash)
            a, b = p0 + u * t, p0 + u * t2
            out.append([a[0], a[1], b[0], b[1]])
            t += dash + gap
        return out

    # Filled main rectangle at x=[953.4..1050], y=[1017.5..1023.6] (4 sides, tc=2)
    main_rows = [
        [953.4, 1017.5, 1050.0, 1017.5],
        [1050.0, 1017.5, 1050.0, 1023.6],
        [1050.0, 1023.6, 953.4, 1023.6],
        [953.4, 1023.6, 953.4, 1017.5],
    ]
    # Left parallel dashed branch (x=928.20): (915,1000.5)->(928.2,1000.5)->(928.2,1022.3)->(953.4,1022.3)
    # Right parallel dashed branch (x=929.76, dx=1.56pt!): (946.7,989.4)->(929.76,989.4)->(929.76,1018.9)->(953.4,1018.9)
    branch_rows = (
        _dashes((915.0, 1000.5), (928.20, 1000.5))
        + _dashes((928.20, 1000.5), (928.20, 1022.32))
        + _dashes((928.20, 1022.32), (953.4, 1022.32))
        + _dashes((946.74, 989.44), (929.76, 989.44))
        + _dashes((929.76, 989.44), (929.76, 1018.90))
        + _dashes((929.76, 1018.90), (953.4, 1018.90))
    )
    rows = main_rows + branch_rows
    n_m = len(main_rows)
    n_tot = len(rows)
    segs = _segs(rows)
    cp = np.zeros((n_tot, 3), dtype=np.float32)
    cp[:n_m] = [0.01, 0.98, 0.01]
    cp[n_m:] = [0.005, 0.010, 0.985]   # confident dashed branch!
    prob = 1.0 - cp[:, 0]
    L = np.hypot(segs.seg[:, 2] - segs.seg[:, 0], segs.seg[:, 3] - segs.seg[:, 1])
    tc = np.array([2] * n_m + [0] * (n_tot - n_m), dtype=np.int8)
    w = np.array([0.0] * n_m + [0.42] * (n_tot - n_m), dtype=np.float32)
    rgb = np.zeros((n_tot, 3), dtype=np.float32)
    attrs = {"type_code": tc, "stroke_rgb": rgb, "fill_rgb": rgb, "width": w}

    out = decode_fire_network(segs, prob, cp, L, thr=0.10, class_names=("other", "main", "branch"), mode="fire", attrs=attrs)
    # 1) ZERO branch strokes flipped to main!
    assert np.all(out["cls"][n_m:] == 2), "Confident dashed branches entering filled main must NEVER flip to main"
    # 2) Two strictly separate vertical branch lines at x=928.20 and x=929.76 (NO collapse to 928.98!)
    vert_b = [
        ln for ln in out["lines"]
        if ln["pipe_class"] == "branch"
        and abs(ln["vertices"][0][0] - ln["vertices"][1][0]) < 0.2
        and ln["length"] >= 15.0
    ]
    xs = sorted(round(ln["vertices"][0][0], 2) for ln in vert_b)
    assert len(vert_b) == 2 and abs(xs[0] - 928.20) < 0.1 and abs(xs[1] - 929.76) < 0.1, f"Parallel pipes collapsed: {vert_b}"
    # 3) Zero fake Tees along the two parallel vertical pipes (x < 945): only clean Elbows!
    par_tees = [f for f in out["fittings"] if f["shape_name"] == "Tee" and f["point"][0] < 945.0]
    assert len(par_tees) == 0, f"Unexpected fake Tees on parallel pipes: {par_tees}"


def test_f339_parallel_rack_preserved_while_exact_double_wall_collapses():
    """F339: 3 staggered parallel corridor rack pipes 1.1 pt apart stay 3 lines, while an exact double-wall stroked
    pipe (0.96 pt apart, identical endpoints) collapses cleanly to 1 centerline."""
    # Left group: 3 parallel rack pipes at x=100.0, 101.1, 102.2 with staggered top turns (distinct spans)
    rack = [
        [100.0, 0.0, 100.0, 40.0],
        [101.1, -5.0, 101.1, 40.0],
        [102.2, -15.0, 102.2, 40.0],
        [100.0, 0.0, 80.0, 0.0],
        [101.1, -5.0, 80.0, -5.0],
        [102.2, -15.0, 80.0, -15.0],
    ]
    # Right group: exact double-wall stroked pipe at x=300.0 and x=300.96 (identical y=[0..80])
    dwall = [
        [300.0, 0.0, 300.0, 80.0],
        [300.96, 80.0, 300.96, 0.0],
    ]
    segs = _segs(rack + dwall)
    out = decode_lines(segs, np.ones(len(rack) + len(dwall)), thr=0.5, mode="fire")
    rack_verts = [ln for ln in out["lines"] if 99.0 <= ln["vertices"][0][0] <= 103.0 and abs(ln["vertices"][0][0] - ln["vertices"][1][0]) < 0.2]
    dwall_verts = [ln for ln in out["lines"] if 299.0 <= ln["vertices"][0][0] <= 302.0]
    assert len(rack_verts) == 3, f"Expected 3 separate rack pipes, got {rack_verts}"
    assert len(dwall_verts) == 1 and abs(dwall_verts[0]["vertices"][0][0] - 300.48) < 0.05


def test_f339_small_bridge_hop_arc_and_zero_floating_fittings_and_micro_dots():
    """F339:
    1) Small 1.4pt-radius bridge-hop arc chords do not explode into stacked Elbows;
    2) Pure-axial T-junction extension eliminates floating fittings with zero trunk kink;
    3) Sub-0.8pt micro-dots are never accepted by hysteresis."""
    import math
    from openstroke.line_decoder import decode_fire_network

    # 1) Small 1.4pt semicircular hop arc of 8 short chords (0.55pt each) on a horizontal pipe
    arc = []
    for k in range(8):
        a0 = math.pi * k / 8.0
        a1 = math.pi * (k + 1) / 8.0
        arc.append([50.0 - 1.4 * math.cos(a0), 1.4 * math.sin(a0), 50.0 - 1.4 * math.cos(a1), 1.4 * math.sin(a1)])
    rows_arc = [[0.0, 0.0, 48.6, 0.0], [51.4, 0.0, 100.0, 0.0]] + arc
    out_arc = decode_lines(_segs(rows_arc), np.ones(len(rows_arc)), thr=0.5, mode="fire")
    assert len(out_arc["fittings"]) <= 3, f"Bridge-hop arc exploded into stacked fittings: {out_arc['fittings']}"

    # 2) Branch stopping 0.9pt short of horizontal trunk -> extends axially (0.00pt float, 0.00pt trunk kink)
    rows_t = [
        [0.0, 100.0, 120.0, 100.0],   # 0: trunk
        [60.0, 100.9, 60.0, 140.0],   # 1: branch 0.9pt below trunk
        [60.0, 100.0, 60.12, 100.0],  # 2: 0.12pt micro-dot at p=0.04 -> MUST be rejected by hysteresis!
    ]
    segs_t = _segs(rows_t)
    cp_t = np.array([[0.01, 0.95, 0.04], [0.01, 0.04, 0.95], [0.96, 0.02, 0.02]], dtype=np.float32)
    L_t = np.hypot(segs_t.seg[:, 2] - segs_t.seg[:, 0], segs_t.seg[:, 3] - segs_t.seg[:, 1])
    attrs_t = {"type_code": np.zeros(3, np.int8), "stroke_rgb": np.ones((3, 3), np.float32), "fill_rgb": np.ones((3, 3), np.float32), "width": np.full(3, 0.5, np.float32)}
    out_t = decode_fire_network(segs_t, 1.0 - cp_t[:, 0], cp_t, L_t, thr=0.20, attrs=attrs_t)
    assert out_t["cls"][2] == 0, "Sub-0.8pt micro-dot must be rejected by hysteresis"
    assert len(out_t["fittings"]) == 1 and out_t["fittings"][0]["shape_name"] == "Tee"
    fx, fy = out_t["fittings"][0]["point"]
    assert abs(fx - 60.0) < 1e-3 and abs(fy - 100.0) < 1e-3
    # Branch endpoint must meet the Tee at exact (60.0, 100.0) with 0.00pt floating gap!
    br = [ln for ln in out_t["lines"] if ln["pipe_class"] == "branch"][0]
    d_min = min(math.hypot(p[0] - fx, p[1] - fy) for p in br["vertices"])
    assert d_min < 1e-2, f"Floating Tee fitting detected: {d_min:.3f} pt"


def test_glyph_box_rule_blocks_text_but_keeps_dashes():
    """F278: hysteresis never accepts multi-stroke glyph-sized marks (pipe-colored text), still rescues 1-segment dashes."""
    import openstroke.line_decoder as ld

    pipe = np.array([[0, 0, 100, 0]], np.float64)
    dash = np.array([[104, 0, 112, 0]], np.float64)                                  # collinear dash after a 4 pt gap
    glyph = np.array([[100.5, 0.5, 101.7, 3.0], [101.7, 3.0, 102.9, 0.5], [102.9, 0.5, 104.1, 3.0]], np.float64)   # "N"
    segs = _page([pipe, dash, glyph])
    prob = np.array([0.99, 0.03, 0.03])
    old = ld.GLYPH_MAX_DIAG
    try:
        ld.GLYPH_MAX_DIAG = 0.0
        loose = ld._non_pipe_symbol_mask(segs, prob < 0.5, 3)
        ld.GLYPH_MAX_DIAG = 8.0
        strict = ld._non_pipe_symbol_mask(segs, prob < 0.5, 3)
    finally:
        ld.GLYPH_MAX_DIAG = old
    assert not loose[2] and strict[2]
    assert not strict[1]   # single-segment dash stays a candidate


def test_f347_moderate_default_zero_bg_flood_and_raw_class_fidelity():
    """F347: Default decode_fire_network stays moderate & general:
      1) NEVER pulls in sub-threshold background strokes (even same-pen touching walls/elbows/X-crossings);
      2) NEVER overrides raw main/branch classes via legacy color/topology rules;
      3) STILL runs clean CAD geometry + drop_closed_loops + fire foreign-color/callout-fan pruning (off on plumbing).
    """
    from openstroke.line_decoder import decode_fire_network

    rows = [
        # Anchored red main trunk >= 1600pt + elbow
        [0.0, 0.0, 1600.0, 0.0],       # 0: red main (p=0.98)
        [1600.0, 0.0, 1600.0, 60.0],   # 1: red main (p=0.98)
        # Same-pen red sub-threshold background lines touching/crossing main (p=0.05..0.35 -> MUST stay 0!)
        [800.0, -40.0, 800.0, 40.0],   # 2: same-pen X-crossing (p=0.08)
        [1600.0, 60.0, 1680.0, 60.0],  # 3: same-pen 90-deg continuation (p=0.35)
        [400.0, 0.0, 400.0, -50.0],    # 4: same-pen mid-span T (p=0.20)
        # Confident raw branch line inside a main-majority ring/color -> MUST stay branch!
        [100.0, 0.0, 100.0, 60.0],     # 5: red branch (p=0.95, p_main=0.15, p_branch=0.80)
        # Low-conf foreign-color Black FP touching trunk -> pruned on mode="fire", kept on mode="plumbing"
        [200.0, 0.0, 200.0, 50.0],     # 6: black FP (p=0.55)
        # Background black lines so black rho < 0.04
        [0.0, 600.0, 2000.0, 600.0],   # 7: bg
        [0.0, 650.0, 2000.0, 650.0],   # 8: bg
    ]
    n = len(rows)
    segs = _segs(rows)
    cp = np.array([
        [0.02, 0.95, 0.03],   # 0: main
        [0.02, 0.95, 0.03],   # 1: main
        [0.92, 0.02, 0.06],   # 2: sub-thr X-crossing
        [0.65, 0.15, 0.20],   # 3: sub-thr 90-deg continuation
        [0.80, 0.05, 0.15],   # 4: sub-thr T
        [0.05, 0.15, 0.80],   # 5: raw branch
        [0.45, 0.05, 0.50],   # 6: foreign-color low-conf FP
        [0.99, 0.005, 0.005], # 7: bg
        [0.99, 0.005, 0.005], # 8: bg
    ], dtype=np.float32)
    prob = 1.0 - cp[:, 0]
    L = np.hypot(segs.seg[:, 2] - segs.seg[:, 0], segs.seg[:, 3] - segs.seg[:, 1])
    rgb = np.zeros((n, 3), dtype=np.float32)
    rgb[:6] = [1.0, 0.0, 0.0]
    attrs = {"type_code": np.zeros(n, np.int8), "stroke_rgb": rgb, "fill_rgb": rgb, "width": np.full(n, 0.5, np.float32)}

    out_fire = decode_fire_network(segs, prob, cp, L, thr=0.50, class_names=("other", "main", "branch"), mode="fire", attrs=attrs)
    assert np.all(out_fire["cls"][2:5] == 0), f"Default FIRE postproc must NEVER add sub-thr strokes: {out_fire['cls']}"
    assert out_fire["cls"][5] == 2, f"Default FIRE postproc must preserve raw branch class: {out_fire['cls'][5]}"
    assert out_fire["cls"][6] == 0, "Foreign-color low-conf FP should be pruned on mode='fire'"
    assert np.all(out_fire["cls"][7:] == 0)

    # Multi-color plumbing mode keeps minority-color pipe (prune_style defaults False on plumbing)
    out_plumb = decode_fire_network(segs, prob, cp, L, thr=0.50, class_names=("other", "cold", "hot"), mode="plumbing", attrs=attrs)
    assert np.all(out_plumb["cls"][2:5] == 0), "Default PLUMBING postproc must NEVER add sub-thr strokes"
    assert out_plumb["cls"][6] > 0, "Minority-color pipe must NOT be pruned by default on mode='plumbing'"
