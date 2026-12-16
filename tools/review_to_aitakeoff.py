"""Put the Viewer pages of e12 into a local AI_Takeoff folder for a human review (user 2026-11-23: review only, not training data).

Per Viewer page, one AI_Takeoff document (the Viewer export PDF; pages of one PDF share it). AI_Takeoff keeps one ground truth per
document and mode (an import under another name overwrites it), so everything goes into one hvac ground truth (``--name``, default review_viewer):
  - the Viewer polygons as used in e12 (their 6 class names);
  - on pages with saved model scores (val): the model's disagreements with those labels, as polylines on the page's strokes:
    ``Model thêm nét`` (crimson) = model picks the stroke, the label does not (missing label or model error), ``Model sót nét`` (purple) = the label has it,
    the model does not (wrong label, e.g. equipment, or model miss);
  - with ``--relabel <dir>`` (``<stem>/relabel.json``, checked with tools/check_relabel.py first) the relabel polygons replace the
    Viewer ones (the model lines are still computed against the Viewer labels); the CSV keeps both counts.
Writes ``<out>/review.csv`` (stem, split, pdf, page, document id, counts) so the user can name the pages with wrong labels.

Goes through AI_Takeoff's HTTP API only (upload + ground-truth import; server must run). A PDF already in AI_Takeoff outside the folder is
not moved (the upload of a known file moves it): its document is used where it is and the CSV says so.

    py -3.12 tools/review_to_aitakeoff.py --out <dir> [--url http://127.0.0.1:8000] [--folder 35] [--dry-run]
        [--data datasets/e12] [--pack datasets/score_pack_e8_all] [--exports datasets/viewer_hvac19/exports]
        [--scores runs_colab/e114/fold0/val_scores.npz] [--thr 0.3] [--model e114] [--relabel <dir>] [--split all|val|train]
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from make_relabel_package import CLASSES, general

ADDED, MISSED = "Model thêm nét", "Model sót nét"
# AI_Takeoff colours an unknown name by hashing it onto its kind's colour: kind "fitting" gives these two crimson / purple, apart from the
# six class colours (kind "line" put both in the blue of Duct). draw_mode "polyline" keeps them open lines whatever the kind.
KIND = "fitting"


def polylines(seg: np.ndarray, tol: float = 1e-3) -> list[list[list[float]]]:
    """Segments in drawing order -> polylines, broken where one segment's end is not the next one's start."""
    out, cur = [], None
    for x0, y0, x1, y1 in seg.astype(float):
        if cur is not None and abs(cur[-1][0] - x0) <= tol and abs(cur[-1][1] - y0) <= tol:
            cur.append([round(x1, 2), round(y1, 2)])
        else:
            if cur is not None:
                out.append(cur)
            cur = [[round(x0, 2), round(y0, 2)], [round(x1, 2), round(y1, 2)]]
    if cur is not None:
        out.append(cur)
    return out


def disagreement_objects(npz: Path, scores, stem: str, thr: float) -> tuple[list[dict], dict]:
    with np.load(npz) as z:
        seg, off, y, L = z["segments"], z["shape_offsets"].astype(np.int64), z["label"] > 0, z["length"].astype(float)
    p = np.zeros(len(y))
    p[scores[f"{stem}__index"]] = scores[stem].astype(float)
    pick = p >= thr
    objs, cnt = [], {}
    for name, mask in ((ADDED, pick & ~y), (MISSED, ~pick & y)):
        ids = np.flatnonzero(mask)
        cnt[name] = (len(ids), float(L[ids].sum()))
        # consecutive shapes of the same outcome are chained, so one long run is one object
        segs = np.concatenate([seg[off[s]:off[s + 1]] for s in ids]) if len(ids) else np.zeros((0, 4))
        for line in polylines(segs):
            objs.append({"shape_name": name, "kind": KIND, "draw_mode": "polyline", "closed": False, "group": "primary",
                         "coordinate_system": "display_top_left", "vertices": line})
    tp = float(L[pick & y].sum())
    fp, fn = cnt[ADDED][1], cnt[MISSED][1]
    P, R = tp / max(tp + fp, 1e-9), tp / max(tp + fn, 1e-9)
    return objs, {"f2": 5 * P * R / max(4 * P + R, 1e-9), "P": P, "R": R, "added_pt": fp, "missed_pt": fn}


FROM_IDX = {1: "Duct", 2: "Elbow", 3: "Elbow vuông", 4: "Reducer", 5: "Reducer", 6: "Reducer", 7: "Chân rẽ", 8: "Chân rẽ", 9: "Tee"}


def stroke_objects(npz: Path, target: Path | None = None) -> list[dict]:
    """The training target drawn as it is: every true stroke of the page as an open polyline named by its object's class (so AI_Takeoff
    colours it like that class); one AI_Takeoff object per connected run of an object's strokes. ``target`` = relabel_strokes.npz
    (label / oinst / ocls per shape); without it the page's own e12 arrays."""
    with np.load(npz) as z:
        seg, off = z["segments"], z["shape_offsets"].astype(np.int64)
        label, oinst, ocls = z["label"], z["oinst"], z["ocls"]
    if target is not None:
        with np.load(target) as t:
            label, oinst, ocls = t["label"], t["oinst"], t["ocls"]
    objs = []
    true = np.flatnonzero(label > 0)
    for inst in np.unique(oinst[true]):
        ids = true[oinst[true] == inst] if inst >= 0 else true[oinst[true] < 0]
        name = FROM_IDX.get(int(np.bincount(ocls[ids].clip(0)).argmax()), "Duct") if inst >= 0 else "Duct"
        for line in polylines(np.concatenate([seg[off[s]:off[s + 1]] for s in ids])):
            objs.append({"shape_name": name, "kind": "line", "draw_mode": "polyline", "closed": False, "group": "primary",
                         "coordinate_system": "display_top_left", "vertices": line, "object": int(inst)})
    return objs


def viewer_objects(pack: Path, stem: str) -> list[dict]:
    objs = json.loads((pack / "gt" / f"{stem}.json").read_text(encoding="utf-8"))
    return [{"shape_name": general(o.get("shape_name")), "kind": "polygon", "group": "primary", "coordinate_system": "display_top_left",
             "vertices": [[round(float(x), 2), round(float(y), 2)] for x, y in o["vertices"]]}
            for o in objs if general(o.get("shape_name")) in CLASSES and len(o.get("vertices") or []) >= 3]


class Api:
    def __init__(self, url: str):
        import requests
        self.s, self.url = requests.Session(), url.rstrip("/")

    def documents(self) -> list[dict]:
        r = self.s.get(f"{self.url}/api/documents", timeout=60)
        r.raise_for_status()
        return r.json()

    def upload(self, pdf: Path, name: str, folder: int | None) -> dict:
        with pdf.open("rb") as fh:
            r = self.s.post(f"{self.url}/api/documents", files={"file": (name, fh, "application/pdf")},
                            data={} if folder is None else {"folder_id": str(folder)}, timeout=600)
        r.raise_for_status()
        return r.json()

    def folder(self, name: str, parent: int) -> int:
        """Id of the subfolder ``name`` of ``parent``, created when missing."""
        r = self.s.get(f"{self.url}/api/folders", params={"folder_id": parent}, timeout=60)
        r.raise_for_status()
        for f in r.json().get("folders", []):
            if f["name"] == name:
                return int(f["id"])
        r = self.s.post(f"{self.url}/api/folders", json={"name": name, "parent_id": parent}, timeout=60)
        r.raise_for_status()
        return int(r.json()["id"])

    def move(self, docs: list[int], folder: int) -> None:
        r = self.s.post(f"{self.url}/api/folders/move-documents", json={"document_ids": docs, "folder_id": folder}, timeout=60)
        r.raise_for_status()

    def import_gt(self, doc: int, payload: dict, replace: bool = True) -> dict:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        r = self.s.post(f"{self.url}/api/ground-truths/import", params={"document_id": doc, "mode": "hvac", "replace_all_pages": "true" if replace else "false"},
                        files={"file": ("gt.json", body, "application/json")}, timeout=600)
        if r.status_code >= 400:
            raise RuntimeError(f"import {payload['name']} into document {doc}: {r.status_code} {r.text[:300]}")
        return r.json()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--folder", type=int, default=35)
    ap.add_argument("--data", default="datasets/e12")
    ap.add_argument("--pack", default="datasets/score_pack_e8_all")
    ap.add_argument("--exports", default="datasets/viewer_hvac19/exports")
    ap.add_argument("--scores", default="runs_colab/e114/fold0/val_scores.npz")
    ap.add_argument("--thr", type=float, default=0.3)
    ap.add_argument("--model", default="e114")
    ap.add_argument("--relabel")
    ap.add_argument("--name", default="review_viewer")
    ap.add_argument("--view", default="objects", choices=("objects", "strokes"),
                    help="objects = the label polygons, edited like any ground truth (default, user 2026-11-23); strokes = the true strokes")
    ap.add_argument("--with-model", action="store_true", help="add the model's disagreement lines on pages with saved scores")
    ap.add_argument("--split", default="all", choices=("all", "val", "train"))
    ap.add_argument("--stems", nargs="*", help="only these pages (their PDF's other pages keep their current ground truth)")
    ap.add_argument("--reviewed", help="file with the stems Claude reviewed (one per line): only they get a ground truth, their PDFs "
                                       "move to the subfolder --ready-name of --folder, other pages of those PDFs carry none")
    ap.add_argument("--ready-name", default="Chờ review")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    data, pack, out = Path(a.data), Path(a.pack), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    man = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    recs = [r for r in man["records"] if r.get("status") == "ok" and r["stem"].startswith("vw_")
            and (a.split == "all" or r.get("split") == a.split) and (not a.stems or r["stem"] in a.stems)]
    reviewed = None
    if a.reviewed:
        reviewed = {ln.split("#")[0].strip() for ln in Path(a.reviewed).read_text(encoding="utf-8").splitlines()} - {""}
        # only pages not published yet: a page the user may already be editing in AI_Takeoff is never sent again
        pub_f = out / "published.txt"
        published = set(pub_f.read_text(encoding="utf-8").split()) if pub_f.exists() else set()
        recs = [r for r in recs if r["stem"] in reviewed and r["stem"] not in published]
    recs.sort(key=lambda r: (r.get("split") != "val", r["filename"], int(r["page_number"])))
    pdfs = {p.name: p for p in Path(a.exports).rglob("*.pdf")}
    scores = np.load(a.scores) if a.scores and Path(a.scores).exists() else None
    by_pdf: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        by_pdf[r["filename"]].append(r)
    api = None if a.dry_run else Api(a.url)
    ready = api.folder(a.ready_name, a.folder) if (api and reviewed is not None) else None
    known = {d["sha256"]: d for d in api.documents()} if api else {}
    rows = []
    for k, (fname, rs) in enumerate(by_pdf.items(), 1):
        pdf = pdfs.get(fname)
        pages = []
        info = {}
        for r in rs:
            st, pg = r["stem"], int(r["page_number"])
            vo = viewer_objects(pack, st)
            row = {"stem": st, "split": r.get("split"), "pdf": fname, "page": pg, "viewer_objects": len(vo)}
            rdir = Path(a.relabel) / st if a.relabel else None
            relabelled = rdir is not None and (rdir / "relabel_strokes.npz").exists()
            if a.view == "strokes":
                objs = stroke_objects(data / r["npz"], rdir / "relabel_strokes.npz" if relabelled else None)
            elif relabelled:
                rl = json.loads((rdir / "relabel.json").read_text(encoding="utf-8"))
                objs = next(p for p in rl["pages"] if int(p["page_number"]) == pg)["objects"]
            else:
                objs = vo
            if a.view == "objects":
                # review_id ties an AI_Takeoff object back to the strokes it was exported for (tools/sync_from_aitakeoff.py)
                objs = [{k: v for k, v in o.items() if k not in ("relabel_id", "source")} | {"review_id": f"{st}:{i}"}
                        for i, o in enumerate(objs)]
                (out / "exported").mkdir(exist_ok=True)
                (out / "exported" / f"{st}.json").write_text(json.dumps({"stem": st, "document_page": pg, "objects": objs,
                                                                        "oinst_is_index": relabelled},
                                                                        ensure_ascii=False), encoding="utf-8")
            row["source"] = "relabel" if relabelled else "viewer_v1"
            row["shown_objects"] = len(objs)
            if a.with_model and scores is not None and st in scores.files:
                mo, m = disagreement_objects(data / r["npz"], scores, st, a.thr)
                objs = objs + mo
                row.update({f"{a.model}_f2": round(m["f2"], 3), "model_added_pt": round(m["added_pt"]), "model_missed_pt": round(m["missed_pt"]),
                            "disagreement_objects": len(mo)})
            pages.append({"page_number": pg, "objects": objs})
            info[st] = row
        doc_id, where = None, ""
        if pdf is None:
            where = "PDF missing"
        elif api:
            sha = rs[0]["document_sha256"]
            prev = known.get(sha)
            moved = prev is not None and prev.get("folder_id") not in (a.folder, ready)
            d = api.upload(pdf, fname, None if moved else a.folder)
            doc_id = d["id"]
            where = f"existing document kept in folder {prev.get('folder_id')}" if moved else f"folder {a.folder}"
            api.import_gt(doc_id, {"name": a.name, "note": f"OpenStroke review ({a.view}), not training data",
                                   "pages": pages},
                          # first time in the ready folder: its other (unreviewed) pages lose their ground truth; later: add pages only
                          replace=(not a.stems) if reviewed is None else (prev is None or prev.get("folder_id") != ready))
            if ready is not None and not moved:
                api.move([doc_id], ready)
                where = f"folder {a.ready_name} ({ready})"
                with (out / "published.txt").open("a", encoding="utf-8") as fh:
                    fh.write("".join(r["stem"] + "\n" for r in rs))
        for st in info:
            info[st].update({"document_id": doc_id, "where": where})
            rows.append(info[st])
        print(f"[{k}/{len(by_pdf)}] {fname}: pages {[int(r['page_number']) for r in rs]} doc {doc_id} {where}", flush=True)
    f = out / "review.csv"
    if (a.stems or reviewed is not None) and f.exists():   # a partial run updates its rows and keeps the others (the sync reads this file)
        done = {r["stem"] for r in rows}
        rows = [r for r in csv.DictReader(f.open(encoding="utf-8-sig")) if r["stem"] not in done] + rows
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with f.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} pages -> {f}")


if __name__ == "__main__":
    main()
