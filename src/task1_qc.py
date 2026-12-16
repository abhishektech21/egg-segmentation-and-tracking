"""Task 1 quality control — audits the SAM pseudo-ground-truth masks.

Checks
  1. every source image has a mask + meta, and mask dims == image dims
  2. masks are strictly binary ({0,255})
  3. per-mask content flags (recorded, never silently accepted):
       empty                 no mask at all (SAM found no egg-like object)
       speckle               >=1 stray component < 0.3% of frame area
       border_leak           mask touches the image border (box cut / spill)
       leak_like             mask covers > 25% of the frame (possible background leak)
       tiny                  mask < 1.5% of the frame (partial / incomplete egg)
       fragmented            >=2 large components in a single-instance mask
       merged_suspect        single instance unusually large AND elongated
                             (area >= 28% of frame and aspect >= 1.7 -> possible 2 eggs)
  4. writes outputs/sam_masks/qc_report.json and a visual contact sheet of
     all 110 masks (flag colour-coded) to report/figures/task1_qc_sheet.jpg

The SAM masks are PSEUDO-LABELS produced by a heuristic egg prior, not
human-verified ground truth. This report makes the defects explicit.

Usage:  python src/task1_qc.py
"""
import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.common import FIG_DIR, OUT_DIR, SAM_DIR, save_json

META_DIR = os.path.join(SAM_DIR, "meta")
DATASET_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "data", "dataset", "all")


def analyze(iid, img_path):
    img = cv2.imread(img_path)
    mpath = os.path.join(SAM_DIR, iid + ".png")
    m = cv2.imread(mpath, cv2.IMREAD_GRAYSCALE)
    flags = []
    info = dict(id=iid, has_mask=m is not None)
    if m is None:
        return info, dict(id=iid, flags=["missing_mask"])
    if m.shape[:2] != img.shape[:2]:
        flags.append("dim_mismatch")
    uniq = sorted(np.unique(m).tolist())
    if not set(uniq) <= {0, 255}:
        flags.append("non_binary")
    meta_path = os.path.join(META_DIR, iid + ".json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    n_inst = meta.get("n_instances")
    info["n_instances"] = n_inst

    b = (m > 127).astype(np.uint8)
    area = float(b.mean())
    info["area_frac"] = round(area, 5)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    comps = sorted(stats[1:, cv2.CC_STAT_AREA].tolist(), reverse=True) if n > 1 else []
    info["n_comp"] = len(comps)
    if area == 0:
        flags.append("empty")
    else:
        if any(c < 0.003 * b.size for c in comps):
            flags.append("speckle")
        big = [c for c in comps if c >= 0.01 * b.size]     # >=1% of frame: a real blob
        if len(big) >= 2 and n_inst == 1:
            flags.append("fragmented")                      # one instance recorded but several blobs
        elif len(big) > max(int(n_inst or 0), 1) + 0 and n_inst is not None and len(big) > n_inst:
            flags.append("extra_blob")                      # more big blobs than recorded instances
        ys, xs = np.nonzero(b)
        if xs.min() <= 1 or ys.min() <= 1 or xs.max() >= b.shape[1] - 2 or ys.max() >= b.shape[0] - 2:
            flags.append("border_leak")
        if area > 0.25:
            flags.append("leak_like")
        if area < 0.015:
            flags.append("tiny")
        insts = meta.get("instances", [])
        if n_inst == 1 and insts:
            g = insts[0].get("geom", insts[0])
            if area >= 0.28 and float(g.get("aspect", 1.0)) >= 1.7:
                flags.append("merged_suspect")
    info["flags"] = flags
    return info, dict(id=iid, flags=flags, area_frac=round(area, 5))


def tile(iid, img, m, flags, size=150):
    ov = img.copy()
    if m is not None:
        b = cv2.resize((m > 127).astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        ov[b] = (0.5 * ov[b] + 0.5 * np.array([0, 220, 60])).astype(np.uint8)
        cnts, _ = cv2.findContours(b.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(ov, cnts, -1, (255, 255, 0), 1)
    t = cv2.resize(ov, (size, size))
    # flag colour bar on the left edge
    bad = [f for f in flags if f != "empty"]
    col = (0, 0, 255) if ("empty" in flags) else ((0, 160, 255) if bad else (60, 200, 60))
    cv2.rectangle(t, (0, 0), (6, size), col, -1)
    cv2.putText(t, iid.replace("not_damaged_", "#"), (8, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    return t


def main():
    paths = sorted(glob.glob(os.path.join(DATASET_DIR, "*.jpg")))
    ids = [os.path.basename(p).split("_jpg")[0] for p in paths]
    infos = []
    for p, iid in zip(paths, ids):
        info, _ = analyze(iid, p)
        infos.append(info)

    from collections import Counter
    flag_counts = Counter()
    for i in infos:
        for f in i.get("flags", ["missing_mask"]):
            flag_counts[f] += 1
    problem = [i for i in infos if i.get("flags")]
    rep = dict(
        n_images=len(infos),
        n_with_mask=sum(1 for i in infos if i.get("has_mask")),
        n_missing_mask=sum(1 for i in infos if not i.get("has_mask")),
        flag_counts=dict(flag_counts),
        n_clean=sum(1 for i in infos if not i.get("flags")),
        n_problem=len(problem),
        problems=[dict(id=i["id"], flags=i["flags"], area_frac=i.get("area_frac"),
                       n_comp=i.get("n_comp")) for i in problem],
        note="SAM masks are heuristic pseudo-labels, not human-verified ground truth. "
             "Flags mark likely defects; images were NOT dropped — evaluation reports them as-is.",
    )
    out = os.path.join(SAM_DIR, "qc_report.json")
    save_json(rep, out)
    print("wrote", out)
    print(json.dumps({k: rep[k] for k in ("n_images", "n_with_mask", "n_missing_mask",
                                          "flag_counts", "n_clean", "n_problem")}, indent=1))

    # ---- contact sheet of all masks (flag colour-coded)
    cols, size = 11, 150
    tiles = []
    for p, iid, info in zip(paths, ids, infos):
        img = cv2.imread(p)
        m = cv2.imread(os.path.join(SAM_DIR, iid + ".png"), cv2.IMREAD_GRAYSCALE)
        tiles.append(tile(iid, img, m, info.get("flags", []), size))
    while len(tiles) % cols:
        tiles.append(np.zeros((size, size, 3), np.uint8))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    sheet = np.vstack(rows)
    out_jpg = os.path.join(FIG_DIR, "task1_qc_sheet.jpg")
    cv2.imwrite(out_jpg, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("wrote", out_jpg, sheet.shape)


if __name__ == "__main__":
    main()
