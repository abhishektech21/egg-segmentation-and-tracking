"""Task 2 experiment harness.

Runs a pipeline configuration on the dev split, scores it against the Task-1
SAM pseudo-ground-truth and appends a structured trial entry to
outputs/experiments/log.jsonl.

Usage:
    python src/task2_experiments.py --trial 0 --name baseline \
        --changed "initial pipeline" --why "sanity baseline" \
        --cfg '{}'
    python src/task2_experiments.py --trial 3 --name lower_thresh \
        --changed "w_low 0.55->0.45" --why "bright eggs on white backgrounds" \
        --cfg '{"w_low": 0.45}' --keep
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.common import OUT_DIR, SAM_DIR, img_id, imread_rgb, load_mask, list_images, save_json
from src.task2_classical import DEFAULT_CFG, segment
from src.task3_evaluate import image_metrics

LOG_PATH = os.path.join(OUT_DIR, "experiments", "log.jsonl")
os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)


def available_gt():
    """SAM masks that exist and are non-empty."""
    out = {}
    for f in os.listdir(SAM_DIR):
        if f.endswith(".png"):
            m = load_mask(os.path.join(SAM_DIR, f))
            if m.sum() > 0:
                out[f[:-4]] = m
    return out


def run_dev(cfg, ids=None, verbose=False):
    sp = json.load(open(os.path.join(OUT_DIR, "splits", "splits.json")))
    dev = sp["dev"]
    gt_all = available_gt()
    ids = [i for i in dev if i in gt_all] if ids is None else [i for i in ids if i in gt_all]
    paths = {img_id(p): p for p in list_images()}
    rows = []
    t0 = time.time()
    for iid in ids:
        img = imread_rgb(paths[iid])
        pred = segment(img, cfg)
        m = image_metrics(pred, gt_all[iid])
        m["id"] = iid
        rows.append(m)
    ious = np.array([r["iou"] for r in rows])
    out = dict(n=len(rows), iou_mean=float(ious.mean()), iou_median=float(np.median(ious)),
               iou_std=float(ious.std()), n_iou_ge_85=int((ious >= 0.85).sum()),
               n_iou_ge_70=int((ious >= 0.70).sum()), n_iou_lt_50=int((ious < 0.50).sum()),
               dice_mean=float(np.mean([r["dice"] for r in rows])),
               bf1_mean=float(np.mean([r["bf1"] for r in rows])),
               seconds=round(time.time() - t0, 1))
    if verbose:
        print(json.dumps(out, indent=1))
    return out, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", type=int, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--changed", default="")
    ap.add_argument("--why", default="")
    ap.add_argument("--cfg", default="{}", help="JSON dict of overrides on DEFAULT_CFG")
    ap.add_argument("--keep", action="store_true", help="mark the trial as kept")
    ap.add_argument("--n", type=int, default=None, help="limit #dev images (quick trials)")
    ap.add_argument("--stderr_examples", default="")
    args = ap.parse_args()

    overrides = json.loads(args.cfg)
    cfg = dict(DEFAULT_CFG)
    cfg.update(overrides)

    res, rows = run_dev(overrides, verbose=True)
    entry = dict(trial=args.trial, name=args.name, changed=args.changed, why=args.why,
                 cfg_overrides=overrides, kept=args.keep, results_dev=res,
                 worst=[dict(id=r["id"], iou=round(r["iou"], 3)) for r in
                        sorted(rows, key=lambda r: r["iou"])[:5]],
                 n_gt=res["n"],
                 per_image={r["id"]: dict(iou=round(r["iou"], 3), precision=round(r["precision"], 3),
                                          recall=round(r["recall"], 3)) for r in rows},
                 ts=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(entry) + "\n")
    print("logged trial", args.trial, args.name)


if __name__ == "__main__":
    main()
