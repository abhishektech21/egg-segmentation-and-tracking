"""Task 3 - Qualitative analysis and figures.

Reads Task 3 metrics (outputs/classical/<tag>/eval_metrics.json), renders:
  - metric distribution plots (IoU histogram, precision/recall scatter)
  - worst-case galleries: input | SAM GT | prediction | error map (FN red, FP blue)
  - error-type breakdown bar chart, per-image metric table
  - failure-mode summary with representative examples

Usage: python src/task3_analysis.py --pred_tag final
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.common import (FIG_DIR, OUT_DIR, SAM_DIR, img_id, imread_rgb, load_mask,
                        list_images, save_json)

EVAL_DIR = None


def error_map_rgb(pred, gt):
    """Green = TP, red = FN (missed egg), blue = FP (background called egg)."""
    out = np.zeros((*gt.shape, 3), np.uint8)
    tp = pred & gt
    fn = (~pred) & gt
    fp = pred & (~gt)
    out[tp] = (0, 200, 60)
    out[fn] = (230, 40, 40)
    out[fp] = (40, 90, 255)
    return out


def panel(img, gt, pred, title, size=280):
    blank = np.full_like(img, 255)
    gt_rgb = np.where(gt[..., None], np.array([0, 200, 0], np.uint8), blank)
    pr_rgb = np.where(pred[..., None], np.array([0, 120, 255], np.uint8), blank)
    em = error_map_rgb(pred, gt)
    tiles = [img, gt_rgb, pr_rgb, em]
    tiles = [cv2.resize(t, (size, size), interpolation=cv2.INTER_AREA) for t in tiles]
    strip = np.hstack(tiles)
    canvas = np.full((size + 26, strip.shape[1], 3), 255, np.uint8)
    canvas[26:] = strip
    cv2.putText(canvas, title, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 1, cv2.LINE_AA)
    return canvas


def label_row(canvas):
    """Add column labels to the right side of a gallery (legend strip)."""
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_tag", default="final")
    ap.add_argument("--sets", nargs="+", default=["dev", "eval"])
    ap.add_argument("--top_worst", type=int, default=12)
    args = ap.parse_args()

    pred_dir = os.path.join(OUT_DIR, "classical", args.pred_tag)
    ev = json.load(open(os.path.join(pred_dir, "eval_metrics.json")))
    out_dir = os.path.join(OUT_DIR, "evaluation")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    paths = {img_id(p): p for p in list_images()}

    # ---------------- global scatter + histograms
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for s, col in zip(args.sets, ["#1f77b4", "#d62728"]):
        rows = ev["per_image"][s]
        ious = [r["iou"] for r in rows]
        axes[0].hist(ious, bins=np.linspace(0, 1, 21), alpha=0.55, label=f"{s} (n={len(rows)}, mean={np.mean(ious):.2f})", color=col)
        axes[1].scatter([r["recall"] for r in rows], [r["precision"] for r in rows], s=28, alpha=0.7, color=col, label=s)
        axes[2].scatter([r["gt_area_frac"] for r in rows], ious, s=28, alpha=0.7, color=col, label=s)
    axes[0].set_xlabel("IoU"); axes[0].set_ylabel("#images"); axes[0].legend(); axes[0].set_title("IoU distribution")
    axes[1].set_xlabel("pixel recall"); axes[1].set_ylabel("pixel precision"); axes[1].legend(); axes[1].set_title("Precision vs recall"); axes[1].plot([0, 1], [0, 1], "k--", lw=0.6)
    axes[2].set_xlabel("GT egg area fraction"); axes[2].set_ylabel("IoU"); axes[2].legend(); axes[2].set_title("IoU vs egg size")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "task3_metric_distributions.png"), dpi=140)
    plt.close(fig)

    # ---------------- error type breakdown
    types = {}
    for s in args.sets:
        for r in ev["per_image"][s]:
            key = r["error_type"].split(" (")[0]
            types.setdefault(key, {})[s] = types.setdefault(key, {}).get(s, 0) + 1
    names = sorted(types, key=lambda k: -sum(types[k].values()))
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(names) + 1.5))
    ys = np.arange(len(names))
    bottoms = np.zeros(len(names))
    for s, col in zip(args.sets, ["#1f77b4", "#d62728"]):
        vals = np.array([types[n].get(s, 0) for n in names])
        ax.barh(ys, vals, left=bottoms, color=col, alpha=0.85, label=s)
        bottoms += vals
    ax.set_yticks(ys); ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis(); ax.set_xlabel("#images"); ax.legend()
    ax.set_title("Error taxonomy (primary label per image)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "task3_error_types.png"), dpi=140)
    plt.close(fig)

    # ---------------- worst-case galleries
    for s in args.sets:
        rows = sorted(ev["per_image"][s], key=lambda r: r["iou"])[:args.top_worst]
        strips = []
        for r in rows:
            iid = r["id"]
            img = imread_rgb(paths[iid])
            gt = load_mask(os.path.join(SAM_DIR, iid + ".png"))
            pp = os.path.join(pred_dir, iid + ".png")
            pred = load_mask(pp) if os.path.exists(pp) else np.zeros_like(gt)
            title = f"{iid}  IoU={r['iou']:.2f}  P={r['precision']:.2f} R={r['recall']:.2f}  [{r['error_type'][:38]}]"
            strips.append(panel(img, gt, pred, title))
        if strips:
            cv2.imwrite(os.path.join(FIG_DIR, f"task3_worst_{s}.jpg"),
                        cv2.cvtColor(np.vstack(strips), cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 86])

    # ---------------- best-case gallery (top 6)
    rows = sorted(ev["per_image"]["dev"], key=lambda r: -r["iou"])[:6]
    strips = []
    for r in rows:
        iid = r["id"]
        img = imread_rgb(paths[iid])
        gt = load_mask(os.path.join(SAM_DIR, iid + ".png"))
        pred = load_mask(os.path.join(pred_dir, iid + ".png"))
        strips.append(panel(img, gt, pred, f"{iid}  IoU={r['iou']:.2f}"))
    cv2.imwrite(os.path.join(FIG_DIR, "task3_best_dev.jpg"),
                cv2.cvtColor(np.vstack(strips), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 86])

    # ---------------- failure-mode summary json (for report writing)
    summary = {}
    for s in args.sets:
        rows = ev["per_image"][s]
        summary[s] = dict(
            n=len(rows),
            error_types={k: types[k].get(s, 0) for k in names},
            zero_pred=[r["id"] for r in rows if r["pred_area_frac"] == 0],
            worst10=[dict(id=r["id"], iou=round(r["iou"], 3), precision=round(r["precision"], 3),
                          recall=round(r["recall"], 3), err=r["error_type"],
                          gt_area=round(r["gt_area_frac"], 4)) for r in sorted(rows, key=lambda r: r["iou"])[:10]],
            high_gt_area = [dict(id=r["id"], iou=round(r["iou"], 3), gt_area=round(r["gt_area_frac"], 3))
                            for r in sorted(rows, key=lambda r: -r["gt_area_frac"])[:10]],
        )
    save_json(summary, os.path.join(out_dir, "analysis_summary.json"))
    print("analysis figures written to", FIG_DIR)
    print(json.dumps(summary, indent=1)[:3000])


if __name__ == "__main__":
    main()
