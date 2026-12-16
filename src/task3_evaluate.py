"""Task 3 - Evaluation metrics and analysis for Task 2 predictions vs Task 1 (SAM) GT.

Quantitative:
  - per-image IoU (Jaccard), Dice, pixel precision / recall / specificity
  - boundary F1 (tolerant, 2 px) and mean symmetric surface distance (HD95-like)
  - instance-level: GT instance recall (fraction of GT connected components
    overlapped by >=50% by a prediction component), prediction precision
  - aggregate stats on dev and eval splits (mean, median, std, bootstrap CI)

Qualitative:
  - error taxonomy: FN (missed egg), FP (background), under-seg (partial),
    over-seg (spill), split/merge, empty prediction
  - per-image error attribution + worst-N gallery figures

Usage:
    python src/task3_evaluate.py --pred_tag final --sets dev eval
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.common import (OUT_DIR, SAM_DIR, img_id, imread_rgb, load_mask,
                        list_images, save_json)


def _boundary(m, w=2):
    m = m.astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * w + 1, 2 * w + 1))
    er = cv2.erode(m, k)
    return (m - er).astype(bool)


def image_metrics(pred, gt, tol=2):
    """All pixel metrics for one image pair (bool arrays)."""
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    tn = int(np.logical_and(~pred, ~gt).sum())
    inter = tp
    union = tp + fp + fn
    iou = inter / union if union > 0 else (1.0 if tp == 0 else 0.0)
    dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    # boundary F1 (tolerant match: pred boundary within tol of gt boundary & vice versa)
    bp, bg = _boundary(pred), _boundary(gt)
    if bp.sum() == 0 and bg.sum() == 0:
        bf1 = 1.0
    elif bp.sum() == 0 or bg.sum() == 0:
        bf1 = 0.0
    else:
        dt_g = ndi.distance_transform_edt(~bg)
        dt_p = ndi.distance_transform_edt(~bp)
        p_match = (dt_g[bp] <= tol).mean()
        r_match = (dt_p[bg] <= tol).mean()
        bf1 = 2 * p_match * r_match / (p_match + r_match + 1e-9)
    # symmetric surface distance (mean of distances both ways, on boundary pixels)
    if bp.sum() and bg.sum():
        dt_g = ndi.distance_transform_edt(~bg)
        dt_p = ndi.distance_transform_edt(~bp)
        sd_raw = float((dt_g[bp].mean() + dt_p[bg].mean()) / 2)
        sd = sd_raw if np.isfinite(sd_raw) else None      # undefined when a boundary is empty
    else:
        sd = None
    vals = [iou, dice, prec, rec, spec, bf1]
    if not all(np.isfinite(vals)):
        raise ValueError("non-finite metric produced")
    return dict(iou=float(iou), dice=float(dice), precision=float(prec), recall=float(rec),
                specificity=float(spec), bf1=float(bf1), surf_dist=sd,
                tp=tp, fp=fp, fn=fn, tn=tn)


def instance_metrics(pred, gt, min_frac=0.5):
    """Instance-level recall/precision using connected components."""
    ng, lg, sg, _ = cv2.connectedComponentsWithStats(gt.astype(np.uint8), connectivity=8)
    npred, lp, sp, _ = cv2.connectedComponentsWithStats(pred.astype(np.uint8), connectivity=8)
    gt_inst = [i for i in range(1, ng) if sg[i, cv2.CC_STAT_AREA] >= 60]
    pred_inst = [i for i in range(1, npred) if sp[i, cv2.CC_STAT_AREA] >= 60]
    matched_gt = 0
    for i in gt_inst:
        m = (lg == i)
        if (pred & m).sum() >= min_frac * m.sum():
            matched_gt += 1
    matched_pred = 0
    for j in pred_inst:
        m = (lp == j)
        if (gt & m).sum() >= min_frac * m.sum():
            matched_pred += 1
    return dict(n_gt=len(gt_inst), n_pred=len(pred_inst), matched_gt=matched_gt,
                matched_pred=matched_pred,
                instance_recall=matched_gt / max(len(gt_inst), 1),
                instance_precision=matched_pred / max(len(pred_inst), 1) if len(pred_inst) else (1.0 if len(gt_inst) == 0 else 0.0))


def error_type(pred, gt, m):
    """Assign a primary error label from metric evidence."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    if pred.sum() == 0 and gt.sum() > 0:
        return "missed_egg (empty prediction)"
    if gt.sum() == 0 and pred.sum() == 0:
        return "ok (both empty)"
    if pred.sum() == 0:
        return "missed_egg"
    if gt.sum() == 0:
        return "false_positive"
    iou = m["iou"]
    if iou >= 0.85:
        return "ok"
    rec, prec = m["recall"], m["precision"]
    if rec < 0.5 and prec < 0.5:
        return "wrong_region / missed_egg"
    if rec >= 0.85 and prec < 0.85:
        return "over_segmentation (spill into background)"
    if prec >= 0.85 and rec < 0.85:
        return "under_segmentation (partial egg)"
    if m.get("n_pred", 1) > m.get("n_gt", 1):
        return "extra_false_positive"
    if m.get("n_pred", 1) < m.get("n_gt", 1):
        return "missed_egg(s)"
    return "boundary_error (localized)"


def evaluate_set(pred_dir, set_name, verbose=True):
    sp = json.load(open(os.path.join(OUT_DIR, "splits", "splits.json")))
    ids = sp[set_name]
    rows = []
    for iid in ids:
        gt = load_mask(os.path.join(SAM_DIR, iid + ".png"))
        pp = os.path.join(pred_dir, iid + ".png")
        pred = load_mask(pp) if os.path.exists(pp) else np.zeros_like(gt)
        m = image_metrics(pred, gt)
        mi = instance_metrics(pred, gt)
        m.update(mi)
        m["id"] = iid
        m["error_type"] = error_type(pred, gt, m)
        m["gt_area_frac"] = float(gt.mean())
        m["pred_area_frac"] = float(pred.mean())
        rows.append(m)
    if verbose:
        ious = np.array([r["iou"] for r in rows])
        print(f"{set_name}: n={len(rows)}  IoU mean={ious.mean():.3f} median={np.median(ious):.3f} "
              f"<0.5: {(ious<0.5).sum()}  <0.7: {(ious<0.7).sum()}")
    return rows


def agg(rows):
    out = {}
    for k in ["iou", "dice", "precision", "recall", "specificity", "bf1", "surf_dist",
              "instance_recall", "instance_precision"]:
        v = np.array([np.nan if r[k] is None else r[k] for r in rows], dtype=float)
        v = v[np.isfinite(v)]
        n_def = len(rows) - len(v)
        if len(v) == 0:
            out[k] = dict(mean=None, std=None, median=None, p10=None, p90=None, n_defined=0)
            continue
        out[k] = dict(mean=float(v.mean()), std=float(v.std()), median=float(np.median(v)),
                      p10=float(np.percentile(v, 10)), p90=float(np.percentile(v, 90)),
                      n_defined=int(len(v)), n_undefined=int(n_def))
    out["n"] = len(rows)
    ious = np.array([r["iou"] for r in rows])
    out["n_iou_ge_0.85"] = int((ious >= 0.85).sum())
    out["n_iou_ge_0.70"] = int((ious >= 0.70).sum())
    out["n_iou_lt_0.50"] = int((ious < 0.50).sum())
    # bootstrap CI for mean IoU
    rng = np.random.RandomState(0)
    boots = [ious[rng.randint(0, len(ious), len(ious))].mean() for _ in range(2000)]
    out["iou_mean_ci95"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    types = {}
    for r in rows:
        types[r["error_type"]] = types.get(r["error_type"], 0) + 1
    out["error_types"] = types
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_tag", default="final")
    ap.add_argument("--sets", nargs="+", default=["dev", "eval"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    pred_dir = os.path.join(OUT_DIR, "classical", args.pred_tag)
    all_rows, all_agg = {}, {}
    for s in args.sets:
        rows = evaluate_set(pred_dir, s)
        all_rows[s] = rows
        all_agg[s] = agg(rows)
        print(s, json.dumps({k: round(v["mean"], 3) for k, v in all_agg[s].items() if isinstance(v, dict) and "mean" in v}, ensure_ascii=False))
        print("  error types:", all_agg[s]["error_types"])
    outp = args.out or os.path.join(pred_dir, "eval_metrics.json")
    payload = _finite({"per_image": all_rows, "aggregate": all_agg})
    save_json(payload, outp)
    print("saved", outp)

    # CSV exports next to the JSON (strict-JSON safe: undefined -> empty cell)
    import csv
    cols = ["id", "iou", "dice", "precision", "recall", "specificity", "bf1", "surf_dist",
            "tp", "fp", "fn", "tn", "n_gt", "n_pred", "matched_gt", "matched_pred",
            "instance_recall", "instance_precision", "gt_area_frac", "pred_area_frac", "error_type"]
    for s in args.sets:
        cp = os.path.join(pred_dir, f"per_image_{s}.csv")
        with open(cp, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            wr.writeheader()
            for r in all_rows[s]:
                wr.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})
        print("saved", cp)
    summary_rows = []
    for s in args.sets:
        a = all_agg[s]
        summary_rows.append(dict(
            split=s, n=a["n"],
            iou_mean=a["iou"]["mean"], iou_median=a["iou"]["median"],
            iou_ci95_low=a["iou_mean_ci95"][0], iou_ci95_high=a["iou_mean_ci95"][1],
            dice_mean=a["dice"]["mean"], precision_mean=a["precision"]["mean"],
            recall_mean=a["recall"]["mean"], specificity_mean=a["specificity"]["mean"],
            bf1_mean=a["bf1"]["mean"], surf_dist_mean=a["surf_dist"]["mean"],
            instance_recall_mean=a["instance_recall"]["mean"],
            instance_precision_mean=a["instance_precision"]["mean"],
            n_iou_ge_0_85=a["n_iou_ge_0.85"], n_iou_ge_0_70=a["n_iou_ge_0.70"],
            n_iou_lt_0_50=a["n_iou_lt_0.50"],
        ))
    sp_path = os.path.join(pred_dir, "eval_summary.csv")
    with open(sp_path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        wr.writeheader()
        wr.writerows(summary_rows)
    print("saved", sp_path)


def _finite(obj):
    """Recursively replace non-finite floats with None so the JSON is strict."""
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    return obj


if __name__ == "__main__":
    main()
