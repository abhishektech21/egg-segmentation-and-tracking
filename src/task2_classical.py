"""Task 2 - Classical image-processing egg segmentation.

A parameterised, fully classical pipeline (no learned components):

    preprocess -> [family A: whiteness blobs] + [family B: edge-ellipse fits]
              -> unify candidates -> egg-prior scoring -> NMS/selection
              -> refinement (hole fill, optional hull/ellipse smoothing)

Family A (whiteness blobs) handles eggs that contrast with their surround:
    w = (L/255) * (1 - S/255)   (bright, desaturated -> high)
    hysteresis threshold (very-white seeds grow into a lower whiteness basin),
    plus a recovery pass for dim eggs via local luminance contrast.

Family B (edge-ellipse fits) handles white-on-white scenes where thresholding
cannot separate an egg from a white table: gradient of w -> thresholded edge
map -> gap bridging -> contour -> cv2.fitEllipse -> validate the fitted
ellipse by the fraction of its perimeter that coincides with edge pixels.

Every candidate, from either family, is scored by one hand-designed egg prior
(geometry + appearance + boundary evidence). The config dict controls every
stage so experiments (outputs/experiments/log.jsonl) can be replayed.

Usage:
    python src/task2_classical.py --set dev --tag current
    python src/task2_classical.py --set eval --tag current
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.common import (OUT_DIR, img_id, imread_rgb, list_images, save_mask)

DEFAULT_CFG = dict(
    # -- preprocess
    blur_sigma=1.0,
    # -- family A: whiteness blobs (hysteresis)
    use_otsu=True,            # Otsu on the whiteness map sets the weak threshold
    otsu_scale=0.92,          # weak = clamp(otsu*scale)
    w_low_floor=0.28,
    w_low=0.55,               # fixed weak threshold when use_otsu=False
    w_high=0.86,              # seed threshold (strong)
    seed_min_px=20,
    open_k=3,
    close_k=7,
    # -- recovery: dim eggs via local luminance contrast
    recover_enabled=True,
    recover_thresh=22.0,
    recover_min_area_frac=0.01,
    # -- family B: edge-ellipse fits
    ellipse_enabled=True,
    ell_grad_pct=99.5,        # gradient normalisation percentile
    ell_edge_thr=0.12,        # gradient threshold after normalisation (0.18->0.12: trial 10)
    ell_dilate_k=11,          # gap-bridging kernel (7->11: trial 12)
    ell_min_cov=0.55,         # min perimeter coverage by edges (0.65 over-filters in trial 9)
    ell_min_area=0.005,       # min ellipse area fraction
    ell_max_area=0.55,
    ell_max_aspect=2.6,
    ell_contrast_gate=True,   # apply the luminance-contrast gate to ellipse candidates too (trial 24 tests off)
    # -- unify / scoring gates
    min_area_frac=0.008,
    max_area_frac=0.35,
    min_solidity=0.86,
    min_ell_fill=0.80,
    max_aspect=2.6,
    min_aspect=1.02,
    max_border_contact=0.22,
    max_mean_s=80.0,
    min_mean_L=120.0,
    min_contrast_L=8.0,
    score_keep=0.45,
    rel_area_min=0.18,
    shadow_L_ratio=0.72,
    iou_dup=0.5,
    # -- empty-result fallback (white-on-white scenes): if no candidate passes all
    #    gates, accept the best candidate that violates only ONE gate (never area_hi,
    #    which is the whole-scene blob) when its ungated prior is still high enough
    fallback_single_gate=True,
    fallback_min_prior=0.40,
    # -- refinement
    hull_smooth=False,
    ellipse_fit=False,
    fill_holes=True,
)


def _cfg(d):
    cfg = dict(DEFAULT_CFG)
    cfg.update(d or {})
    return cfg


# --------------------------------------------------------------- preprocess
def preprocess(img, cfg):
    blurred = cv2.GaussianBlur(img, (0, 0), cfg["blur_sigma"]) if cfg["blur_sigma"] > 0 else img
    lab = cv2.cvtColor(blurred, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_RGB2HSV).astype(np.float32)
    L = lab[..., 0]
    S = hsv[..., 1]
    w = np.clip(L / 255.0, 0, 1) * np.clip(1 - S / 255.0, 0, 1)
    return dict(blurred=blurred, L=L, S=S, w=w.astype(np.float32), lab=lab, hsv=hsv)


def _otsu_thresh(w):
    u8 = np.clip(w * 255, 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return t / 255.0


# --------------------------------------------------------------- candidate families
def blobs_whiteness(pre, cfg):
    """Family A: hysteresis whiteness blobs (list of bool masks)."""
    w = pre["w"]
    if cfg["use_otsu"]:
        lo = float(np.clip(_otsu_thresh(w) * cfg["otsu_scale"], cfg["w_low_floor"], cfg["w_high"] - 0.02))
    else:
        lo = cfg["w_low"]
    hi = cfg["w_high"]
    strong = (w >= hi).astype(np.uint8)
    weak = (w >= lo).astype(np.uint8)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg["open_k"], cfg["open_k"]))
    weak = cv2.morphologyEx(weak, cv2.MORPH_OPEN, k_open)
    n, lbl = cv2.connectedComponents(weak, connectivity=8)
    prop = np.zeros_like(weak)
    for i in range(1, n):
        comp = (lbl == i)
        if (comp & (strong > 0)).sum() >= cfg["seed_min_px"]:
            prop[comp] = 1
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg["close_k"], cfg["close_k"]))
    prop = cv2.morphologyEx(prop, cv2.MORPH_CLOSE, k_close)
    out = _components(prop)
    if cfg["recover_enabled"]:
        out += _recover_dim(pre, cfg, prop)
    return out


def _components(binary):
    n, lbl = cv2.connectedComponents(binary.astype(np.uint8), connectivity=8)
    comps = []
    for i in range(1, n):
        m = (lbl == i).astype(np.uint8)
        if m.sum() < 200:
            continue
        m = _fill_holes(m)
        comps.append(m.astype(bool))
    return comps


def _fill_holes(m):
    ff = m.copy()
    mm = np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8)
    cv2.floodFill(ff, mm, (0, 0), 1)
    return (m | (1 - ff)).astype(np.uint8)


def _recover_dim(pre, cfg, existing):
    """Family A2: dim / partially occluded eggs via local luminance contrast."""
    Lb = pre["L"]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (81, 81))
    local_bg = cv2.GaussianBlur(cv2.morphologyEx(Lb, cv2.MORPH_OPEN, k), (0, 0), 13)
    contrast = Lb - local_bg
    rec = (contrast > cfg["recover_thresh"]).astype(np.uint8)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg["open_k"], cfg["open_k"]))
    rec = cv2.morphologyEx(rec, cv2.MORPH_OPEN, k_open)
    rec = cv2.morphologyEx(rec, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg["close_k"], cfg["close_k"])))
    H, W = rec.shape
    out = []
    for comp in _components(rec):
        af = comp.mean()
        if af < cfg["recover_min_area_frac"] or af > cfg["max_area_frac"]:
            continue
        if (comp & existing).sum() / max(comp.sum(), 1) > 0.3:
            continue
        if pre["S"][comp].mean() > cfg["max_mean_s"] * 1.15:
            continue
        if pre["L"][comp].mean() < cfg["min_mean_L"] * 0.75:
            continue
        out.append(comp)
    return out


def ellipses_edges(pre, cfg):
    """Family B: edge-ellipse candidates (for white-on-white scenes)."""
    w, L, S = pre["w"], pre["L"], pre["S"]
    H, W = w.shape
    ws = cv2.GaussianBlur(w, (0, 0), 1.5)
    gx = cv2.Sobel(ws, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(ws, cv2.CV_32F, 0, 1, ksize=3)
    gm = np.sqrt(gx * gx + gy * gy)
    gm = gm / (np.percentile(gm, cfg["ell_grad_pct"]) + 1e-6)
    E = (gm > cfg["ell_edge_thr"]).astype(np.uint8) * 255
    E = cv2.medianBlur(E, 3)
    Ed = cv2.dilate(E, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg["ell_dilate_k"], cfg["ell_dilate_k"])))
    cnts, _ = cv2.findContours(Ed, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cnts:
        if len(c) < 50 or cv2.contourArea(c) < 0.003 * H * W:
            continue
        try:
            (cx, cy), (a, b), ang = cv2.fitEllipse(c)
        except cv2.error:
            continue
        if a < 15 or b < 15:
            continue
        ea = np.pi * a * b / 4.0 / (H * W)
        if ea < cfg["ell_min_area"] or ea > cfg["ell_max_area"]:
            continue
        if max(a, b) / max(min(a, b), 1) > cfg["ell_max_aspect"]:
            continue
        t = np.linspace(0, 2 * np.pi, 96, endpoint=False)
        ca, sa = np.cos(np.radians(ang)), np.sin(np.radians(ang))
        ex = np.clip((cx + (a / 2) * np.cos(t) * ca - (b / 2) * np.sin(t) * sa).astype(int), 0, W - 1)
        ey = np.clip((cy + (a / 2) * np.cos(t) * sa + (b / 2) * np.sin(t) * ca).astype(int), 0, H - 1)
        hit = sum(1 for xx, yy in zip(ex, ey) if Ed[max(0, yy - 3):yy + 4, max(0, xx - 3):xx + 4].any())
        cov = hit / len(t)
        if cov < cfg["ell_min_cov"]:
            continue
        em = np.zeros((H, W), np.uint8)
        cv2.ellipse(em, ((cx, cy), (a, b), ang), 1, -1)
        out.append(dict(mask=em.astype(bool), coverage=float(cov)))
    return out


# --------------------------------------------------------------- features
def geom_stats(m):
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    if area < 30:
        return None
    hull = cv2.convexHull(c)
    ha = float(cv2.contourArea(hull)) + 1e-6
    solidity = area / ha
    if len(c) >= 5:
        (cx, cy), (w_, h_), ang = cv2.fitEllipse(c)
        ea = np.pi * w_ * h_ / 4.0 + 1e-6
        ell_fill = min(area, ea) / max(area, ea)
        aspect = max(w_, h_) / (min(w_, h_) + 1e-6)
    else:
        ell_fill, aspect = 0.0, 99.0
    H, W = m.shape[:2]
    pts = c.reshape(-1, 2)
    border_contact = float(((pts[:, 0] < 3) | (pts[:, 0] > W - 4) |
                            (pts[:, 1] < 3) | (pts[:, 1] > H - 4)).mean())
    return dict(area=area, solidity=float(solidity), ell_fill=float(ell_fill),
                aspect=float(aspect), border_contact=border_contact)


def region_features(pre, m):
    g = geom_stats(m)
    if g is None:
        return None
    sel = m.astype(bool)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    ring = (cv2.dilate(m.astype(np.uint8), k).astype(bool)) & (~sel)
    if ring.sum() < 50:
        ring = ~sel
    L, S, w = pre["L"], pre["S"], pre["w"]
    g.update(
        mean_L=float(L[sel].mean()), std_L=float(L[sel].std()),
        mean_S=float(S[sel].mean()),
        mean_w=float(w[sel].mean()), ring_w=float(w[ring].mean()),
        contrast_L=float(L[sel].mean() - L[ring].mean()),
        contrast_w=float(w[sel].mean() - w[ring].mean()),
        area_frac=float(sel.mean()),
    )
    return g


def gate_violations(f, cfg, family=None):
    """Names of hard gates a candidate fails (empty list = admissible)."""
    if f is None:
        return ["none"]
    v = []
    edge_family = (family == "ellipse") and not cfg.get("ell_contrast_gate", True)
    if f["area_frac"] < cfg["min_area_frac"]:
        v.append("area_lo")
    if f["area_frac"] > cfg["max_area_frac"]:
        v.append("area_hi")
    if f["solidity"] < cfg["min_solidity"]:
        v.append("solidity")
    if f["ell_fill"] < cfg["min_ell_fill"]:
        v.append("ell_fill")
    if f["aspect"] > cfg["max_aspect"]:
        v.append("aspect_hi")
    if f["aspect"] < cfg["min_aspect"]:
        v.append("aspect_lo")
    if f["border_contact"] > cfg["max_border_contact"]:
        v.append("border")
    if f["mean_S"] > cfg["max_mean_s"]:
        v.append("mean_S")
    if f["mean_L"] < cfg["min_mean_L"]:
        v.append("mean_L")
    if (not edge_family) and f["contrast_L"] < cfg["min_contrast_L"]:
        v.append("contrast_L")
    return v


def score_candidate(f, cfg, coverage=None, family=None):
    """Egg prior in [0,1]; hard gates return 0."""
    if f is None:
        return 0.0
    if gate_violations(f, cfg, family):
        return 0.0
    s = 0.0
    s += 0.22 * min(1.0, max(0.0, (f["solidity"] - cfg["min_solidity"]) / 0.12))
    s += 0.18 * min(1.0, max(0.0, (f["ell_fill"] - cfg["min_ell_fill"]) / 0.15))
    s += 0.08 * min(1.0, max(0.0, (cfg["max_aspect"] - f["aspect"]) / 1.0))
    s += 0.12 * min(1.0, max(0.0, (f["mean_L"] - 120) / 90.0))
    s += 0.08 * min(1.0, max(0.0, (70 - f["mean_S"]) / 65.0))
    s += 0.07 * min(1.0, max(0.0, (28 - f["std_L"]) / 22.0))
    s += 0.10 * min(1.0, max(0.0, f["contrast_L"] / 30.0))
    s += 0.08 * min(1.0, max(0.0, f["mean_w"]))
    s += 0.07 * min(1.0, max(0.0, f["contrast_w"] / 0.25))
    if coverage is not None:
        s = 0.85 * s + 0.15 * coverage
    return float(s)


# --------------------------------------------------------------- selection
def _iou(a, b):
    inter = np.logical_and(a, b).sum()
    if inter == 0:
        return 0.0
    return inter / float(np.logical_or(a, b).sum())


def select_instances(scored, cfg):
    """scored: list of (mask, score). Greedy NMS by score."""
    scored = sorted(scored, key=lambda x: -x[1])
    kept = []
    for m, s in scored:
        if s < cfg["score_keep"]:
            continue
        if any(_iou(m, km) > cfg["iou_dup"] for km, _ in kept):
            continue
        kept.append((m, s))
    return kept


def refine_mask(m, cfg):
    m = m.astype(np.uint8)
    if cfg["fill_holes"]:
        m = _fill_holes(m)
    if cfg["hull_smooth"]:
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        mh = np.zeros_like(m)
        cv2.drawContours(mh, [cv2.convexHull(c) for c in cnts], -1, 1, -1)
        m = mh
    if cfg["ellipse_fit"]:
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if cnts:
            c = max(cnts, key=cv2.contourArea)
            if len(c) >= 5:
                me = np.zeros_like(m)
                cv2.ellipse(me, cv2.fitEllipse(c), 1, -1)
                m = me
    return m.astype(bool)


def segment_debug(img, cfg_in=None):
    """Full pipeline returning (union mask, debug info)."""
    cfg = _cfg(cfg_in)
    H, W = img.shape[:2]
    pre = preprocess(img, cfg)

    cands = []
    for m in blobs_whiteness(pre, cfg):
        f = region_features(pre, m)
        cands.append((m, f, None, "blob"))
    if cfg["ellipse_enabled"]:
        for c in ellipses_edges(pre, cfg):
            f = region_features(pre, c["mask"])
            cands.append((c["mask"], f, c["coverage"], "ellipse"))

    scored = []
    for m, f, cov, fam in cands:
        s = score_candidate(f, cfg, cov, family=fam)
        if s > 0:
            scored.append((m, s, fam, f))

    kept = select_instances([(m, s) for m, s, _, _ in scored], cfg)
    kept_masks = [k[0] for k in kept]
    kept_scores = [k[1] for k in kept]

    # shadow & relative-area pruning
    if len(kept_masks) > 1:
        feats = [region_features(pre, m) for m in kept_masks]
        Ls = [f["mean_L"] for f in feats]
        order_keep = [i for i in range(len(kept_masks)) if Ls[i] >= cfg["shadow_L_ratio"] * max(Ls)]
        kept_masks = [kept_masks[i] for i in order_keep]
        kept_scores = [kept_scores[i] for i in order_keep]
        feats = [feats[i] for i in order_keep]
    if len(kept_masks) > 1:
        feats = [region_features(pre, m) for m in kept_masks]
        amax = max(f["area"] for f in feats)
        keep2 = [i for i, f in enumerate(feats) if f["area"] >= cfg["rel_area_min"] * amax]
        kept_masks = [kept_masks[i] for i in keep2]
        kept_scores = [kept_scores[i] for i in keep2]

    if not kept_masks and cfg.get("fallback_single_gate", False):
        best = None
        for m, f, cov, fam in cands:
            if f is None:
                continue
            viol = gate_violations(f, cfg, fam)
            if len(viol) != 1 or viol[0] == "area_hi":
                continue
            # ungated prior: temporarily admit the candidate by relaxing the one failed gate
            c2 = dict(cfg)
            if viol[0] == "contrast_L":
                c2["min_contrast_L"] = min(c2["min_contrast_L"], f["contrast_L"])
            elif viol[0] == "solidity":
                c2["min_solidity"] = min(c2["min_solidity"], f["solidity"])
            elif viol[0] == "ell_fill":
                c2["min_ell_fill"] = min(c2["min_ell_fill"], f["ell_fill"])
            elif viol[0] == "aspect_hi":
                c2["max_aspect"] = max(c2["max_aspect"], f["aspect"])
            elif viol[0] == "aspect_lo":
                c2["min_aspect"] = min(c2["min_aspect"], f["aspect"])
            elif viol[0] == "border":
                c2["max_border_contact"] = max(c2["max_border_contact"], f["border_contact"])
            elif viol[0] == "mean_L":
                c2["min_mean_L"] = min(c2["min_mean_L"], f["mean_L"])
            elif viol[0] == "mean_S":
                c2["max_mean_s"] = max(c2["max_mean_s"], f["mean_S"])
            elif viol[0] == "area_lo":
                c2["min_area_frac"] = min(c2["min_area_frac"], f["area_frac"])
            s = score_candidate(f, c2, cov, family=fam)
            if s >= cfg.get("fallback_min_prior", 0.40) and (best is None or s > best[1]):
                best = (m, s)
        if best is not None:
            kept_masks.append(best[0])
            kept_scores.append(round(best[1], 3))

    union = np.zeros((H, W), np.uint8)
    final_masks = []
    for m in kept_masks:
        mr = refine_mask(m, cfg)
        final_masks.append(mr)
        union |= mr.astype(np.uint8)

    dbg = dict(cfg=cfg, n_candidates=len(cands), n_scored=len(scored),
               n_kept=len(final_masks), kept_scores=[round(s, 3) for s in kept_scores],
               families=[f for _, _, f, _ in scored[:8]])
    return union, dbg


def segment(img, cfg_in=None, debug=False):
    union, dbg = segment_debug(img, cfg_in)
    if debug:
        return union, dbg
    return union


# --------------------------------------------------------------------- driver
def load_split(name):
    sp = json.load(open(os.path.join(OUT_DIR, "splits", "splits.json")))
    return sp[name]


def run_set(set_name, cfg=None, tag="current", save=True, verbose=True):
    ids = load_split(set_name)
    paths = {img_id(p): p for p in list_images()}
    out_dir = os.path.join(OUT_DIR, "classical", tag)
    os.makedirs(out_dir, exist_ok=True)
    results = []
    t0 = time.time()
    for iid in ids:
        img = imread_rgb(paths[iid])
        mask = segment(img, cfg)
        results.append(dict(id=iid, mask=mask))
        if save:
            save_mask(os.path.join(out_dir, f"{iid}.png"), mask)
    if verbose:
        print(f"[{tag}] {set_name}: {len(ids)} images in {time.time()-t0:.1f}s")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["dev", "eval", "both"], default="dev")
    ap.add_argument("--tag", default="current")
    args = ap.parse_args()
    for s in (["dev", "eval"] if args.set == "both" else [args.set]):
        run_set(s, None, args.tag)


if __name__ == "__main__":
    main()
