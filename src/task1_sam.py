"""Task 1 - Egg segmentation with a pretrained model (SAM ViT-B).

The dataset is a *classification* set (egg / not-damaged) with no masks, so we
generate pseudo-ground-truth with Segment Anything (SAM ViT-B):

  1. Encode each 640x640 image once with the SAM image encoder.
  2. Prompt SAM with a dense 20x20 grid of points, streamed in small chunks
     (the decoder is cheap; holding all 400x3 logits is not).
  3. Screen every candidate at the decoder's native 256x256 resolution with an
     "egg prior":
       - geometry: area, solidity, ellipse fill, aspect ratio
       - appearance: high Lab-L, low saturation, brightness homogeneity,
         contrast against a surrounding ring
       - SAM's own predicted IoU
     Candidates are kept as compact summaries (packed bitsets) so peak RAM
     stays ~1.1 GB.
  4. De-duplicate survivors (IoU / containment), re-decode ONLY the top
     finalists at full 640x640 resolution from their seed prompt, and union
     them into the per-image binary mask (eggs = foreground).

Outputs:
    outputs/sam_masks/<id>.png        binary union mask (pseudo-ground-truth)
    outputs/sam_masks/meta/<id>.json  per-instance details + candidate stats

Usage:
    python src/task1_sam.py            # all 110 images (resumable)
    python src/task1_sam.py --ids not_damaged_100 not_damaged_101
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.common import (OUT_DIR, SAM_DIR, WEIGHTS_DIR, img_id, imread_rgb,
                        list_images, save_json, save_mask)

GRID = 16               # 16x16 = 256 prompt points
CHUNK = 4               # prompts decoded per forward (fastest per-prompt on 2-core CPU)
MIN_SCORE = 0.80        # min SAM IoU prediction to keep a candidate
MIN_AREA_FRAC = 0.004   # ignore tiny masks (<0.4% of image)
MAX_AREA_FRAC = 0.40    # ignore huge masks (>40% of image)
MAX_BORDER_CONTACT = 0.12  # reject masks whose contour mostly hugs the image border
MAX_MEAN_S = 40.0       # eggs are near-white; saturated masks are hands/lids/leaves/fabric
REL_AREA_MIN = 0.15     # drop instances < 15% the area of the largest instance
ABS_AREA_MIN = 0.02     # an egg is never <2% of the image (640x640: ~8200 px)
DEDUPE_IOU = 0.85       # candidates more similar than this are merged
CONTAIN_FRAC = 0.80     # drop candidate if >=80% inside a higher-ranked one
TOPK_FULL = 12          # finalists re-decoded at full resolution
EGG_SCORE_KEEP = 0.45   # minimum egg prior for the union mask

META_DIR = os.path.join(SAM_DIR, "meta")
os.makedirs(META_DIR, exist_ok=True)


# ----------------------------------------------------------------- geometry
def mask_geometry(m):
    """Area, solidity, ellipse-fill, aspect ratio for a binary mask."""
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    if area < 30:
        return None
    hull = cv2.convexHull(c)
    hull_area = float(cv2.contourArea(hull)) + 1e-6
    solidity = area / hull_area
    if len(c) >= 5:
        (cx, cy), (w, h), ang = cv2.fitEllipse(c)
        ell_area = np.pi * w * h / 4.0 + 1e-6
        ell_fill = min(area, ell_area) / max(area, ell_area)
    else:
        w = h = 1.0
        ell_fill = 0.0
    aspect = max(w, h) / (min(w, h) + 1e-6)
    # fraction of the outer contour that runs along the image border (within 3 px)
    H, W = m.shape[:2]
    c_pts = c.reshape(-1, 2)
    on_border = ((c_pts[:, 0] < 3) | (c_pts[:, 0] > W - 4) |
                 (c_pts[:, 1] < 3) | (c_pts[:, 1] > H - 4))
    border_contact = float(on_border.mean()) if len(c_pts) else 0.0
    return dict(area=area, solidity=float(solidity), ell_fill=float(ell_fill),
                aspect=float(aspect), w=float(w), h=float(h),
                border_contact=border_contact)


# ----------------------------------------------------------------- appearance
def mask_appearance(img_small, m, _cache={}):
    """Colour stats inside the mask and contrast against its surrounding ring."""
    key = id(img_small)
    if key not in _cache:
        _cache.clear()
        _cache[key] = (cv2.cvtColor(img_small, cv2.COLOR_RGB2LAB), cv2.cvtColor(img_small, cv2.COLOR_RGB2HSV))
    lab, hsv = _cache[key]
    sel = m.astype(bool)
    L = lab[..., 0].astype(np.float32)[sel]
    S = hsv[..., 1].astype(np.float32)[sel]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    ring = (cv2.dilate(m.astype(np.uint8), k).astype(bool)) & (~sel)
    if ring.sum() < 30:
        ring = ~sel
    Lr = lab[..., 0].astype(np.float32)[ring]
    Sr = hsv[..., 1].astype(np.float32)[ring]
    return dict(
        mean_L=float(L.mean()), std_L=float(L.std()), mean_S=float(S.mean()),
        ring_L=float(Lr.mean()), ring_S=float(Sr.mean()),
        contrast_L=float(L.mean() - Lr.mean()),
    )


def egg_prior(geom, app, sam_score):
    """Egg-likeness score in [0, 1]; 0 = hard reject."""
    if geom["solidity"] < 0.86:
        return 0.0
    if geom["aspect"] > 2.6 or geom["aspect"] < 1.02:
        return 0.0
    if geom["ell_fill"] < 0.78:
        return 0.0
    if geom.get("border_contact", 0.0) > MAX_BORDER_CONTACT:
        return 0.0
    if app["mean_S"] > MAX_MEAN_S:
        return 0.0
    s = 0.0
    s += 0.30 * min(1.0, max(0.0, (geom["solidity"] - 0.86) / 0.10))
    s += 0.25 * min(1.0, max(0.0, (geom["ell_fill"] - 0.78) / 0.15))
    s += 0.10 * min(1.0, max(0.0, (2.6 - geom["aspect"]) / 1.0))
    s += 0.15 * min(1.0, max(0.0, (app["mean_L"] - 120) / 90.0))
    s += 0.10 * min(1.0, max(0.0, (70 - app["mean_S"]) / 65.0))
    s += 0.10 * min(1.0, max(0.0, (28 - app["std_L"]) / 22.0))
    s += 0.10 * min(1.0, max(0.0, app["contrast_L"] / 25.0))
    s *= (0.6 + 0.4 * sam_score)
    return float(s)


# ----------------------------------------------------------------- dedupe on bitsets
def iou_bits(a, b, area_a=None, area_b=None):
    """IoU of two packed bitsets (256x256 masks)."""
    inter = int(np.unpackbits(np.packbits(a) & np.packbits(b), count=-1).sum()) if False else None
    return None


# decode helpers --------------------------------------------------------------
def _decode_chunk(pred, pts_xy, img_shape):
    """Low-res decode for a chunk of single-point prompts -> (B,3,256,256), (B,3)."""
    p = torch.tensor(pts_xy, dtype=torch.float32).unsqueeze(1)      # B x 1 x 2
    p = pred.transform.apply_coords_torch(p, img_shape[:2])
    lbl = torch.ones((p.shape[0], 1), dtype=torch.int)
    with torch.inference_mode():
        se, de = pred.model.prompt_encoder(points=(p, lbl), boxes=None, masks=None)
        lr, iou = pred.model.mask_decoder(
            image_embeddings=pred.features,
            image_pe=pred.model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=se, dense_prompt_embeddings=de,
            multimask_output=True)
    return lr.numpy(), iou.numpy()


def _decode_full_single(pred, pt_xy):
    """Full-res decode for one point prompt -> (3, H, W) bool masks, (3,) scores."""
    p = torch.tensor([pt_xy], dtype=torch.float32).unsqueeze(1)      # 1 x 1 x 2
    p = pred.transform.apply_coords_torch(p, pred.original_size)
    lbl = torch.ones((1, 1), dtype=torch.int)
    with torch.inference_mode():
        masks, scores, _ = pred.predict_torch(p, lbl, multimask_output=True, return_logits=False)
    return masks[0].numpy(), scores[0].numpy()


def process_image(pred, path):
    img = imread_rgb(path)
    H, W = img.shape[:2]
    img_small = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(img_small, cv2.COLOR_RGB2LAB)
    hsv = cv2.cvtColor(img_small, cv2.COLOR_RGB2HSV)

    ys = (np.arange(GRID) + 0.5) / GRID * H
    xs = (np.arange(GRID) + 0.5) / GRID * W
    pts = np.array([(x, y) for y in ys for x in xs], dtype=np.float32)

    with torch.inference_mode():
        pred.set_image(img)

    n_raw = 0
    kept = []          # compact candidate summaries (mask256 kept as packed bits)
    kept_masks = []    # 256x256 bool for dedupe (small: 64 KB each; cap ~200)
    for i in range(0, len(pts), CHUNK):
        chunk = pts[i:i + CHUNK]
        lr, iou = _decode_chunk(pred, chunk, img.shape)
        for b in range(lr.shape[0]):
            for k in range(3):
                if iou[b, k] < MIN_SCORE:
                    continue
                n_raw += 1
                m256 = lr[b, k] > 0.0
                af = float(m256.mean())
                if af < max(MIN_AREA_FRAC, ABS_AREA_MIN) or af > MAX_AREA_FRAC:
                    continue
                geom = mask_geometry(m256.astype(np.uint8))
                if geom is None:
                    continue
                app = mask_appearance(img_small, m256)
                es = egg_prior(geom, app, float(iou[b, k]))
                if es <= 0:
                    continue
                # dedupe against kept
                dup = False
                area = m256.sum()
                for j, km in enumerate(kept_masks):
                    inter = np.logical_and(m256, km).sum()
                    if inter:
                        iou_m = inter / float(area + km.sum() - inter)
                        if iou_m > DEDUPE_IOU:
                            dup = True
                            if es > kept[j]["egg_score"]:
                                kept[j].update(egg_score=es, sam_score=float(iou[b, k]),
                                               seed=tuple(map(float, chunk[b])), k=int(k),
                                               area_frac=af, **geom, **app)
                            break
                if dup:
                    continue
                kept.append(dict(egg_score=es, sam_score=float(iou[b, k]), seed=tuple(map(float, chunk[b])),
                                 k=int(k), area_frac=af, **geom, **app))
                kept_masks.append(m256)
        # prune: keep memory bounded
        if len(kept) > 220:
            order = np.argsort([-c["egg_score"] for c in kept])[:150]
            kept = [kept[j] for j in order]
            kept_masks = [kept_masks[j] for j in order]

    # containment prune: drop candidate if >=CONTAIN_FRAC of it lies inside a stronger candidate
    sizes = np.array([m.sum() for m in kept_masks], dtype=np.float64)
    alive = [True] * len(kept)
    order = np.argsort([-c["egg_score"] for c in kept])
    for a_pos, i in enumerate(order):
        if not alive[i]:
            continue
        mi = kept_masks[i]
        si = sizes[i]
        for j in order[a_pos + 1:]:
            if not alive[j]:
                continue
            inter = np.logical_and(mi, kept_masks[j]).sum()
            if inter / si > CONTAIN_FRAC:
                alive[j] = False
    kept = [c for c, a in zip(kept, alive) if a]

    # finalists: top-K by egg score, re-decode at full res from the seed prompt
    finalists = sorted(kept, key=lambda c: -c["egg_score"])[:TOPK_FULL]
    finals = []
    for c in finalists:
        masks_full, scores_full = _decode_full_single(pred, list(c["seed"]))
        m = masks_full[c["k"]]
        af = float(m.mean())
        if af < MIN_AREA_FRAC or af > MAX_AREA_FRAC:
            continue
        geom = mask_geometry(m.astype(np.uint8))
        if geom is None:
            continue
        geom["area_frac"] = float(af)
        geom.pop("area", None)
        # appearance at 256 res for consistency with the prior's calibration
        m256 = cv2.resize(m.astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST).astype(bool)
        app = mask_appearance(img_small, m256)
        es = egg_prior(dict(geom, area=geom["area_frac"] * 256 * 256), app, c["sam_score"])
        c2 = dict(c)
        c2.pop("egg_score", None)
        c2.update(geom=geom, app=app, egg_score=es, mask_full=m)
        finals.append(c2)

    finals.sort(key=lambda c: -c["egg_score"])
    selected = []
    sel_masks = []
    for c in finals:
        if c["egg_score"] < EGG_SCORE_KEEP:
            continue
        m = c["mask_full"]
        if any(np.logical_and(m, s).sum() / (min(m.sum(), s.sum()) + 1e-6) > 0.5 for s in sel_masks):
            continue
        selected.append(c)
        sel_masks.append(m)

    # drop shadow-like instances: much darker than the brightest accepted instance
    if len(sel_masks) > 1:
        Ls = [c["app"]["mean_L"] for c in selected]
        Lmax = max(Ls)
        keep = [i for i, L in enumerate(Ls) if L >= 0.55 * Lmax]   # 0.72 dropped shaded (but real) eggs; shadows are ~0.3*Lmax
        selected = [selected[i] for i in keep]
        sel_masks = [sel_masks[i] for i in keep]

    # drop large low-confidence false positives (e.g. white plate/cloth patches):
    # a secondary instance that is both weaker than the best-scoring egg and >=1.8x its area
    # is a background region, not an egg
    if len(sel_masks) > 1:
        areas = [int(m.sum()) for m in sel_masks]
        bi = int(np.argmax([c["egg_score"] for c in selected]))
        best_es, best_area = selected[bi]["egg_score"], areas[bi]
        keep_idx = [i for i in range(len(selected))
                    if i == bi or not (selected[i]["egg_score"] < 0.85 * best_es
                                       and areas[i] >= 1.8 * best_area)]
        selected = [selected[i] for i in keep_idx]
        sel_masks = [sel_masks[i] for i in keep_idx]

    # drop noise instances that are tiny compared with the largest instance
    if len(sel_masks) > 1:
        areas = [int(m.sum()) for m in sel_masks]
        amax = max(areas)
        keep_idx = [i for i, a in enumerate(areas) if a >= REL_AREA_MIN * amax]
        selected = [selected[i] for i in keep_idx]
        sel_masks = [sel_masks[i] for i in keep_idx]

    if not sel_masks:
        # relaxed retry pass: occluded eggs fail the strict geometry gates
        for c in sorted(kept, key=lambda c: -c["egg_score"])[:TOPK_FULL]:
            masks_full, scores_full = _decode_full_single(pred, list(c["seed"]))
            m = masks_full[c["k"]]
            af = float(m.mean())
            if af < 0.01 or af > 0.30:
                continue
            geom = mask_geometry(m.astype(np.uint8))
            if geom is None or geom["solidity"] < 0.80 or geom["ell_fill"] < 0.70:
                continue
            m256 = cv2.resize(m.astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST).astype(bool)
            app = mask_appearance(img_small, m256)
            if app["mean_L"] < 150 or app["mean_S"] > MAX_MEAN_S:
                continue
            geom["area_frac"] = af
            geom.pop("area", None)
            c2 = dict(c); c2.pop("egg_score", None)
            c2.update(geom=geom, app=app, egg_score=0.5, mask_full=m, relaxed=True)
            if c["egg_score"] >= 0.30:   # require reasonable prior evidence even in relaxed mode
                sel_masks.append(m)
                selected.append(c2)
                break

    union = np.zeros((H, W), np.uint8)
    for m in sel_masks:
        union |= m.astype(np.uint8)

    def _clean(c):
        return {k: v for k, v in c.items() if k != "mask_full"}

    meta = dict(
        id=img_id(path), n_candidates_raw=n_raw, n_candidates_kept=len(kept),
        n_finalists=len(finalists), n_instances=len(selected),
        instances=[_clean(c) for c in selected],
        runner_ups=[_clean(c) for c in finals if all(c is not s for s in selected)][:8],
    )
    return union, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    paths = list_images()
    if args.ids:
        want = set(args.ids)
        paths = [p for p in paths if img_id(p) in want]

    todo = [p for p in paths if args.ids or args.force or not os.path.exists(os.path.join(SAM_DIR, img_id(p) + ".png"))]
    print(f"{len(todo)} images to process")
    if not todo:
        return

    from src.common import load_sam
    pred = load_sam(args.weights or os.path.join(WEIGHTS_DIR, "sam_vit_b_01ec64.pth"))
    t0 = time.time()
    for i, p in enumerate(todo):
        union, meta = process_image(pred, p)
        save_mask(os.path.join(SAM_DIR, img_id(p) + ".png"), union)
        save_json(meta, os.path.join(META_DIR, img_id(p) + ".json"))
        print(f"[{i+1}/{len(todo)}] {img_id(p)}: {meta['n_instances']} inst, {union.mean()*100:.1f}% px "
              f"({time.time()-t0:.0f}s elapsed)", flush=True)


if __name__ == "__main__":
    main()
