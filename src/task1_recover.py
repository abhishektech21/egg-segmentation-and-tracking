"""Second-chance recovery pass for images where the strict egg prior found nothing.

The strict SAM pipeline (task1_sam.py) gates candidates with hard shape/appearance
priors calibrated on clean single-egg shots; 13/110 images (egg in salt, on steel,
against white tray, occluded by hand, etc.) yield zero candidates there.  This script
re-runs those images with a *relaxed* prior that admits merged/occluded masks,
saves the top candidates as a montage for visual review, and -- with --commit --
writes the human-picked candidate into outputs/sam_masks/ (full-res re-decode from
the same seed prompt; mask + meta in the same format as task1_sam.py).

Usage:
  python src/task1_recover.py --review               # montage for all zero-instance imgs
  python src/task1_recover.py --review --ids not_damaged_106 not_damaged_116
  python src/task1_recover.py --commit spec.json     # spec: {img_id: candidate_index}
"""
import argparse, json, os, sys
import numpy as np, cv2, torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.common import list_images, imread_rgb, img_id, load_sam, save_mask, save_json, ROOT, WEIGHTS_DIR
import src.task1_sam as T1

SAM = os.path.join(ROOT, "outputs", "sam_masks")
META = os.path.join(SAM, "meta")
CAND = os.path.join(SAM, "cand")
PEEK = os.path.join(os.path.dirname(ROOT), "work", "peek")


def relaxed_score(geom, app, sam):
    """Relaxed egg prior: admits merged/occluded masks that the strict prior rejects."""
    if geom["solidity"] < 0.55: return 0.0
    if geom["ell_fill"] < 0.45: return 0.0
    if geom["aspect"] > 3.2: return 0.0
    if geom["border_contact"] > 0.62: return 0.0
    if app["mean_L"] < 110 or app["mean_S"] > 45: return 0.0
    s = 0.25 * min(1, max(0, (geom["solidity"] - 0.55) / 0.4))
    s += 0.20 * min(1, max(0, (geom["ell_fill"] - 0.45) / 0.4))
    s += 0.15 * min(1, max(0, (app["mean_L"] - 110) / 110))
    s += 0.10 * min(1, max(0, (45 - app["mean_S"]) / 45))
    s += 0.10 * min(1, max(0, (30 - app["std_L"]) / 25))
    s += 0.10 * min(1, max(0, app["contrast_L"] / 60))
    return s * (0.6 + 0.4 * sam)


def zero_ids():
    ids = sorted(f[:-4] for f in os.listdir(SAM) if f.endswith(".png"))
    out = []
    for i in ids:
        p = f"{META}/{i}.json"
        if os.path.exists(p) and json.load(open(p))["n_instances"] == 0:
            out.append(i)
    return out


def candidates_for(pred, img, topk=4):
    H, W = img.shape[:2]
    img_small = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
    ys = (np.arange(T1.GRID) + 0.5) / T1.GRID * H
    xs = (np.arange(T1.GRID) + 0.5) / T1.GRID * W
    pts = np.array([(x, y) for y in ys for x in xs], np.float32)
    with torch.inference_mode():
        pred.set_image(img)
    cands = []
    for i in range(0, len(pts), T1.CHUNK):
        chunk = pts[i:i + T1.CHUNK]
        lr, iou = T1._decode_chunk(pred, chunk, img.shape)
        for b in range(lr.shape[0]):
            for k in range(3):
                if iou[b, k] < 0.80: continue
                m256 = lr[b, k] > 0.0
                af = float(m256.mean())
                if af < 0.008 or af > 0.6: continue
                geom = T1.mask_geometry(m256.astype(np.uint8))
                if geom is None: continue
                app = T1.mask_appearance(img_small, m256)
                es = relaxed_score(geom, app, float(iou[b, k]))
                if es > 0:
                    cands.append(dict(m=m256, sam=float(iou[b, k]), es=float(es), af=af,
                                      seed=(float(chunk[b][0]), float(chunk[b][1])), k=int(k)))
    cands.sort(key=lambda c: -c["es"])
    kept = []
    for c in cands:
        dup = False
        for u in kept:
            inter = np.logical_and(c["m"], u["m"]).sum()
            if inter / max(u["m"].sum(), 1) > 0.6:
                dup = True; break
        if not dup: kept.append(c)
    return kept[:topk]


def overlay(bgr, m256):
    out = bgr.copy()
    mm = cv2.resize(m256.astype(np.uint8), (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    out[mm] = (0.55 * out[mm] + 0.45 * np.array([0, 255, 0])).astype(np.uint8)
    cnts, _ = cv2.findContours(mm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (255, 0, 0), 2)
    return out


def review(ids, topk, weights=None):
    os.makedirs(CAND, exist_ok=True)
    pred = load_sam(weights or os.path.join(WEIGHTS_DIR, "sam_vit_b_01ec64.pth"))
    paths = {img_id(p): p for p in list_images()}
    tiles = []
    for iid in ids:
        img = imread_rgb(paths[iid])
        kept = candidates_for(pred, img, topk)
        np.savez_compressed(f"{CAND}/{iid}.npz", **{f"m{j}": c["m"] for j, c in enumerate(kept)})
        save_json([{k: v for k, v in c.items() if k != "m"} for c in kept], f"{CAND}/{iid}.json")
        row = [cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), (256, 256))]
        for j, c in enumerate(kept):
            ov = cv2.resize(overlay(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), c["m"]), (256, 256))
            cv2.putText(ov, f"{j}: {c['es']:.2f}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
            cv2.putText(ov, f"{j}: {c['es']:.2f}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
            row.append(ov)
        while len(row) < 1 + topk:
            row.append(np.zeros((256, 256, 3), np.uint8))
        tiles.append(np.hstack(row))
        print(iid, [round(c["es"], 2) for c in kept], flush=True)
    if tiles:
        m = np.vstack(tiles)
        for r, iid in enumerate(ids):
            cv2.putText(m, iid.replace("not_damaged_", "#"), (4, r * 256 + 250), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
        out = os.path.join(PEEK, "recover_cands.jpg")
        cv2.imwrite(out, m, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print("montage:", out)


def commit(spec_path):
    """spec: {img_id: candidate_index}; re-decodes the candidate at full resolution."""
    spec = json.load(open(spec_path))
    pred = load_sam(os.path.join(WEIGHTS_DIR, "sam_vit_b_01ec64.pth"))
    paths = {img_id(p): p for p in list_images()}
    for iid, j in spec.items():
        cand = json.load(open(f"{CAND}/{iid}.json"))[j]
        img = imread_rgb(paths[iid]); H, W = img.shape[:2]
        img_small = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
        with torch.inference_mode():
            pred.set_image(img)
        masks_full, scores_full = T1._decode_full_single(pred, list(cand["seed"]))
        m = masks_full[cand["k"]].astype(bool)
        if float(m.mean()) < 0.005:              # fall back to the 256-res prompt choice
            m = cv2.resize(cand_m256(f"{CAND}/{iid}.npz", j), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        geom = T1.mask_geometry(m.astype(np.uint8)) or {}
        geom.pop("area", None)
        m256 = cv2.resize(m.astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST).astype(bool)
        app = T1.mask_appearance(img_small, m256)
        area_frac = float(m.mean())
        inst = dict(sam_score=cand["sam"], seed=cand["seed"], k=cand["k"], area_frac=area_frac,
                    egg_score=cand["es"], source="recover", **geom, **app)
        meta = json.load(open(f"{META}/{iid}.json"))
        meta["n_instances"] = 1
        meta["instances"] = [inst]
        meta["recovered_from_zero"] = True
        save_mask(os.path.join(SAM, iid + ".png"), m.astype(np.uint8))
        save_json(meta, f"{META}/{iid}.json")
        # overlay for eyeballing
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        ov = overlay(bgr, m256)
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(ov, cnts, -1, (255, 0, 0), 2)
        cv2.imwrite(f"{CAND}/{iid}_committed.jpg", ov)
        print(f"{iid}: cand {j} -> area {area_frac*100:.1f}%  sam {cand['sam']:.2f}  L {app['mean_L']:.0f}")


def cand_m256(npz_path, j):
    return np.load(npz_path)[f"m{j}"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--review", action="store_true")
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--commit", default=None)
    ap.add_argument("--topk", type=int, default=4)
    args = ap.parse_args()
    if args.commit:
        commit(args.commit)
    elif args.review:
        review(args.ids or zero_ids(), args.topk)


if __name__ == "__main__":
    main()
