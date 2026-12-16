"""Task 4 - Egg detection + tracking on the YouTube video.

Pipeline (per frame, run at 640x360 for speed -> upscaled for display):
  1. Frame gate: skip title/text cards (very few near-white pixels).
  2. Classical egg detector (same family as Task 2, video-tuned):
     whiteness map -> hysteresis threshold -> morphology -> connected
     components -> geometry/colour gates -> egg score.
  3. Touching-egg split: if a blob is too elongated for one egg, split it
     with distance-transform peaks + watershed into individual instances.
  4. Tracking: constant-velocity Kalman filter per track + Hungarian
     assignment on (centre distance, area consistency); tracks coast for a
     few frames through occlusion/misses, and are confirmed after N hits.
  5. Output: annotated video + per-frame track table (CSV/JSON).

Usage:
    python src/task4_track.py --video path/to/video.mp4 --out outputs/video_tracking
"""
import argparse
import csv
import json
import os
import sys
import time

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.common import OUT_DIR, save_json

# ------------------------------------------------------------------ config
DET_CFG = dict(
    use_otsu=False,
    w_low=0.74,
    w_high=0.84,
    min_area_frac=0.0012,
    max_area_frac=0.25,
    min_solidity=0.70,
    min_ell_fill=0.66,
    max_aspect=2.9,
    min_aspect=1.0,
    max_border_contact=0.25,
    max_mean_s=70.0,
    min_mean_L=190.0,
    min_contrast_L=30.0,
    score_keep=0.45,
    rel_area_min=0.20,       # drops the small white text labels (12% of egg area)
    shadow_L_ratio=0.6,
    open_k=3,
    close_k=7,
    blur_sigma=1.0,
    recover_enabled=False,
)
BRIGHT_FRAC_GATE = 0.008   # title cards have <0.2% near-white pixels
CARD_FRAC_GATE = 0.50      # >=50% flat green/olive graphic area => title card (scene boundary)
CARD_PERSIST = 8           # consecutive title-card frames before tracks are retired (0.33 s)
SPLIT_ASPECT = 1.75        # blob aspect above this is probably 2 touching eggs
TRACK_WORK_W, TRACK_WORK_H = 640, 360

# track colours (BGR)
COLORS = [(60, 200, 60), (255, 120, 40), (60, 60, 255), (0, 220, 255), (255, 0, 200), (0, 140, 255)]


# ------------------------------------------------------------------ detection
def whiteness(img_rgb, sigma=1.0):
    b = cv2.GaussianBlur(img_rgb, (0, 0), sigma) if sigma > 0 else img_rgb
    lab = cv2.cvtColor(b, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(b, cv2.COLOR_RGB2HSV).astype(np.float32)
    w = np.clip(lab[..., 0] / 255.0, 0, 1) * np.clip(1 - hsv[..., 1] / 255.0, 0, 1)
    return w, lab[..., 0], hsv[..., 1]


def _geom(m):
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
    bc = float(((pts[:, 0] < 3) | (pts[:, 0] > W - 4) | (pts[:, 1] < 3) | (pts[:, 1] > H - 4)).mean())
    return dict(area=area, solidity=float(solidity), ell_fill=float(ell_fill),
                aspect=float(aspect), border_contact=bc)


def _score(g, mean_L, mean_S, std_L, contrast, area_frac, cfg):
    if area_frac < cfg["min_area_frac"] or area_frac > cfg["max_area_frac"]:
        return 0.0
    if g["solidity"] < cfg["min_solidity"] or g["ell_fill"] < cfg["min_ell_fill"]:
        return 0.0
    if g["aspect"] > cfg["max_aspect"] or g["aspect"] < cfg["min_aspect"]:
        return 0.0
    if g["border_contact"] > cfg["max_border_contact"]:
        return 0.0
    if mean_S > cfg["max_mean_s"] or mean_L < cfg["min_mean_L"] or contrast < cfg["min_contrast_L"]:
        return 0.0
    s = 0.0
    s += 0.30 * min(1.0, max(0.0, (g["solidity"] - cfg["min_solidity"]) / 0.15))
    s += 0.25 * min(1.0, max(0.0, (g["ell_fill"] - cfg["min_ell_fill"]) / 0.15))
    s += 0.10 * min(1.0, max(0.0, (cfg["max_aspect"] - g["aspect"]) / 1.0))
    s += 0.15 * min(1.0, max(0.0, (mean_L - 150) / 90.0))
    s += 0.10 * min(1.0, max(0.0, (70 - mean_S) / 65.0))
    s += 0.10 * min(1.0, max(0.0, (28 - std_L) / 22.0))
    s += 0.10 * min(1.0, max(0.0, contrast / 60.0))
    return float(s)


def split_touching(blob_mask, L_map, n_expected=2, min_area=60):
    """Split an oversized/elongated blob into egg instances via watershed."""
    m = blob_mask.astype(np.uint8)
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    # smooth distance map, find local maxima
    ds = cv2.GaussianBlur(dist, (0, 0), 3)
    for q in (0.55, 0.45, 0.35):
        pk = (ds >= ds.max() * q)
        npk, lab_pk = cv2.connectedComponents(pk.astype(np.uint8))
        if npk - 1 >= 2:
            break
    peaks = [i for i in range(1, npk) if (lab_pk == i).sum() >= 4]
    if len(peaks) < 2:
        return [blob_mask]
    markers = np.zeros_like(m, dtype=np.int32)
    for i, p in enumerate(peaks[:max(n_expected, 2)]):
        markers[lab_pk == p] = i + 1
    markers[(m > 0) & (markers == 0)] = len(peaks[:max(n_expected, 2)]) + 1
    img3 = cv2.cvtColor(np.clip(L_map, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    cv2.watershed(img3, markers)
    parts = []
    for i in range(1, len(peaks[:max(n_expected, 2)]) + 1):
        pm = ((markers == i) & (m > 0)).astype(np.uint8)
        if pm.sum() >= min_area:
            parts.append(pm.astype(bool))
    return parts if len(parts) >= 1 else [blob_mask]


def detect(img_rgb, cfg=DET_CFG):
    """Return list of instance dicts {mask, cx, cy, area, bbox, score}."""
    H, W = img_rgb.shape[:2]
    w, L, S = whiteness(img_rgb, cfg["blur_sigma"])
    bright_frac = float((L > 230).mean())
    if bright_frac < BRIGHT_FRAC_GATE:
        # No plausible egg pixels. Two different situations share this gate:
        #   - a title card: a flat saturated (olive-green) graphic filling most of
        #     the frame -> scene boundary, tracks must be retired;
        #   - an in-scene occluded frame: a hand over the eggs or a fade -> the
        #     eggs are still there, tracks must survive briefly.
        hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        Hh, Ss, Vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        card_frac = float(((Hh >= 30) & (Hh <= 90) & (Ss >= 40) & (Vv >= 40)).mean())
        kind = "title_card" if card_frac >= CARD_FRAC_GATE else "occluded"
        return [], dict(skipped=True, kind=kind, bright_frac=bright_frac, card_frac=card_frac)

    weak = (w >= cfg["w_low"]).astype(np.uint8)
    strong = (w >= cfg["w_high"]).astype(np.uint8)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg["open_k"], cfg["open_k"]))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg["close_k"], cfg["close_k"]))
    weak = cv2.morphologyEx(weak, cv2.MORPH_OPEN, k_open)
    n, lbl = cv2.connectedComponents(weak, connectivity=8)
    prop = np.zeros_like(weak)
    for i in range(1, n):
        comp = (lbl == i)
        if (comp & (strong > 0)).sum() >= max(20, 0.01 * comp.sum()):
            prop[comp] = 1
    prop = cv2.morphologyEx(prop, cv2.MORPH_CLOSE, k_close)

    n, lbl = cv2.connectedComponents(prop, connectivity=8)
    out = []
    for i in range(1, n):
        blob = (lbl == i)
        if blob.sum() < 40:
            continue
        g = _geom(blob)
        if g is None:
            continue
        parts = [blob]
        # split elongated / oversized blobs (two touching eggs)
        if g["aspect"] > SPLIT_ASPECT and g["area"] > 0:
            parts = split_touching(blob, L, n_expected=2)
        for pm in parts:
            gp = _geom(pm)
            if gp is None:
                continue
            sel = pm.astype(bool)
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
            ring = (cv2.dilate(pm.astype(np.uint8), k).astype(bool)) & (~sel)
            if ring.sum() < 50:
                ring = ~sel
            mean_L = float(L[sel].mean())
            std_L = float(L[sel].std())
            mean_S = float(S[sel].mean())
            contrast = float(mean_L - L[ring].mean())
            sc = _score(gp, mean_L, mean_S, std_L, contrast, float(sel.mean()), cfg)
            if sc < cfg["score_keep"]:
                continue
            ys, xs = np.nonzero(pm)
            out.append(dict(mask=pm, cx=float(xs.mean()), cy=float(ys.mean()),
                            area=float(pm.sum()), score=sc,
                            bbox=(int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))))
    # relative-area pruning (drop reflections etc.)
    if len(out) > 1:
        amax = max(o["area"] for o in out)
        out = [o for o in out if o["area"] >= cfg["rel_area_min"] * amax]
    return out, dict(skipped=False, kind="egg_scene", bright_frac=bright_frac, card_frac=0.0)


# ------------------------------------------------------------------ tracking
class Track:
    _next = 1

    def __init__(self, det, frame_idx):
        self.id = Track._next
        Track._next += 1
        self.x = det["cx"]
        self.y = det["cy"]
        self.vx = 0.0
        self.vy = 0.0
        self.area = det["area"]
        self.hits = 1
        self.misses = 0
        self.first_frame = frame_idx
        self.last_frame = frame_idx
        self.trail = [(frame_idx, det["cx"], det["cy"])]
        self.confirmed = False
        self.mask = det["mask"]

    def predict(self):
        # constant-velocity with decay: eggs are mostly static; decay keeps
        # coasting tracks from drifting away during long occlusions
        self.x += self.vx
        self.y += self.vy
        self.vx *= 0.6
        self.vy *= 0.6

    def update(self, det, frame_idx, alpha=0.45):
        nx, ny = det["cx"], det["cy"]
        # smoothed velocity (exponential)
        self.vx = alpha * (nx - self.x) + (1 - alpha) * self.vx
        self.vy = alpha * (ny - self.y) + (1 - alpha) * self.vy
        self.x, self.y = nx, ny
        self.area = 0.8 * self.area + 0.2 * det["area"]
        self.hits += 1
        self.misses = 0
        self.last_frame = frame_idx
        self.trail.append((frame_idx, nx, ny))
        self.mask = det["mask"]
        if self.hits >= 3:
            self.confirmed = True


def track_video(video_path, out_dir, max_frames=None, save_video=True, verbose=True):
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if verbose:
        print(f"video {W}x{H} @ {fps:.1f} fps, {n_total} frames")

    writer = None
    if save_video:
        vp = os.path.join(out_dir, "tracked_output.mp4")
        writer = cv2.VideoWriter(vp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    Track._next = 1      # deterministic IDs for every run
    tracks = []          # active (incl. coasting)
    finished = []        # archived
    rows = []            # per-frame detections/tracks for CSV
    frame_stats = []
    card_run = 0         # consecutive title-card frames (scene boundary detector)
    kind_counts = {}     # diagnostics: frames per frame class
    MAX_MISSES = 120     # keep a lost track alive for 5 s (eggs get carried/occluded)
    ACTIVE_MISSES = 12   # "active" = seen within the last 0.5 s
    MAX_DIST = 160.0     # px (work-res) association gate for active tracks
    LOST_DIST = 600.0    # wider gate when re-acquiring a lost track (egg carried away)
    LOST_PENALTY = 150.0 # prefer an active track over a lost one for the same detection
    # Area prior for LOST tracks is tiny on purpose: a hand grip turns an egg
    # edge-on, dropping its visible area ~4x (e.g. 4052 -> 1046 px at f748), so
    # an area-based cost swaps the identities of a carried and a resting egg.
    # Lost tracks therefore re-acquire on position first (area is only a
    # tie-breaker); active tracks keep the strong area prior.
    LOST_AREA_W = 8.0

    f = 0
    t0 = time.time()
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        if max_frames and f >= max_frames:
            break
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        # work at reduced resolution
        small = cv2.resize(frame_rgb, (TRACK_WORK_W, TRACK_WORK_H), interpolation=cv2.INTER_AREA)
        dets, info = detect(small)

        # predict
        for t in tracks:
            t.predict()

        # associate: two-tier cost -> active tracks prefer nearby detections,
        # lost tracks can re-acquire across a wider gate (egg carried elsewhere)
        used_d = set()
        if tracks and dets:
            C = np.full((len(tracks), len(dets)), 1e6, np.float32)
            for i, t in enumerate(tracks):
                for j, d in enumerate(dets):
                    dist = np.hypot(t.x - d["cx"], t.y - d["cy"])
                    ar = abs(np.log((d["area"] + 1) / (t.area + 1)))
                    if t.misses <= ACTIVE_MISSES:
                        if dist <= MAX_DIST:
                            C[i, j] = dist + 40.0 * ar
                    elif dist <= LOST_DIST:
                        # lost-track re-acquisition: sticky identity across
                        # hand-carry gaps; cost scales with distance so the
                        # geometrically nearest lost egg wins, and the area
                        # prior is only a tie-breaker (LOST_AREA_W) because a
                        # grip changes the projected area ~4x.
                        C[i, j] = LOST_PENALTY + 0.35 * dist + LOST_AREA_W * ar
            ri, ci = linear_sum_assignment(C)
            for i, j in zip(ri, ci):
                if C[i, j] < 600.0:
                    tracks[i].update(dets[j], f)
                    used_d.add(j)
        for j, d in enumerate(dets):
            if j not in used_d:
                nt = Track(d, f)
                nt.confirmed = False
                tracks.append(nt)

        # ---- track lifecycle ------------------------------------------------
        # 1) every frame without a hit ages the track - gated/skipped frames
        #    included (the old code let missed counts freeze on title cards, so
        #    tracks never expired and were drawn as ghosts on the closing cards);
        # 2) a run of title-card frames is a scene boundary: all tracks are
        #    retired so IDs are never carried into an unrelated scene;
        # 3) short in-scene occlusions (hand over the eggs) only age the track,
        #    which is re-acquired with the same ID when the eggs reappear.
        kind = info.get("kind", "egg_scene")
        in_scene = (kind == "egg_scene")
        card_run = card_run + 1 if kind == "title_card" else 0
        kind_counts[kind] = kind_counts.get(kind, 0) + 1

        still = []
        for t in tracks:
            if t.last_frame < f:
                t.misses += 1
            retired = (t.misses > MAX_MISSES) or (kind == "title_card" and card_run >= CARD_PERSIST)
            if retired:
                finished.append(t)
            else:
                still.append(t)
        tracks = still

        for t in tracks:
            if t.last_frame == f:
                st = "detected"
            elif in_scene and t.misses <= ACTIVE_MISSES:
                st = "coasting"
            else:
                st = "occluded"
            rows.append(dict(frame=f, t_sec=round(f / fps, 2), track_id=t.id, status=st,
                             x=round(t.x * W / TRACK_WORK_W, 1), y=round(t.y * H / TRACK_WORK_H, 1),
                             area=round(t.area), hits=t.hits))
        now_det = [t for t in tracks if t.last_frame == f]            # drawn with mask this frame
        occ_now = [t for t in tracks if t.last_frame < f and t.confirmed
                   and t.misses <= MAX_MISSES and in_scene]           # alive but hidden (HUD only)
        n_visible = len(now_det)
        frame_stats.append(dict(frame=f, n_det=len(dets), n_tracks=n_visible,
                                n_occluded=len(occ_now), n_alive=len(tracks),
                                kind=kind, skipped=bool(info.get("skipped", False))))

        if verbose and f % 50 == 0:
            print(f"frame {f}: {len(dets)} dets, {n_visible} tracks [{kind}] ({time.time()-t0:.0f}s)", flush=True)

        # ---- render: draw an egg only while it is actually detected.
        # Occluded/lost tracks are never painted at a predicted position
        # (no stale boxes / ghost IDs); they are reported as HUD text only.
        if writer is not None:
            vis = frame_bgr.copy()
            sx, sy = W / TRACK_WORK_W, H / TRACK_WORK_H
            if in_scene:
                # trails first (under the masks): break the polyline at gaps so
                # a hand-carry or occlusion does not draw a false line
                for t in now_det:
                    col = COLORS[(t.id - 1) % len(COLORS)]
                    # draw only the contiguous trail suffix ending at the
                    # current detection: the trail is a list of hits, so a
                    # hand-carry/occlusion gap leaves old stamps behind that
                    # must not be drawn as a floating fragment
                    tr = t.trail[-40:]
                    if tr:
                        cut = len(tr) - 1
                        while cut > 0 and tr[cut][0] - tr[cut - 1][0] <= 6:
                            cut -= 1
                        tr = tr[cut:]
                    for (fa, xa, ya), (fb_, xb, yb) in zip(tr[:-1], tr[1:]):
                        cv2.line(vis, (int(xa * sx), int(ya * sy)), (int(xb * sx), int(yb * sy)), col, 2)
                for t in now_det:
                    col = COLORS[(t.id - 1) % len(COLORS)]
                    if t.mask is not None:
                        m = cv2.resize(t.mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
                        vis[m] = (0.55 * vis[m] + 0.45 * np.array(col)).astype(np.uint8)
                        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                        cv2.drawContours(vis, cnts, -1, col, 2)
                    cx, cy = int(t.x * sx), int(t.y * sy)
                    cv2.circle(vis, (cx, cy), 4, col, -1)
                    lab = f"egg {t.id}"
                    cv2.putText(vis, lab, (cx - 30, cy - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
                    cv2.putText(vis, lab, (cx - 30, cy - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
                # HUD: occlusion status for alive-but-hidden tracks
                y0 = 62
                for t in occ_now:
                    col = COLORS[(t.id - 1) % len(COLORS)]
                    txt = f"egg {t.id} occluded ({t.misses / fps:.1f}s)"
                    cv2.putText(vis, txt, (14, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(vis, txt, (14, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
                    y0 += 24
            cv2.putText(vis, f"frame {f}  t={f/fps:.1f}s  eggs={n_visible}", (14, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            writer.write(vis)
        f += 1

    cap.release()
    if writer is not None:
        writer.release()

    # persist
    with open(os.path.join(out_dir, "tracks.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["frame", "t_sec", "track_id", "status", "x", "y", "area", "hits"])
        wr.writeheader()
        wr.writerows(rows)
    summary = dict(
        n_frames=f, fps=fps, n_tracks_total=Track._next - 1,
        tracks=[dict(id=t.id, first_frame=t.first_frame, last_frame=t.last_frame,
                     first_sec=round(t.first_frame / fps, 2), last_sec=round(t.last_frame / fps, 2),
                     hits=t.hits, confirmed=t.confirmed, path_len=len(t.trail),
                     mean_area=round(float(np.mean([r["area"] for r in rows if r["track_id"] == t.id and r["status"] == "detected"]))
                                     if any(r["track_id"] == t.id and r["status"] == "detected" for r in rows) else 0))
                for t in sorted(finished + tracks, key=lambda t: t.id)],
        frame_stats=frame_stats,
        frame_kinds=kind_counts,
    )
    save_json(summary, os.path.join(out_dir, "track_summary.json"))
    if verbose:
        print(f"done: {f} frames, {Track._next-1} tracks, {time.time()-t0:.0f}s")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "video_tracking"))
    ap.add_argument("--max_frames", type=int, default=None)
    ap.add_argument("--no_video", action="store_true")
    args = ap.parse_args()
    track_video(args.video, args.out, args.max_frames, save_video=not args.no_video)


if __name__ == "__main__":
    main()
