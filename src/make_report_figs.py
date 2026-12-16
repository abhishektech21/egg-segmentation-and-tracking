"""Generate report figures that depend on final outputs (Task 2 pipeline diagram,
Task 2 qualitative examples, experiment log chart)."""
import json
import os
import sys

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.common import FIG_DIR, OUT_DIR, SAM_DIR, img_id, imread_rgb, load_mask, list_images

PRED_DIR = None


def pipeline_diagram(out_path):
    fig, ax = plt.subplots(figsize=(15, 6.2))
    ax.set_xlim(0, 15); ax.set_ylim(0, 6.2); ax.axis("off")

    def box(x, y, w, h, title, lines, fc="#eef3fb", ec="#3b6fb5"):
        b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
                           fc=fc, ec=ec, lw=1.4)
        ax.add_patch(b)
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="top", fontsize=9.5, fontweight="bold")
        for i, ln in enumerate(lines):
            ax.text(x + 0.12, y + h - 0.62 - i * 0.30, ln, ha="left", va="top", fontsize=7.8)

    def arrow(x1, y1, x2, y2, col="#555"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13, lw=1.5, color=col))

    box(0.15, 3.4, 2.2, 2.3, "1. Preprocess", ["Gaussian blur σ=1.0", "RGB→Lab, HSV", "whiteness map w =", "  L/255 · (1−S/255)"])
    box(2.85, 4.25, 2.6, 1.75, "2A. Whiteness blobs", ["Otsu·0.92 weak thr, 0.86", "seed thr (hysteresis)", "open/close morph", "connected components"])
    box(2.85, 2.2, 2.6, 1.75, "2B. Edge-ellipse fits", ["Sobel ∇w, thr 0.12·p99.5", "dilate k=11 → contours", "cv2.fitEllipse", "perimeter-coverage ≥0.55"])
    box(5.95, 4.25, 2.0, 1.75, "2C. Recovery", ["local L-contrast >22", "for dim/occluded", "eggs"])
    box(8.35, 3.0, 2.5, 2.75, "3. Egg prior score", ["hard gates: area 0.8–35%,", "solidity ≥0.86, ellipse-", "fill ≥0.80, aspect ≤2.6,", "border ≤0.22, S ≤80", "then weighted sum: geom", "0.56 + appearance 0.37"])
    box(11.25, 3.0, 2.0, 2.75, "4. Select & refine", ["greedy NMS IoU 0.5", "shadow: L≥0.72·Lmax", "rel-area ≥0.18·amax", "fill holes → union"])
    box(13.6, 3.0, 1.25, 2.75, "Output", ["binary", "egg mask", "640×640"], fc="#eaf7ea", ec="#3a8a3a")

    arrow(2.35, 4.7, 2.85, 5.1); arrow(2.35, 4.3, 2.85, 3.1); arrow(2.35, 4.5, 2.85, 4.95)
    arrow(5.45, 5.1, 8.35, 4.9); arrow(5.45, 3.1, 8.35, 3.9); arrow(7.95, 5.1, 8.35, 4.6)
    arrow(10.85, 4.4, 11.25, 4.4); arrow(13.25, 4.4, 13.6, 4.4)
    ax.text(7.5, 1.25, "Candidates from both families are pooled and scored by the same hand-designed egg prior;\n"
                        "duplicates removed by mask IoU; final per-image mask = union of selected instances.",
            ha="center", fontsize=9, color="#333")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def examples_grid(pred_dir, split_ids, out_path, n=9, seed=0, only_good=False):
    paths = {img_id(p): p for p in list_images()}
    rng = np.random.RandomState(seed)
    ids = list(split_ids)
    rng.shuffle(ids)
    tiles = []
    for iid in ids:
        pp = os.path.join(pred_dir, iid + ".png")
        if not os.path.exists(pp):
            continue
        img = imread_rgb(paths[iid])
        gt = load_mask(os.path.join(SAM_DIR, iid + ".png")).astype(bool)
        pr = load_mask(pp).astype(bool)
        ov = img.copy()
        ov[gt] = (0.55 * ov[gt] + 0.45 * np.array([0, 220, 60])).astype(np.uint8)
        cnts, _ = cv2.findContours(pr.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(ov, cnts, -1, (255, 40, 40), 3)
        t = np.hstack([cv2.resize(img, (200, 200)), cv2.resize(ov, (200, 200))])
        cv2.putText(t, iid.replace("not_damaged_", "#"), (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
        tiles.append(t)
        if len(tiles) >= n:
            break
    if not tiles:
        return False
    cols = 3
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(out_path, cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 86])
    return True


def exp_log_chart(log_path, out_path):
    entries = [json.loads(l) for l in open(log_path)]
    names = [f"{e['trial']}:{e['name'][:18]}" for e in entries]
    ious = [e["results_dev"]["iou_mean"] for e in entries]
    kept = [e.get("kept", False) for e in entries]
    n = [e["results_dev"].get("n", 0) for e in entries]
    fig, ax = plt.subplots(figsize=(13, 4.2))
    cols = ["#2ca02c" if k else "#9aa7b5" for k in kept]
    ax.bar(range(len(entries)), ious, color=cols)
    ax.set_xticks(range(len(entries)))
    ax.set_xticklabels(names, rotation=75, fontsize=6.5, ha="right")
    ax.set_ylabel("dev mean IoU (vs SAM GT)")
    for i, (v, nn) in enumerate(zip(ious, n)):
        ax.text(i, v + 0.01, f"{v:.2f}\nn={nn}", ha="center", fontsize=6)
    ax.set_title("Experiment log — dev mean IoU per trial (green = kept/champion; n = images with non-empty SAM GT at run time)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def task4_frames(video_path, out_path, times=(10.4, 17.5, 23.3, 28.8, 31.3, 34.6, 37.5, 41.7)):
    """Contact sheet of annotated tracking frames (from the current tracked video)."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    tiles = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, fr = cap.read()
        if not ok:
            continue
        s = cv2.resize(fr, (640, 360))
        cv2.putText(s, f"t={t:.1f}s", (10, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(s, f"t={t:.1f}s", (10, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(s)
    cap.release()
    rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
    cv2.imwrite(out_path, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 86])
    print("wrote", out_path)


def main():
    from src.common import OUT_DIR as O
    pred_dir = os.path.join(O, "classical", "final")
    sp = json.load(open(os.path.join(O, "splits", "splits.json")))
    pipeline_diagram(os.path.join(FIG_DIR, "task2_pipeline.png"))
    examples_grid(pred_dir, sp["dev"], os.path.join(FIG_DIR, "task2_examples_dev.jpg"), n=9)
    examples_grid(pred_dir, sp["eval"], os.path.join(FIG_DIR, "task2_examples_eval.jpg"), n=6)
    exp_log_chart(os.path.join(O, "experiments", "log.jsonl"), os.path.join(FIG_DIR, "task2_experiment_chart.png"))
    task4_frames(os.path.join(O, "video_tracking", "tracked_output.mp4"),
                 os.path.join(FIG_DIR, "task4_tracking_frames.jpg"))
    print("figs done")


if __name__ == "__main__":
    main()
