"""Prepare data: download (optional), dedupe for leakage-free split.

Task 2 requires a dev/eval split (4:1) with *reduced data leakage*. Many images
in this dataset are near-duplicate shots of the same physical egg/scene (same
counter, same bowl, same hand), so a random per-image split would put nearly
identical photos in both splits and inflate dev->eval generalisation.

We therefore:
  1. Describe every image with a cheap visual descriptor (24x24 normalised RGB
     thumbnail cosine distance + HSV 3-D colour histogram Bhattacharyya).
  2. Single-linkage cluster the images at the near-duplicate threshold d<0.30
     into "same scene / same session" groups.
  3. Assign whole groups to dev/eval greedily to hit an 80/20 image split.
     Result: 0% of eval images have a near-duplicate (d<0.30) in dev, versus
     ~54% for a naive random image-level split.

Usage:
    python src/prepare_data.py                # split only (expects data/dataset/all/*.jpg)
    python src/prepare_data.py --download     # also download dataset + SAM weights first
    python src/prepare_data.py --stats        # print split stats
"""
import argparse
import os
import random
import shutil
import subprocess
import sys
import urllib.request

import cv2
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.common import (DATA_DIR, FIG_DIR, ROOT, SPLIT_DIR, WEIGHTS_DIR, img_id,
                        imread_rgb, list_images, save_json)

DATASET_DRIVE_ID = "1a58rACcCFnaj0ZiDoNyGbDWXunRyWziv"
SAM_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
CLUSTER_THRESHOLD = 0.30
EVAL_FRACTION = 0.2
SEED = 0


def download_data():
    """Download the Roboflow 'egg' classification dataset (zip) and flatten it."""
    import zipfile
    zip_path = os.path.join(ROOT, "data", "egg_dataset.zip")
    os.makedirs(os.path.dirname(zip_path), exist_ok=True)
    if not os.path.exists(zip_path):
        url = f"https://drive.google.com/uc?export=download&id={DATASET_DRIVE_ID}"
        print("Downloading dataset from Google Drive ...")
        urllib.request.urlretrieve(url, zip_path)
    print("Extracting ...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(os.path.join(ROOT, "data", "_raw"))
    os.makedirs(DATA_DIR, exist_ok=True)
    n = 0
    for root, _, files in os.walk(os.path.join(ROOT, "data", "_raw")):
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                shutil.copy2(os.path.join(root, f), os.path.join(DATA_DIR, f))
                n += 1
    print(f"Copied {n} images to {DATA_DIR}")


def download_weights():
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    dst = os.path.join(WEIGHTS_DIR, "sam_vit_b_01ec64.pth")
    if not os.path.exists(dst):
        print("Downloading SAM ViT-B weights (~375 MB) ...")
        subprocess.check_call(["curl", "-L", "-o", dst, SAM_URL])
    print("Weights at", dst)


# ---------------------------------------------------------------- clustering
def _descriptors(paths):
    feats = []
    for p in paths:
        im = imread_rgb(p)
        v = cv2.resize(im, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32).flatten()
        v = v - v.mean()
        v /= np.linalg.norm(v) + 1e-9
        hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
        hh = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).flatten().astype(np.float32)
        hh /= hh.sum() + 1e-9
        feats.append((v, hh))
    return feats


def pairwise_distance(paths):
    feats = _descriptors(paths)
    n = len(paths)
    D = np.zeros((n, n), np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            cos = float(feats[i][0] @ feats[j][0])           # in [-1, 1]
            bhat = float(cv2.compareHist(feats[i][1], feats[j][1], cv2.HISTCMP_BHATTACHARYYA))
            d = 0.55 * (1 - cos) / 2 + 0.45 * bhat           # in [0, 1]
            D[i, j] = D[j, i] = d
    return D


def compute_groups(paths, threshold=CLUSTER_THRESHOLD):
    D = pairwise_distance(paths)
    Z = linkage(squareform(D, checks=False), method="single")
    labels = fcluster(Z, threshold, criterion="distance")
    groups = {}
    for idx, lab in enumerate(labels):
        groups.setdefault(int(lab), []).append(idx)
    return D, groups


def assign_split(paths, groups, eval_fraction=EVAL_FRACTION, seed=SEED):
    """Greedy whole-group assignment targeting eval_fraction of images."""
    n = len(paths)
    n_eval_target = round(n * eval_fraction)
    rng = random.Random(seed)
    order = sorted(groups.values(), key=lambda g: (-len(g), img_id(paths[g[0]])))
    # shuffle groups of equal size deterministically so ties aren't alphabetical
    from itertools import groupby
    shuffled = []
    for _, grp in groupby(order, key=len):
        grp = list(grp)
        rng.shuffle(grp)
        shuffled.extend(grp)
    dev, evl = [], []
    for g in shuffled:
        # assign to whichever split is furthest below its target
        if len(evl) + len(g) <= n_eval_target and (n_eval_target - len(evl)) / max(n_eval_target, 1) >= (n - n_eval_target - len(dev)) / max(n - n_eval_target, 1):
            evl.extend(g)
        elif len(dev) + len(g) <= n - n_eval_target:
            dev.extend(g)
        else:
            evl.extend(g)
    return dev, evl


def save_group_figure(paths, groups, split_of, out_path, cell=96):
    """Montage of multi-image groups, one row per group (dev in blue, eval in red)."""
    from PIL import Image, ImageDraw
    rows = []
    for lab, g in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        if len(g) < 2:
            continue
        tiles = []
        for i in g[:10]:
            im = cv2.resize(imread_rgb(paths[i]), (cell, cell))
            border = (31, 119, 180) if split_of[i] == "dev" else (214, 39, 40)
            tile = cv2.copyMakeBorder(im, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=border)
            tiles.append(tile)
        while len(tiles) < 10:
            tiles.append(np.full((cell + 6, cell + 6, 3), 255, np.uint8))
        rows.append(np.hstack(tiles))
    if rows:
        Image.fromarray(np.vstack(rows)).save(out_path, quality=85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="download dataset + SAM weights")
    ap.add_argument("--download-weights", action="store_true")
    ap.add_argument("--stats", action="store_true")
    args = ap.parse_args()

    if args.download:
        download_data()
        download_weights()
    if args.download_weights:
        download_weights()

    paths = list_images()
    assert paths, f"No images in {DATA_DIR}"
    print(f"{len(paths)} images found")

    if args.stats and os.path.exists(os.path.join(SPLIT_DIR, "splits.json")):
        import json
        sp = json.load(open(os.path.join(SPLIT_DIR, "splits.json")))
        print("dev:", len(sp["dev"]), "eval:", len(sp["eval"]), "groups:", len(sp["groups"]))
        return

    D, groups = compute_groups(paths)
    dev, evl = assign_split(paths, groups)
    ids = [img_id(p) for p in paths]

    split_of = {}
    for i in dev:
        split_of[i] = "dev"
    for i in evl:
        split_of[i] = "eval"

    # leakage diagnostics: mean within-group distance vs between-group distance
    within, between = [], []
    lab_of = {}
    for lab, g in groups.items():
        for i in g:
            lab_of[i] = lab
    for i in range(len(paths)):
        for j in range(i + 1, len(paths)):
            (within if lab_of[i] == lab_of[j] else between).append(D[i, j])

    # "leakage" of a naive random split: expected fraction of eval images with a
    # near-duplicate (d < 0.35) in dev. Compare with our grouped split.
    near = D < CLUSTER_THRESHOLD
    rng = np.random.RandomState(SEED)
    leaks = []
    for _ in range(200):
        perm = rng.permutation(len(paths))
        r_evl, r_dev = perm[:len(evl)], perm[len(evl):]
        leak = sum(1 for i in r_evl if near[i, r_dev].any()) / len(r_evl)
        leaks.append(leak)
    leak_grouped = sum(1 for i in evl if near[np.ix_([i], dev)].any()) / len(evl)

    stats = {
        "n_images": len(paths),
        "n_groups": len(groups),
        "n_dev": len(dev),
        "n_eval": len(evl),
        "cluster_threshold": CLUSTER_THRESHOLD,
        "linkage": "single",
        "near_duplicate_threshold": CLUSTER_THRESHOLD,
        "mean_within_group_dist": float(np.mean(within)) if within else 0.0,
        "mean_between_group_dist": float(np.mean(between)),
        "naive_random_split_leak_rate": float(np.mean(leaks)),
        "grouped_split_leak_rate": float(leak_grouped),
        "group_sizes": {str(lab): len(g) for lab, g in groups.items()},
    }
    save_json({
        "dev": [ids[i] for i in sorted(dev, key=lambda i: ids[i])],
        "eval": [ids[i] for i in sorted(evl, key=lambda i: ids[i])],
        "groups": {str(lab): [ids[i] for i in g] for lab, g in groups.items()},
        "stats": stats,
    }, os.path.join(SPLIT_DIR, "splits.json"))

    save_group_figure(paths, groups, split_of, os.path.join(FIG_DIR, "split_groups.jpg"))
    print(f"dev={len(dev)} eval={len(evl)} groups={len(groups)}")
    print(f"mean within-group d={stats['mean_within_group_dist']:.3f} between-group d={stats['mean_between_group_dist']:.3f}")
    print(f"leak rate: naive random split={stats['naive_random_split_leak_rate']:.2%}  grouped split={stats['grouped_split_leak_rate']:.2%}")


if __name__ == "__main__":
    main()
