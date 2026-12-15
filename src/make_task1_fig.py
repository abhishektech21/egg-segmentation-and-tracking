"""Regenerate Task 1 qualitative figure + stats from final SAM masks."""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.common import FIG_DIR, SAM_DIR, img_id, imread_rgb, load_mask, list_images, save_json


def main():
    paths = {img_id(p): p for p in list_images()}
    ids = sorted(f[:-4] for f in os.listdir(SAM_DIR) if f.endswith(".png"))
    metas = {i: json.load(open(os.path.join(SAM_DIR, "meta", i + ".json"))) for i in ids}
    ninst = [metas[i]["n_instances"] for i in ids]
    areas = [float(load_mask(os.path.join(SAM_DIR, i + ".png")).mean()) for i in ids]
    stats = dict(
        n=len(ids),
        instances_hist={str(k): ninst.count(k) for k in sorted(set(ninst))},
        mean_instances=float(np.mean(ninst)),
        n_empty=int(sum(1 for n in ninst if n == 0)),
        mean_area_frac=float(np.mean(areas)),
        empty=[ids[k] for k in range(len(ids)) if ninst[k] == 0],
    )
    save_json(stats, os.path.join(SAM_DIR, "summary.json"))

    # qualitative grid: deterministic variety — 1-instance, 2-instance, 3-instance, and a couple of different ids
    by_n = {k: [i for i in ids if metas[i]["n_instances"] == k] for k in (1, 2, 3)}
    pick = (by_n[1][:6] + by_n[2][:4] + by_n[3][:2])[:12]
    stats["figure_ids"] = pick
    save_json(stats, os.path.join(SAM_DIR, "summary.json"))
    tiles = []
    for i in pick:
        img = imread_rgb(paths[i])
        m = load_mask(os.path.join(SAM_DIR, i + ".png")).astype(bool)
        ov = img.copy()
        ov[m] = (0.45 * ov[m] + 0.55 * np.array([0, 220, 60])).astype(np.uint8)
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(ov, cnts, -1, (255, 255, 0), 2)
        t = np.hstack([cv2.resize(img, (200, 200)), cv2.resize(ov, (200, 200))])
        cv2.putText(t, i.replace("not_damaged_", "#"), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        tiles.append(t)
    while len(tiles) % 3:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[r * 3:(r + 1) * 3]) for r in range(len(tiles) // 3)]
    cv2.imwrite(os.path.join(FIG_DIR, "task1_sam_examples.jpg"),
                cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 86])
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
