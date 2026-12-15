# Egg Segmentation & Tracking — CV Intern Task

Classical + SAM-based segmentation of eggs, evaluated against SAM pseudo-ground-truth,
plus multi-object egg tracking on a YouTube video.

**Report (PDF):** [`report/report.pdf`](report/report.pdf) — includes the Google Drive
link to the tracking-task video.

## Repository layout

```
src/
  common.py             shared utilities (paths, SAM wrapper with memory-efficient SDPA patch)
  prepare_data.py       dataset download + leakage-aware dev/eval split (4:1, grouped)
  task1_sam.py          Task 1: SAM ViT-B pseudo-GT mask generation (grid prompts + egg prior)
  task1_recover.py      Task 1: relaxed second-chance pass for images where the strict prior finds nothing
  task2_classical.py    Task 2: classical image-processing pipeline (parameterised)
  task2_experiments.py  Task 2: experiment harness -> outputs/experiments/log.jsonl
  task3_evaluate.py     Task 3: metrics (IoU, Dice, boundary-F1, surface distance, instance recall)
  task4_track.py        Task 4: video detection + multi-object tracking (Kalman + Hungarian)
outputs/
  splits/splits.json    dev/eval split (88/22) + leakage statistics
  sam_masks/            Task 1 pseudo-GT masks + per-image metadata JSON
  classical/<tag>/      Task 2 prediction masks per experiment tag
  experiments/log.jsonl Task 2 experiment log (all trials, kept/discarded)
  evaluation/           Task 3 metrics JSON + figures
  video_tracking/       Task 4 annotated video + tracks.csv + summary
report/                 report.pdf + figures
data/dataset/all/       110 dataset images (Roboflow "egg" classification set, CC BY 4.0)
weights/                SAM ViT-B checkpoint (downloaded by script, not committed)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1) download dataset (110 images) + SAM ViT-B weights (~375 MB) + video
python src/prepare_data.py --download
python src/prepare_data.py --download-weights
# fallback manual dataset link (from the task sheet):
#   https://drive.google.com/file/d/1a58rACcCFnaj0ZiDoNyGbDWXunRyWziv/view
#   unzip into data/dataset/all/  (flat folder of jpgs)

# video for Task 4 (requires yt-dlp, see requirements)
yt-dlp -f "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720]" \
       -o data/video/egg_tracking.mp4 "https://www.youtube.com/watch?v=Y4JyV94y2_A"
```

CPU-only machines work: every script is memory-lean (peak RSS ~1.1 GB; SAM runs on CPU
in ~20–60 s/image with the attention patch in `common.load_sam`).

## Run order

```bash
# Task 2 (split — also needed by Task 3)
python src/prepare_data.py

# Task 1: SAM pseudo-ground-truth for all 110 images (writes outputs/sam_masks/)
python src/task1_sam.py

# Task 2: run the final pipeline on dev + eval
python src/task2_classical.py --set both --tag final

# Task 2: replay/record any experiment trial on dev against SAM GT
python src/task2_experiments.py --trial 21 --name v5_best --cfg '{"ell_edge_thr":0.12}' --keep

# Task 3: metrics + analysis
python src/task3_evaluate.py --pred_tag final --sets dev eval
python src/task3_analysis.py            # figures + error taxonomy

# Task 4: tracking on the video (annotated mp4 + csv)
python src/task4_track.py --video data/video/egg_tracking.mp4
```

## Tasks at a glance

| Task | What was done | Result |
|---|---|---|
| 1 | SAM ViT-B, 16×16 grid prompts → 768 candidates/image → egg prior (geometry + appearance) → NMS → union mask | 110 pseudo-GT masks (hist 0/1/2/3 eggs = 12/78/11/9), mean egg area 11.7%, ~20–35 s/img on 2-core CPU |
| 2 | Classical pipeline: whiteness-map hysteresis blobs + edge-ellipse fits, unified egg-prior scoring, single-gate fallback for white-on-white scenes | dev IoU 0.495 (0.514 over the 77 non-empty-GT images) / eval 0.327 (0.343 over 21 non-empty-GT); 26 logged trials incl. dead ends |
| 3 | IoU / Dice / boundary-F1 / surface distance / instance recall vs SAM GT, error taxonomy, worst-case gallery | report section 3 |
| 4 | Classical egg detector + Kalman/Hungarian tracker, 2 tracks held for 9.2 s → 41.7 s across hand-carry/occlusion | `outputs/video_tracking/tracked_output.mp4` |

## Leakage-aware split (Task 2)

The dataset contains many near-duplicate shots of the same egg/session. A naive random
split puts near-duplicates in both splits: **51%** of eval images would have a
near-duplicate (perceptual distance < 0.30) in dev. We single-linkage cluster images at
that threshold and assign whole clusters, getting **0%** near-duplicate leakage at exactly
88/22 (4:1). Details + stats: `outputs/splits/splits.json`.

## AI tools disclosure

AI coding assistance (an AI coding agent) was used to help write the Python code, run
experiments, and draft the report. All methods are classical, fully explained in the
report, and reproducible from this repo; the experiment log records every trial including
failures. I can walk through every part of the implementation and modify it on request.
