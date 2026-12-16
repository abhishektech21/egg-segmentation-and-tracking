# Egg Segmentation & Tracking — CV Intern Task

Classical + SAM-based segmentation of eggs, evaluated against SAM pseudo-ground-truth,
plus multi-object egg tracking on a YouTube video.

**Report (PDF):** [`report/report.pdf`](report/report.pdf) (17 pages)
**Tracking video (annotated MP4):** `outputs/video_tracking/tracked_output.mp4` — **not yet uploaded to Google Drive** (manual step, see [Video link]([https://drive.google.com/file/d/1thpm5MxLXvoWXpksbXxVMD1cqaQW_JuU/view?usp=sharing]));
**Repo status:** local git repository only — no remote is configured, so the repository is **not public** yet (see [Publishing](#publishing)).

---

## 1. Problem

Assignment brief: four computer-vision tasks on an egg dataset and video.

| Task | Requirement |
|---|---|
| 1 | Segment the egg(s) in all 110 images using a **pretrained model** (SAM) — there are no human masks, so this produces *pseudo*-ground-truth. |
| 2 | Build a **classical image-processing** segmentation pipeline (no learned model) and report quantitative metrics. |
| 3 | **Evaluate**: IoU, Dice, precision, recall, specificity, boundary-F1, surface distance, instance-level metrics; error analysis; dev/eval discipline. |
| 4 | **Video**: detect and track the eggs in "Raw and Boiled Egg Spinning" (MocomiKids) with stable IDs, an annotated MP4, and a per-frame CSV. |

## 2. Dataset

- **Source:** Roboflow *egg* dataset (CC BY 4.0), 110 images, 640×640 — a **classification** release (`egg` / `not-damaged`) with **no masks**. Downloaded via the task-sheet Google Drive zip (`1a58rACcCFnaj0ZiDoNyGbDWXunRyWziv`) because the Roboflow API returned 403.
- Images live in `data/dataset/all/` (flat folder, `not_damaged_XX.jpg`). **The original dataset is never modified** — all scripts only read from it.
- **Split:** leakage-aware grouped split 88 dev / 22 eval (4:1). Near-duplicates (perceptual distance < 0.30) are clustered and whole clusters assigned to one side → **0 % near-duplicate leakage** (a naive random split leaks 51 %). Details: `outputs/splits/splits.json`.
  - eval IDs: 111, 113, 114, 118, 119, 124, 128, 129, 131, 135, 138, 145, 146, 147, 149, 150, 153, 154, 157, 160, 162, 164.

### Pseudo-GT caveat (important)

The dataset has **no human-verified masks**. Task 1's masks are SAM outputs filtered by a
hand-designed egg prior — they are **pseudo-labels**. Every Task 2/3 metric therefore
measures *agreement with SAM pseudo-GT*, not accuracy against human annotation; the report
never calls it "accuracy". A per-mask QC report (`outputs/sam_masks/qc_report.json`)
records known defects.

## 3. Architecture / pipeline

```
data/dataset/all/*.jpg
   │
   ├─ Task 1  src/task1_sam.py (+ task1_recover.py)      → outputs/sam_masks/      (pseudo-GT, 110 masks)
   │            SAM ViT-B · 16×16 grid prompts · egg prior · NMS · union · recovery pass
   │            src/task1_qc.py                           → outputs/sam_masks/qc_report.json + QC sheet
   │
   ├─ Task 2  src/task2_classical.py --tag final          → outputs/classical/final/ (110 pred masks)
   │            whiteness-map hysteresis → morphology → connected components →
   │            edge-ellipse fits on weak outlines → unified egg-prior scoring → fallback
   │            src/task2_experiments.py                  → outputs/experiments/log.jsonl (26 trials)
   │
   ├─ Task 3  src/task3_evaluate.py --pred_tag final      → outputs/classical/final/eval_metrics.json
   │            IoU · Dice · precision · recall · specificity · boundary-F1 ·
   │            surface distance · instance recall/precision
   │            src/task3_analysis.py                     → outputs/evaluation/analysis_summary.json + figs
   │
   └─ Task 4  src/task4_track.py --video …                → outputs/video_tracking/
                frame classifier (title card vs egg scene) → classical egg detector →
                Hungarian tracker (position-first re-acquisition) → tracked_output.mp4 + tracks.csv
```

Shared code: `src/common.py` (paths, JSON helpers, SAM loader with an SDPA memory patch —
stock SAM attention OOMs on the 2 GB box).

### Task 1 — SAM pseudo-GT
SAM ViT-B (`sam_vit_b_01ec64.pth`, 375 MB) runs on CPU. Per image: encode once → prompt a
16×16 = 256-point grid, decode in chunks (768 candidates) at 256×256 → hard gates on
solidity ≥ 0.86, ellipse-fill ≥ 0.78, aspect, border-contact, saturation, area 2–40 % →
weighted score (geometry + appearance + SAM IoU) → de-dup (mask IoU 0.85) → re-decode top-12
at 640×640 → shadow/FP/relative-area pruning → union. A relaxed second-chance pass
(`task1_recover.py`) reviewed the zero-instance images and recovered exactly one of them
(`not_damaged_106`, flagged `recovered_from_zero: true` in its `meta/` JSON); the other 12
zero-instance images were left empty rather than accepting low-score candidates.

**QC (`outputs/sam_masks/qc_report.json`):** 110/110 masks present, dims 640×640, binary
{0,255}. Flags: `speckle` 39, `leak_like` 6, `border_leak` 4, `empty` 12,
`merged_suspect` 1 → **58 clean / 52 flagged** (a mask can carry several flags). Contact
sheet: `report/figures/task1_qc_sheet.jpg`. Empty masks (12): 116, 117, 12, 145, 20, 24,
27, 36, 39, 41, 44, 78.

### Task 2 — classical pipeline
Whiteness map → hysteresis threshold (0.74/0.84) → morphology → connected components →
geometry gates → **edge-ellipse fits** on weak outlines (the key idea: whiteness
thresholding alone gives 0.147 dev IoU; adding ellipse fits on gradient chains lifts it to
0.441) → unified egg-prior score → single-gate fallback for white-on-white scenes.
26 experiment trials are kept in `outputs/experiments/log.jsonl` (including dead ends:
Otsu, watershed, convex hull, top-hat, smooth-region growing — trials 6, 21, 25 are the
kept configuration). **All tuning ran on dev only; eval was touched once, at the end.**

### Task 3 — evaluation
`src/task3_evaluate.py` computes per-image IoU, Dice, precision, recall, specificity,
boundary-F1, surface distance (px), instance recall/precision, plus summary stats with
bootstrap 95 % CIs. Empty prediction vs empty reference is handled consistently (an
empty-vs-empty pair is excluded from IoU/Dice means and counted separately; surface
distance is undefined → `null`, never NaN/inf; non-finite core metrics raise an error).
Outputs: `eval_metrics.json` (strict JSON, `null` not `NaN`), `eval_summary.csv`,
`per_image_dev.csv`, `per_image_eval.csv`. Error taxonomy and worst-case galleries:
`outputs/evaluation/analysis_summary.json`, `report/figures/task3_*.{jpg,png}`.

**Latest results (tag `final`, vs SAM pseudo-GT):**

| split | n | IoU | Dice | prec | rec | spec | bF1 | surf px | inst rec | inst prec |
|---|---|---|---|---|---|---|---|---|---|---|
| dev | 88 | **0.495** (CI .417–.563) | 0.526 | 0.631 | 0.481 | 0.986 | 0.143 | 42.0 (n=68) | 0.603 | 0.684 |
| eval | 22 | **0.327** (CI .191–.472) | 0.398 | 0.616 | 0.333 | 0.980 | 0.033 | 74.4 (n=19) | 0.341 | 0.614 |

Restricted to images with non-empty GT (dev n=77, eval n=21): dev 0.514, eval 0.343.
IoU ≥ 0.85: dev 12 / eval 3; ≥ 0.70: dev 33 / eval 5; < 0.50: dev 32 / eval 15.
Surface distance is defined only where both masks are non-empty (hence n=68/19).

### Task 4 — video tracking
Video: 60 s, 1280×720, 24 fps, 1 440 frames (`data/video/egg_tracking.mp4`; not committed
— re-download with the command below). Scene map: frames 0–220 title card, 221–1001 egg
scene, 1002–1009 fade, 1010–1439 closing card.

- **Frame classifier:** < 0.8 % near-white pixels → gated; mostly olive-green → *title card*,
  otherwise in-scene *occlusion/fade*.
- **Detector:** same family as Task 2, video-tuned; relative-area pruning removes text
  overlays; watershed splitter for touching eggs.
- **Tracker:** constant-velocity prediction with decay, Hungarian assignment on centre
  distance + area consistency; coasting ≤ 0.5 s; lost tracks stay alive 5 s and can
  re-acquire within 600 px. **This revision fixed two real bugs:**
  1. **Track lifecycle** — skipped/gated frames now age every track (before, misses froze
     on title cards, so expired tracks were drawn as ghosts on closing cards); 8
     consecutive title-card frames retire all tracks (IDs never cross scenes); only
     currently-detected eggs are drawn, occluded tracks are HUD text only.
  2. **Re-acquisition identity** — the lost-track cost is now **position-first** (area
     weight 8 instead of 40) because a hand grip turns an egg edge-on and its projected
     area drops ~4×; the old area prior outweighed a 41 px position margin and **swapped
     the two IDs** across the 30.3–31.1 s double occlusion.
- **Result:** exactly 2 tracks over 9.2 → 41.7 s; frame kinds: 761 egg-scene, 29
  occlusion/fade, 650 title-card; **0 annotations drawn on title-card frames**; tracks
  retired at frame 1012. Track 1 = left (raw) egg, 660 detections; track 2 = middle egg
  captioned *Hard-Boiled* in the video at 17.5 s, 705 detections. CSV: 1 582 rows
  (detected 1 365, coasting 69, occluded 148).

## 4. Install & dependencies

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# CPU-only torch wheel:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

`requirements.txt` pins: numpy, opencv-python, scipy, scikit-image, Pillow, matplotlib,
pandas, torch, torchvision, segment-anything, yt-dlp, imageio-ffmpeg, playwright (only to
rebuild the PDF). CPU-only machines work: peak RSS ≈ 1.1 GB; SAM ≈ 20–35 s/image.

**Checkpoint download** (SAM ViT-B, ≈375 MB, not committed — `.gitignore` excludes `weights/*.pth`):

```bash
python src/prepare_data.py --download-weights
# or manually:
wget -P weights https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
```

**Dataset download:**

```bash
python src/prepare_data.py --download          # fetches the 110 images
python src/prepare_data.py                     # leakage-aware split -> outputs/splits/splits.json
# manual fallback: https://drive.google.com/file/d/1a58rACcCFnaj0ZiDoNyGbDWXunRyWziv/view
```

**Video download (Task 4):**

```bash
yt-dlp -f "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720]" \
       -o data/video/egg_tracking.mp4 "https://www.youtube.com/watch?v=Y4JyV94y2_A"
```

## 5. Commands — all four tasks (reproduce everything)

```bash
# Task 1: SAM pseudo-GT for all 110 images  -> outputs/sam_masks/
python src/task1_sam.py
python src/task1_recover.py            # relaxed second-chance pass (already applied)
python src/task1_qc.py                 # QC report + contact sheet

# Task 2: classical pipeline on dev + eval  -> outputs/classical/final/
python src/task2_classical.py --set both --tag final
python src/task2_experiments.py --trial 21 --name v5_best --cfg '{"ell_edge_thr":0.12}' --keep   # replay/record a trial

# Task 3: metrics + analysis
python src/task3_evaluate.py --pred_tag final --sets dev eval
python src/task3_analysis.py

# Task 4: tracking on the video  -> outputs/video_tracking/
python src/task4_track.py --video data/video/egg_tracking.mp4
# (re-encode to H.264 for sharing: see "Video link")

# Report
python src/make_task1_fig.py && python src/make_report_figs.py
python src/make_report.py && python src/build_report.py     # -> report/report.pdf
```

## 6. Evaluation methodology

- **Pseudo-GT only.** Task 2/3 compare against Task 1's SAM masks; there is no human GT.
  Numbers are *agreement with pseudo-GT*. SAM itself errs on ~10 % of images (merges,
  lids, shadows), which caps measurable agreement.
- **Empty handling.** A prediction is valid, but an empty prediction on an empty-GT image
  is excluded from IoU/Dice means (counted separately); surface distance is `null` when
  either mask is empty. Non-finite core metrics abort the run.
- **Dev/eval discipline.** Everything (thresholds, ellipse family, fallbacks) was tuned on
  dev only — the 26 trials in `log.jsonl` were scored on dev. Eval (22 images) was run
  once with the frozen `final` tag. Eval is harder by design (unseen scenes).
- **No cherry-picking.** Bad images are kept everywhere: all 110 predictions exist, the
  worst-case galleries (`task3_worst_dev.jpg`, `task3_worst_eval.jpg`) show failures, and
  the QC report records defective pseudo-masks.

## 7. Results summary

| Task | Result |
|---|---|
| 1 | 110/110 pseudo-masks, 640×640, binary; QC 58 clean / 52 flagged (12 empty, 6 leak-like, 4 border leak, 1 merged suspect, 39 speckle); hist of egg counts 0/1/2/3 = 12/78/11/9; mean egg area 11.7 % |
| 2 | dev IoU **0.495** (Dice 0.526), eval IoU **0.327** (Dice 0.398); dev ≥ 0.85: 12, ≥ 0.70: 33, < 0.5: 32; eval ≥ 0.85: 3, ≥ 0.70: 5, < 0.5: 15; 110/110 final predictions valid, 15 empty |
| 3 | full metric suite + CIs, error taxonomy, worst-case galleries, per-image CSVs |
| 4 | 2 tracks, 9.2 → 41.7 s; 660 / 705 detections; 0 annotations on 650 title-card frames; stale-trail and ID-swap bugs fixed |

**Limitations (honest):**
- White-on-white scenes (egg on white tray/paper/steel) dominate failures — the outline
  gradient is 0.06–0.10 of the image's strongest gradient; 20 dev + 9 eval images get no mask.
- SAM pseudo-GT noise (above) caps absolute metric values; the 0.33 eval IoU is the
  honest generalisation estimate.
- Tracking: during a hand occlusion the egg is invisible 1–3 s (HUD text only, no mask);
  fast-spin blur gives smaller masks; the first scene frame has no track until 3 hits
  (~0.1 s). Identity across a *full* occlusion rests on position continuity — the two
  eggs look identical, so appearance cannot arbitrate.
- Reference repo `dhrupad1304/Vision_seg` reports dev IoU 0.4636 / eval 0.5394; our dev
  IoU (0.495) is higher, our eval IoU (0.327) is lower — reported as-is, not tuned on eval.

## 8. Outputs tree

```
outputs/
  splits/splits.json                 dev/eval split + leakage stats
  sam_masks/
    not_damaged_XX.png               110 SAM pseudo-GT masks (binary 0/255)
    meta/not_damaged_XX.json         per-image prompt/candidate metadata
    summary.json                     mask statistics
    qc_report.json                    per-mask QC flags + clean/flagged lists
  sam_masks_v1/                      first SAM attempt (defective; kept for provenance, not used)
  classical/
    final/
      not_damaged_XX.png             110 final Task 2 predictions
      eval_metrics.json              Task 3 metrics (strict JSON, nulls not NaN)
      eval_summary.csv               per-split summary table
      per_image_dev.csv              88 rows — every dev image
      per_image_eval.csv             22 rows — every eval image
    <other tags>/                    experiment predictions (trial tags)
  experiments/log.jsonl              26 Task 2 trials (kept + discarded)
  evaluation/analysis_summary.json   error taxonomy + worst/best lists
  video_tracking/
    tracked_output.mp4               annotated video (H.264, 1280×720, 24 fps, 60 s)
    tracks.csv                       1 582 rows: frame, t_sec, track_id, status, x, y, area, hits
    track_summary.json               track list, per-frame stats, frame_kinds
  task4_rerun.log                    Task 4 run log
report/
  report.pdf                         final 17-page report
  report.html                        same content as HTML
  figures/                           13 figures (QC sheet, tracking frames, worst cases, …)
```

## Video link

The assignment asks for a **public Google Drive link** to the annotated video.
Current state: **no Drive link has been created yet** — `report/report.pdf` says so
explicitly rather than showing a placeholder or an invented URL. To finish:

1. Upload `outputs/video_tracking/tracked_output.mp4` to Google Drive, share
   "anyone with the link".
2. `python src/set_drive_link.py "https://drive.google.com/file/d/<ID>/view?usp=sharing"`
   — this writes `report/drive_link.txt` and rebuilds `report.html` + `report.pdf`.

## Publishing

The repository has **no git remote configured** — it exists only locally. Nothing is
claimed to be public. To publish: create a GitHub repo, `git remote add origin <url>`,
`git push -u origin master`. Never commit `weights/*.pth`, the dataset zip, or any
credentials (`.gitignore` already excludes them; no secrets are tracked).

## AI tools disclosure

AI coding assistance (an AI coding agent) was used to help write the Python code, run
experiments, and draft the report. All methods are classical, fully explained in the
report, and reproducible from this repo; the experiment log records every trial including
failures. I can walk through every part of the implementation and modify it on request.
