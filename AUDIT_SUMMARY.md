# AUDIT SUMMARY — Project Final Audit and Required Fixes

Date: 2026-12-15 · Scope: audit + targeted fixes of the existing project (no rebuild,
folder structure preserved, original dataset untouched).

---

## 1. Files modified / added

| File | Change |
|---|---|
| `src/task4_track.py` | **Bug fix 1 (lifecycle)**: skipped/gated frames now age every track; `CARD_FRAC_GATE=0.50` + `CARD_PERSIST=8` retire all tracks 8 title-card frames after a scene change; retire on `misses > MAX_MISSES`; CSV `status` enhanced to `detected / coasting / occluded`; render draws only `last_frame == f` (no stale boxes/IDs, no ghosts), trails break at gaps. **Bug fix 2 (identity)**: lost-track re-acquisition cost is now position-first — `LOST_AREA_W = 8.0` instead of 40 — because a hand grip turns an egg edge-on (area 4 052 → 1 046 work-px) and the old area prior outweighed the 41 px position margin and swapped track IDs at f748. **Bug fix 3 (render)**: the trail draws only the contiguous suffix ending at the current detection (removes a floating stale fragment at t≈28.8 s). |
| `src/task1_qc.py` | **New** — per-mask QC: presence, dims, binary values, empty / speckle / leak_like / border_leak / merged_suspect flags; writes `outputs/sam_masks/qc_report.json` + `report/figures/task1_qc_sheet.jpg`. (QC flag logic fixed after a first pass: `fragmented` false positives removed, meta loaded before gates, big-component threshold 1 %.) |
| `src/task3_evaluate.py` | Patched: strict JSON (`NaN/Inf → null` via `_finite`), `surf_dist` null when a mask is empty, hard error on non-finite core metrics, per-image CSV export (`per_image_dev.csv`, `per_image_eval.csv`, `eval_summary.csv`). Metrics unchanged. |
| `src/make_report.py` | New §1.1 SAM QC block + figure; Task 3 heading/ caveat box ("predictions vs SAM pseudo-GT" — never "accuracy"); Task 4 detector/tracker/result paragraphs rewritten for the corrected tracker (lifecycle + re-acquisition fixes, corrected identity story, continuity caveat); new §5 Conclusion and §6 Reproducibility; the "link pending" placeholder replaced with an explicit statement that no Drive URL exists yet and what the manual step is. |
| `src/make_report_figs.py` | `task4_frames` helper (contact sheet of annotated frames from the current tracked output). |
| `src/build_report.py` | PDF footer page numbers ("… page X / Y"). |
| `report/report.pdf` | Rebuilt: **17 pages**, footer page numbers, new Task 4 content + QC section, no placeholder text. |
| `report/report.html`, `report/figures/*` | Rebuilt (incl. `task4_tracking_frames.jpg` and `task1_qc_sheet.jpg`). |
| `outputs/video_tracking/tracked_output.mp4` | Regenerated: H.264 High, 1280×720, 24 fps, 60.00 s, 1 440 frames, 6.42 MB. |
| `outputs/video_tracking/tracks.csv` | Regenerated: 1 582 rows, frames 221–1011, `{detected 1365, coasting 69, occluded 148}`. |
| `outputs/video_tracking/track_summary.json` | Regenerated: 2 tracks, `frame_kinds {title_card 650, occluded 29, egg_scene 761}`, `frame_stats` per frame. |
| `outputs/task4_rerun.log` | Task 4 run log of the final run. |
| `README.md` | Rewritten to cover every required section (overview, problem, dataset, architecture, install/deps, all four task commands, checkpoint download, evaluation methodology, results + limitations, outputs tree, video-link status, repo visibility status). |
| `outputs/sam_masks/qc_report.json` | New (see `task1_qc.py`). |
| `outputs/classical/final/{eval_summary.csv,per_image_dev.csv,per_image_eval.csv}` | New CSV exports from the patched Task 3 script (numbers identical to `eval_metrics.json`). |

Nothing was deleted; `outputs/sam_masks_v1/` is preserved untouched as provenance.
`data/dataset/all/` was **not modified** (read-only usage; verified 110 images intact).

---

## 2. Bugs fixed

1. **Task 4 — track lifecycle (ghost IDs, IDs on title cards).** Very old tracks were drawn on
   the green title cards and unrelated scenes because (a) skipped/gated frames did not
   increment `misses`, so tracks never expired; (b) any live track was painted wherever it
   was last seen. Fixed by aging every frame, retiring on a title-card run (scene boundary)
   or `misses > 120`, and rendering only tracks detected in the current frame (occluded
   tracks appear as HUD text only; trails break at gaps).
2. **Task 4 — identity swap at the f748 re-acquisition** (`LOST_AREA_W` 40 → 8). Verified
   by computation: with weight 40, swapped cost 399.4 < correct 426.6 (ID swap); with
   weight 8, correct 355.9 < swapped 383.4. The corrected pairing is the nearest-position
   one and agrees with the raw frames and the video's own "Hard-Boiled egg" caption.
3. **Task 4 — stale trail fragment** at t ≈ 28.8 s (leftover stamps before an occlusion
   gap in `trail[-40:]`). Now only the contiguous trail suffix is drawn.
4. **Task 3 — NaN/inf and empty-mask handling.** Non-finite values are serialised as
   `null`; surface distance is null when a mask is empty; non-finite core metrics raise.
5. **Task 1 QC — `fragmented` flag false positives** (meta loaded after gates, threshold
   too small). Fixed; `fragmented` now 0 and a true `merged_suspect` flag added.
6. **Report — placeholder "link pending"** removed; replaced by an explicit statement.
7. **Report — Task 4 narrative** corrected (identity by position continuity + caveat that
   the two eggs are visually identical).

---

## 3. Scripts executed (audit pass)

```
python3 src/task4_track.py --video /home/user/work/video/egg_tracking.mp4 --out outputs/video_tracking   # 90 s, 1440 frames, 2 tracks
ffmpeg (imageio-ffmpeg) -c:v libx264 -crf 23 -pix_fmt yuv420p -movflags +faststart                        # H.264 re-encode, 6.42 MB
task4_frames(...) in src/make_report_figs.py                                                              # regenerate task4_tracking_frames.jpg
python3 src/make_report.py && python3 src/build_report.py                                                 # report.html + report.pdf (17 pp)
```
(Scripts run earlier in the audit pass: `task1_qc.py`; `task3_evaluate.py --pred_tag final --sets dev eval`;
`task3_analysis.py`; `make_task1_fig.py`; `make_report_figs.py`; `make_report.py`; `build_report.py`.)

---

## 4. Tests / checks — results

| Check | Result |
|---|---|
| `py_compile` all 16 files in `src/` | PASS (0 failures) |
| Dataset untouched | PASS — 110 jpgs in `data/dataset/all/`, no data diffs vs HEAD |
| Image ↔ SAM mask ↔ meta ↔ final prediction mapping | PASS — 110/110 each, 1:1 by numeric id, no missing/extra; all masks & preds 640×640, binary {0,255} |
| Split covers the dataset | PASS — dev 88 + eval 22 = 110, all ids covered |
| Task 3 JSON ↔ CSV consistency | PASS — dev mean IoU 0.4949 vs 0.4949, eval 0.3271 vs 0.3271; CSV row counts 88 / 22 |
| Task 3 strict JSON (no NaN/Inf) | PASS |
| Task 4 CSV ↔ summary consistency | PASS — hits 660 / 705 match `detected` rows; frames contiguous 221–1011; `t_sec` consistent with frame/24 |
| Task 4 video | PASS — opens, decodes 1 440 frames, 1280×720, 24 fps, 60.00 s, H.264 |
| Title-card cleanliness | PASS — 0 `n_tracks` on all 650 title-card frames; tracks retired at frame 1012 (verified on frames 60, 1100, 1300, 1435) |
| Ghost IDs after fix | PASS — no boxes drawn on any occluded/coasting frame (HUD text only) |
| Report PDF | PASS — opens, 17 pages, footer "page X / Y", no "link pending", Task 4 text matches the latest outputs |
| Visual review | PASS — tracked video frames inspected at beginning (title card), middle (hand-carry, double occlusion, re-acquisition), end (closing card); report Task 4 page screenshot checked |

Nothing failed.

---

## 5. Latest numbers (after fixes)

- **Task 2/3 (unchanged by this audit):** dev IoU **0.495** (Dice 0.526, CI .417–.563,
  spec 0.986), eval IoU **0.327** (Dice 0.398, CI .191–.472, spec 0.980); non-empty-GT
  subset dev n=77 → 0.514, eval n=21 → 0.343.
- **Task 1 QC:** 110/110 masks; flags `speckle 39, leak_like 6, border_leak 4, empty 12,
  merged_suspect 1`; clean 58 / flagged 52.
- **Task 4 (post-fix):** 2 tracks — track 1 (left/raw egg) 660 detections, first 9.21 s,
  last 41.71 s, mean area 4 017 px²; track 2 (middle egg, "Hard-Boiled" caption at 17.5 s)
  705 detections, first 9.21 s, last 41.58 s, mean area 4 482 px². Frame kinds: 761
  egg-scene, 29 occlusion/fade, 650 title-card. CSV status counts: detected 1 365,
  coasting 69, occluded 148.
- **Task 4 identity:** track 1 stays the left egg the whole clip (it is never carried right);
  track 2 is the middle/boiled egg, lifted edge-on at ~30.3 s and set down right at
  (851, 506) from 34.6 s. Across the 30.3–31.1 s double occlusion the ID rests on position
  continuity (68.6 / 40.7 work-px vs 227 px swapped) — **an appearance-based proof is
  impossible because the two eggs look identical**.

---

## 6. Remaining limitations

- **Pseudo-GT only.** Task 2/3 metrics measure agreement with SAM pseudo-labels, not
  human-verified accuracy; SAM itself has 6 leak-like, 4 border-leak, 39 speckle and
  12 empty masks (58 clean / 52 flagged). This caps any measurable score and no "accuracy"
  claim is made.
- **Eval split is small (22 images) and harder** by design (unseen scenes); the 0.327 eval
  IoU has a wide CI (.19–.47).
- **White-on-white scenes** remain the dominant Task 2 failure mode (20 dev / 9 eval empty predictions).
- **Task 4:** during a hand occlusion the egg is invisible for 1–3 s — the tracker reports
  HUD text only, no mask; fast-spin blur gives smaller masks; identity through a full
  occlusion is a continuity claim, not appearance-based recognition.
- Reference repo `dhrupad1304/Vision_seg` reports dev IoU 0.4636 / eval 0.5394 — our dev is
  higher (0.495), our eval is lower (0.327); reported honestly, not tuned on eval.
- The tracking video is not committed (`data/video/` is gitignored — re-download with the
  README command); the annotated output `outputs/video_tracking/tracked_output.mp4` **is**
  committed.

---

## 7. Manual actions still required (owner)

1. **Google Drive video link** — upload `outputs/video_tracking/tracked_output.mp4`,
   share "anyone with the link", then run
   `python src/set_drive_link.py "https://drive.google.com/file/d/<ID>/view?usp=sharing"`.
   This writes `report/drive_link.txt` and rebuilds the report. **No URL is invented or
   claimed until this is done** — the report and README say "not yet uploaded".
2. **Publish** — the repo has no git remote; the public status is unverified by definition.
   Create a GitHub repo, add the remote, push `master`. `.gitignore` excludes weights,
   dataset and caches; no secrets are tracked.
3. Optional: re-upload the rebuilt submission zips after pushing.
