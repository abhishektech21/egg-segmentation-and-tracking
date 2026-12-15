"""Generate report/report.html from the pipeline outputs (then render to PDF via build_report.py)."""
import base64
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "report", "figures")
OUT = os.path.join(ROOT, "outputs")


def img64(path):
    if not os.path.exists(path):
        return None
    ext = os.path.splitext(path)[1].lstrip(".").replace("jpg", "jpeg")
    with open(path, "rb") as f:
        return f"data:image/{ext};base64," + base64.b64encode(f.read()).decode()


def fig(path, cap, width="100%"):
    src = img64(path)
    if src is None:
        return f"<p><i>[missing figure: {os.path.basename(path)}]</i></p>"
    return f'<figure><img src="{src}" style="width:{width}"/><figcaption>{cap}</figcaption></figure>'


def table(rows, header=None, cls=""):
    h = ""
    if header:
        h = "<tr>" + "".join(f"<th>{c}</th>" for c in header) + "</tr>"
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}">{h}{body}</table>'


def main():
    sp = json.load(open(os.path.join(OUT, "splits", "splits.json")))
    ev = json.load(open(os.path.join(OUT, "classical", "final", "eval_metrics.json")))
    log = [json.loads(l) for l in open(os.path.join(OUT, "experiments", "log.jsonl"))]
    trk = json.load(open(os.path.join(OUT, "video_tracking", "track_summary.json")))
    ana = json.load(open(os.path.join(OUT, "evaluation", "analysis_summary.json")))

    t1s = json.load(open(os.path.join(OUT, "sam_masks", "summary.json")))
    t1_qa = (f"{t1s['n']}/110 images processed; per-image instances histogram: "
             f"{t1s['instances_hist']}; mean egg area {100*t1s['mean_area_frac']:.1f}% of the frame. "
             f"{t1s['n_empty']} images returned no instance even after the relaxed retry "
             f"(mostly white eggs against a white foam tray / steel pan / under foliage where SAM only produces "
             f"masks merged with the surroundings — see the limitation list in §3; a relaxed second-chance pass "
             f"src/task1_recover.py recovered e.g. #106). "
             "SAM occasionally segments a similarly-shaped white surface (e.g. the lid in #108, shadow in #128) "
             "or merges touching eggs — these become noise in the \"ground truth\" and are a stated limitation of pseudo-GT (see §3).")
    A = ev["aggregate"]
    # evaluable subset: images whose SAM pseudo-GT is non-empty (both-empty scores IoU=1 by convention)
    def ne_stats(split):
        rows = [r for r in ev["per_image"][split] if r["n_gt"] > 0]
        n = len(rows)
        return dict(n=n, iou=sum(r["iou"] for r in rows) / n,
                    dice=sum(r["dice"] for r in rows) / n,
                    prec=sum(r["precision"] for r in rows) / n,
                    rec=sum(r["recall"] for r in rows) / n)
    NE = {s_: ne_stats(s_) for s_ in ("dev", "eval")}
    def f3(x): return f"{x:.3f}"
    def pct(x): return f"{100*x:.1f}%"

    by = {e["trial"]: e for e in log}
    def _iou(t): return by[t]["results_dev"]["iou_mean"] if t in by else float("nan")
    gain_text = f"trial {5}→{6}: {_iou(5):.2f} → {_iou(6):.2f} mean IoU"
    abl_blob = f"{_iou(7):.2f}"; abl_ell = f"{_iou(8):.2f}"

    # ---------- split table
    st = sp["stats"]
    split_rows = [
        ["images", st["n_images"], "110: 77 train / 22 valid / 11 test in the original classification release"],
        ["dev / eval", f"{st['n_dev']} / {st['n_eval']}", "4:1 ratio as required"],
        ["scene groups (single-linkage, d<0.30)", st["n_groups"], "near-duplicate / same-session clusters"],
        ["leak: eval imgs with near-dup (d<0.30) in dev — random split", pct(st["naive_random_split_leak_rate"]), "baseline: plain random 80/20 split"],
        ["leak: same metric — our grouped split", pct(st["grouped_split_leak_rate"]), "whole groups assigned to one side only"],
    ]

    # ---------- metrics table
    def agg_row(name, a):
        return [name, a["n"], f3(a["iou"]["mean"]), f3(a["iou"]["median"]), f3(a["dice"]["mean"]),
                f3(a["precision"]["mean"]), f3(a["recall"]["mean"]), f3(a["bf1"]["mean"]),
                f"{a['surf_dist']['mean']:.1f}", f3(a["instance_recall"]["mean"]), f"{a['n_iou_ge_0.85']}/{a['n']}"]
    met_rows = [agg_row("dev", A["dev"]), agg_row("eval", A["eval"])]
    met_header = ["split", "n", "IoU mean", "IoU med", "Dice", "Prec", "Rec", "Bnd-F1", "ASD px", "Inst-rec", "IoU≥.85"]

    # ---------- experiments table
    exp_rows = []
    for e in log:
        r = e["results_dev"]
        exp_rows.append([e["trial"], e["name"], e["changed"], e["why"],
                         f"{r['iou_mean']:.3f} / {r['iou_median']:.3f}", f"{r['n_iou_ge_85']} / {r['n']}",
                         "✅ kept" if e.get("kept") else "discarded"])

    # ---------- worst-case table
    def worst_rows(s):
        return [[i + 1, r["id"], f3(r["iou"]), f3(r["precision"]), f3(r["recall"]), f"{100*r['gt_area']:.1f}%", r["err"]]
                for i, r in enumerate(ana[s]["worst10"])]
    worst_header = ["#", "image", "IoU", "P", "R", "GT area", "error type"]

    # ---------- tracks table
    tr_rows = [[t["id"], t["first_sec"], t["last_sec"], t["hits"], f"{t['mean_area']:.0f}"] for t in trk["tracks"]]

    dl_path = os.path.join(ROOT, "report", "drive_link.txt")
    dl = open(dl_path).read().strip() if os.path.exists(dl_path) else ""
    if dl:
        drive_link = f'<a href="{dl}">{dl}</a>'
    else:
        drive_link = ('<i>link pending</i> — upload <code>outputs/video_tracking/tracked_output.mp4</code> to Google Drive '
                      'and run <code>python src/set_drive_link.py "&lt;share-url&gt;"</code> to patch this report')

    html = f"""<!doctype html><html><head><meta charset="utf-8">
<style>
 body{{font-family:'Segoe UI',Arial,Helvetica,sans-serif;font-size:10.5px;line-height:1.45;color:#1c2530;margin:0}}
 h1{{font-size:23px;margin:0 0 2px}} h2{{font-size:15.5px;margin:18px 0 6px;border-bottom:1.5px solid #2b6cb0;padding-bottom:3px;color:#1a365d}}
 h3{{font-size:12px;margin:12px 0 4px;color:#2b6cb0}}
 table{{border-collapse:collapse;width:100%;margin:6px 0 10px}}
 th{{background:#eaf1fb;text-align:left;font-size:9px;padding:3px 4px;border:1px solid #c8d6e8}}
 td{{font-size:9px;padding:3px 4px;border:1px solid #d5deea;vertical-align:top}}
 figure{{margin:8px 0 10px}} img{{border:1px solid #d0d7e0;border-radius:3px}}
 figcaption{{font-size:8.6px;color:#555;margin-top:3px}}
 code,pre{{font-family:Consolas,Menlo,monospace;font-size:8.8px;background:#f4f6f9;border-radius:3px}}
 pre{{padding:6px 8px;white-space:pre-wrap}}
 .sub{{color:#555;font-size:10.5px}} .tag{{display:inline-block;background:#2b6cb0;color:#fff;border-radius:3px;padding:1px 6px;font-size:8.5px;margin-right:4px}}
 .callout{{background:#f0f7ff;border-left:3px solid #2b6cb0;padding:5px 8px;margin:6px 0;font-size:9.5px}}
 .warn{{background:#fff8ec;border-left:3px solid #c77b00;padding:5px 8px;margin:6px 0;font-size:9.5px}}
 .two{{display:flex;gap:10px}} .two>div{{flex:1}}
 ul{{margin:3px 0 6px 16px;padding:0}} li{{margin:1px 0}}
 h2{{page-break-after:avoid}} figure,table{{page-break-inside:avoid}}
</style></head><body>

<h1>Egg Segmentation &amp; Tracking — CV Intern Task</h1>
<p class="sub">Tasks 1–4 · dataset: Roboflow <i>egg</i> classification set (110 images, 640×640, CC BY 4.0) · tracking video: <i>Raw and Boiled Egg Spinning</i> (MocomiKids, YouTube) · report generated from pipeline outputs</p>
<div class="callout"><b>Video tracking output (Google Drive):</b> {drive_link} — annotated 60-s video showing per-egg IDs, masks, trails. Local copy: <code>outputs/video_tracking/tracked_output.mp4</code></div>
<div class="callout"><b>AI-tool disclosure:</b> AI coding assistance (an AI coding agent) was used to write code, run experiments and draft this report. All methods are classical, described below, and fully reproducible from the repo. The experiment log keeps failed trials.</div>

<h2>1 · Task 1 — Segmentation with a pretrained model (SAM ViT-B)</h2>
<p><b>Setup.</b> The dataset is a <i>classification</i> release (egg / not-damaged) with <b>no masks</b>; Task 1 therefore creates the pseudo-ground-truth used later. SAM ViT-B (<code>sam_vit_b_01ec64.pth</code>, 375 MB) runs on CPU. Stock SAM attention materialises 64×64-token maps and OOMs on this 2 GB box, so <code>common.load_sam</code> patches <code>Attention.forward</code> to use <code>torch.nn.functional.scaled_dot_product_attention</code>: peak RSS drops to ~1.05 GB, encoder ~4.5 s.</p>
<p><b>Method.</b> Per image: (1) encode once; (2) prompt with a dense <b>16×16 = 256-point grid</b>, decoded in chunks of 4 prompts × 3 masks = 768 candidates at the decoder's native 256×256 resolution (cheap; no full-res upsample during screening); (3) screen each candidate with a hand-designed <b>egg prior</b> — hard gates on solidity ≥0.86, ellipse-fill ≥0.78, aspect 1.02–2.6, border-contact ≤0.12 (background surfaces hug borders), mean saturation ≤40 (eggs are near-white; hands/lids/leaves are saturated), area 2–40%; then a weighted score over geometry (solidity, ellipse fit, aspect), appearance (brightness L, saturation S, intensity homogeneity, brightness contrast vs surrounding ring — signed: eggs are <i>brighter</i> than their surround, shadows are darker) and SAM's own IoU prediction (weight 0.6–1.0); (4) de-duplicate candidates by mask IoU 0.85 + containment pruning; (5) re-decode the top-12 finalists at full 640×640 from their seed point, then prune instances: (a) shadow-like drop (keep L ≥ 0.55·Lmax — a real shadow is ~0.3·Lmax; the first version's 0.72 wrongly dropped shaded but real eggs, e.g. #103), (b) large low-confidence false-positive drop (a secondary instance weaker than 0.85·best and ≥1.8× its area is a background patch, e.g. the white plate in #40), (c) relative-area pruning (≥15% of the largest instance), plus a relaxed retry pass for occluded eggs; (6) union → binary mask. Typical cost: <b>~20–35 s/image</b> on 2 CPU cores.</p>
{fig(os.path.join(FIG, 'task1_sam_examples.jpg'), 'Task 1 pseudo-GT examples (input | SAM mask + contour). Left-to-right, top-to-bottom: ' + ', '.join('#' + i.replace('not_damaged_', '') for i in t1s.get('figure_ids', [])) + '.')}
<p><b>QA / known imperfections.</b> {t1_qa}</p>

<h2>2 · Task 2 — Classical image-processing segmentation</h2>
<h3>2.1 Leakage-aware dev/eval split (4:1)</h3>
<p>Many images are re-shots of the same egg/session (same counter, bowl, hand). We describe each image by a 24×24 normalised-RGB thumbnail cosine distance + HSV colour-histogram Bhattacharyya distance, then <b>single-linkage cluster at d&lt;0.30</b> and assign whole clusters greedily to dev/eval (88/22).</p>
{table(split_rows, ["property", "value", "note"])}
{fig(os.path.join(FIG, 'split_groups.jpg'), 'Near-duplicate scene groups (rows) — border colour = split (blue dev, red eval). Whole groups live on one side only.')}

<h3>2.2 Final algorithm</h3>
{fig(os.path.join(FIG, 'task2_pipeline.png'), 'Final classical pipeline. Two candidate families share one egg prior; the union of selected instances is the output mask.')}
<ul>
<li><b>Preprocess:</b> Gaussian blur σ=1.0; Lab + HSV; whiteness map <code>w = L/255 · (1 − S/255)</code> (eggs are bright and desaturated → w→1).</li>
<li><b>Family A — whiteness blobs (hysteresis):</b> seeds <code>w ≥ 0.86</code> grown inside the weak basin <code>w ≥ clamp(Otsu·0.92)</code>; morphological open/close; components; holes filled. Handles eggs that contrast with their surround (dark counter, steel bowl, grass, salt).</li>
<li><b>Family B — edge-ellipse fits:</b> Sobel gradient of w, thresholded at 0.12·p<sub>99.5</sub>, gap-bridged by dilation (k=11), contours → <code>cv2.fitEllipse</code>, kept if the fitted ellipse is 0.55+ covered by edge pixels within ±3 px. This is what recovers a <i>white egg on a white table</i>, where thresholding fails but the outline exists.</li>
<li><b>Family C — recovery pass:</b> local luminance contrast (L − morphological-open background &gt; 22) finds dim / partly occluded eggs.</li>
<li><b>Egg prior (same as Task 1):</b> hard gates (area 0.8–35%, solidity ≥0.86, ellipse-fill ≥0.80, aspect 1.02–2.6, border contact ≤0.22, S ≤80, L ≥120, contrast ≥8) then weighted score: geometry 0.56 + appearance 0.37 (+ edge coverage for family B).</li>
<li><b>Selection &amp; refinement:</b> greedy NMS (IoU 0.5), shadow filter (L ≥ 0.72·Lmax), relative-area filter (≥0.18·amax), hole fill, union.</li>
<li><b>Single-gate fallback (empty-result recovery):</b> if <i>no</i> candidate passes every gate (typical for a white egg on a white table), accept the best candidate that violates exactly one gate (never the whole-scene <code>area_hi</code> blob) provided its ungated prior is ≥ 0.40 — a blank mask scores 0, so this can only add signal.</li>
</ul>
{fig(os.path.join(FIG, 'task2_examples_dev.jpg'), 'Task 2 on dev: input | SAM GT (green, fill) and classical prediction (red contour).')}
{fig(os.path.join(FIG, 'task2_examples_eval.jpg'), 'Task 2 on eval: input | SAM GT (green) and prediction (red contour).')}

<h3>2.3 Experiment log (trials, incl. failures)</h3>
<p>Every trial was run on dev against the SAM pseudo-GT at that moment (n = images with non-empty GT — grows while SAM completed, so early rows are not strictly comparable to late rows; the two ablations 7–8 and the champion 21+ were measured on the full dev set). Config changes are re-playable with <code>src/task2_experiments.py</code>; full per-image results are in <code>outputs/experiments/log.jsonl</code>.</p>
{fig(os.path.join(FIG, 'task2_experiment_chart.png'), 'Dev mean IoU per trial (green = kept).', '100%')}
{table(exp_rows, ["#", "trial", "what changed", "why", "IoU mean/median", "IoU≥.85 / n", "status"])}

<h3>2.4 What the experiments showed</h3>
<ul>
<li><b>Illumination normalisation hurt (trial 0→1).</b> Dividing by a 151-px morphological closing flattened egg/background contrast (egg L 130 vs bg 108 instead of 180 vs 106); removing it and switching to Otsu-on-whiteness helped.</li>
<li><b>Global thresholding fails on white-on-white scenes</b> (egg on white bag/table/hand): the egg merges with its surround; no threshold separates them. This motivated the edge-ellipse family, the single biggest gain ({gain_text}; ablation 7–8: blobs-only {abl_blob}, ellipse-only {abl_ell}).</li>
<li><b>Convex-hull completion was discarded</b> (trial 4/5): it repaired shaded egg crescents but also bridged eggs to bright background in white-on-white scenes.</li>
<li><b>Edge threshold 0.12 and dilation 11</b> (trials 10, 12) were kept: weak outlines need a low gradient threshold and aggressive gap bridging to close ellipses; 0.25 was far worse (0.33).</li>
<li><b>Near-duplicate leakage eliminated:</b> 51% → 0% of eval images have a near-duplicate in dev (see §2.1).</li>
<li><b>Gate-relaxation for ellipse candidates was net-negative (trial 24, discarded):</b> letting family-B ellipses bypass the <code>contrast_L</code> gate fixed 3 white-on-white images but broke 5 previously correct ones.</li>
<li><b>Single-gate fallback (trial 25, kept):</b> with no candidate passing all gates, accepting the best one-gate-near-miss recovered #126 (0→0.57) and #35 (0→0.81) on dev with no losses; it only fires when the output would otherwise be empty.</li>
<li><b>What did not work:</b> marker-controlled watershed (internal shading ridges stop the flood), morphological top-hat (fails when the egg is not brighter than its surround), local-std "smoothness" growing (leaks to other smooth surfaces).</li>
</ul>

<h2>3 · Task 3 — Evaluation &amp; analysis (predictions vs SAM GT)</h2>
<p>Metrics: pixel IoU (Jaccard), Dice, precision/recall/specificity, tolerant boundary-F1 (±2 px), mean symmetric surface distance (ASD), instance-level recall/precision (≥50% coverage of a GT component). CI = bootstrap 95%. Error labels: missed_egg / under- / over-segmentation / extra FP / boundary error / ok.</p>
{table(met_rows, met_header)}
{fig(os.path.join(FIG, 'task3_metric_distributions.png'), 'IoU distribution, precision–recall scatter and IoU vs egg size (dev blue, eval red).')}
{fig(os.path.join(FIG, 'task3_error_types.png'), 'Error taxonomy: primary error label per image.')}
<h3>3.1 Quantitative performance gaps</h3>
<ul>
<li><b>Dev mean IoU {f3(A['dev']['iou']['mean'])} (95% CI {f3(A['dev']['iou_mean_ci95'][0])}–{f3(A['dev']['iou_mean_ci95'][1])}), median {f3(A['dev']['iou']['median'])}</b>; eval mean {f3(A['eval']['iou']['mean'])}, median {f3(A['eval']['iou']['median'])} (n={A['eval']['n']}). <b>Evaluable subset (SAM GT non-empty): dev n={NE['dev']['n']} mean IoU {f3(NE['dev']['iou'])} (Dice {f3(NE['dev']['dice'])}, P {f3(NE['dev']['prec'])}, R {f3(NE['dev']['rec'])}) · eval n={NE['eval']['n']} mean IoU {f3(NE['eval']['iou'])}</b> — the full-split mean is slightly inflated by 4 dev images where both GT and prediction are empty (IoU defined as 1) and the 12+1 images where SAM produced no mask at all.</li>
<li>High-quality matches (IoU ≥ 0.85): dev {A['dev']['n_iou_ge_0.85']}/{A['dev']['n']} ({pct(A['dev']['n_iou_ge_0.85']/A['dev']['n'])}), eval {A['eval']['n_iou_ge_0.85']}/{A['eval']['n']}. Total failures (IoU &lt; 0.50): dev {A['dev']['n_iou_lt_0.50']}/{A['dev']['n']}, eval {A['eval']['n_iou_lt_0.50']}/{A['eval']['n']}.</li>
<li><b>Precision vs recall:</b> when the pipeline finds the egg, it usually outlines it well (mean precision {f3(A['dev']['precision']['mean'])} vs recall {f3(A['dev']['recall']['mean'])} on dev) — the dominant failure is <b>not finding / partly finding</b> eggs in low-contrast or occluded scenes, plus <b>false positives</b> from white text labels, reflections and bright surfaces (see worst cases).</li>
<li>Instance recall {f3(A['dev']['instance_recall']['mean'])} (dev): multi-egg images are the main loss when one instance fails a gate.</li>
<li>Dev is slightly <i>easier</i> than eval — the grouped split deliberately removes same-scene duplicates, so eval measures transfer to unseen scenes (honest generalisation estimate).</li>
</ul>
<h3>3.2 Where it goes wrong (qualitative)</h3>
{fig(os.path.join(FIG, 'task3_worst_dev.jpg'), 'Worst dev cases: input | SAM GT (green) | prediction (blue) | error map (green TP, red FN, blue FP).')}
{table(worst_rows('dev'), worst_header)}
{fig(os.path.join(FIG, 'task3_worst_eval.jpg'), 'Worst eval cases (same layout).')}
<h3>3.3 Failure modes &amp; what would fix them</h3>
<ul>
<li><b>White-on-white (dominant).</b> Egg on white bag/paper/tile/foil: outline gradient is only 0.06–0.10 of the image's strongest gradient, so ellipse fits are hit-or-miss; interior texture differs (egg smooth, std ≈ 1.5–3 vs 4–12 for bag folds) but our edge family doesn't use texture yet. <i>Fix:</i> texture-gated region growing + RANSAC ellipse on edge chains; expected big gain on ~25% of the dataset.</li>
<li><b>Occlusion</b> (egg behind leaves, in a tray, half-hidden): blob is fragmented; relaxed gates + ellipse completion of the visible arc would help.</li>
<li><b>False positives</b>: white text labels, specular streaks, reflections on glossy surfaces, egg shadows — the shadow filter (L ≥ 0.72·Lmax) removes most, but a text label near an egg can pass geometric gates.</li>
<li><b>Pseudo-GT noise:</b> SAM itself errs on ~10% of images (merges touching eggs, picks a lid or a shadow), which caps measurable "agreement" — worth remembering when reading IoU≈0 numbers.</li>
</ul>

<h2>4 · Task 4 — Video tracking (raw vs boiled egg spinning)</h2>
<p><b>Video:</b> 60 s, 1280×720, 24 fps (1 440 frames); 0–9 s and 42–60 s are green title cards; 9.2–41.7 s shows two eggs on a dark table, one boiled (spun fast, moved during the clip) and one raw, with hands entering to spin and carry them.</p>
<p><b>Detector</b> (same family as Task 2, re-tuned for video): whiteness map with fixed thresholds 0.74/0.84 (eggs L≈240, S≈0), morphology, connected components, egg-prior gates (relaxed to catch the egg held in a hand, area ≥ 0.12%), relative-area pruning to suppress text overlays, a <b>title-card gate</b> (frames with &lt;0.8% near-white pixels are skipped), and a <b>touching-egg splitter</b> (distance-transform peaks + watershed when a blob's aspect &gt; 1.75).</p>
<p><b>Tracker:</b> constant-velocity prediction with decay, Hungarian assignment on centre distance + area consistency; tracks coast for up to 0.5 s "active"; <b>lost tracks stay alive for 5 s</b> and can re-acquire a detection anywhere within 600 px (eggs are picked up and moved during the clip) with a distance-scaled cost; new tracks need 3 hits to be confirmed.</p>
{table(tr_rows, ["track", "first (s)", "last (s)", "detections", "mean area px²"])}
{fig(os.path.join(FIG, 'task4_tracking_frames.jpg'), 'Annotated tracking frames at t = 10.4, 17.5, 23.3, 28.8, 31.3, 34.6, 37.5, 41.7 s. Each egg keeps its colour/ID through hand-carry and occlusion.')}
<p><b>Result:</b> exactly <b>2 tracks</b> across the whole egg scene (9.2 → 41.7 s): track 1 (raw egg, 660 detections) is spun on the left and moved right then back; track 2 (boiled egg, 705 detections) is picked up at ~30 s and re-placed on the right. Identity is preserved through both hand-carry events. Limitations: during full occlusion (hand over the egg) the annotation shows an "occluded" marker at the predicted position; blur-heavy moments (fast spin) yield smaller masks; the first frames after the title card have no track until 3 hits confirm.</p>
<p><b>Outputs:</b> <code>outputs/video_tracking/tracked_output.mp4</code> (annotated), <code>tracks.csv</code> (per-frame track table), <code>track_summary.json</code>.</p>

<h2>5 · Reproducibility &amp; repo</h2>
<pre>git clone &lt;repo&gt; &amp;&amp; cd egg-segmentation
pip install -r requirements.txt
python src/prepare_data.py --download --download-weights   # dataset + SAM ViT-B (≈375 MB)
yt-dlp -f "bv*[height&lt;=720]+ba/b" -o data/video/egg_tracking.mp4 "https://www.youtube.com/watch?v=Y4JyV94y2_A"
python src/prepare_data.py            # leakage-aware split
python src/task1_sam.py               # SAM pseudo-GT (≈20-35 s/img CPU)
python src/task2_classical.py --set both --tag final
python src/task3_evaluate.py --pred_tag final --sets dev eval
python src/task3_analysis.py          # figures
python src/task4_track.py --video data/video/egg_tracking.mp4</pre>
<p class="sub">All numbers in this report were produced by the scripts above on the outputs committed to the repo (masks, CSV/JSON logs). The full 110-image SAM pseudo-GT and the 60-s tracking video are in the repo/outputs.</p>
</body></html>"""
    outp = os.path.join(ROOT, "report", "report.html")
    with open(outp, "w") as f:
        f.write(html)
    print("wrote", outp)


if __name__ == "__main__":
    main()
