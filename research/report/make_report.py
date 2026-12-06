"""
Builds the presentation report (HTML with inline SVG charts) from the saved experiment files.
Standard library only. Print to PDF with a Chromium browser, from the repository root:

    python research/report/make_report.py
    msedge --headless --no-pdf-header-footer --print-to-pdf=<abs path>.pdf <file URL of report.html>

Contains no dataset images (IAM is licensed for non-commercial use; local prescription images
contain identifiers).
"""

import datetime as dt
import html
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "research" / "results"
RUNS = ROOT / "runs"
OUT = ROOT / "research" / "report" / "report.html"

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"   # validated categorical set; aqua always labelled
INK, MUTED, GRID = "#1a1a19", "#6b6a66", "#e4e3df"


def metrics(run):
    p = RUNS / run / "metrics.jsonl"
    if not p.exists():
        p = RES / run / "metrics.jsonl"
    if not p.exists():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:      # a line still being written by a live run
            pass
    return rows


def best(rows):
    return min(rows, key=lambda r: r["val_cer"])


def pct(x, n=2):
    return f"{100 * x:.{n}f}%"


def table(head, rows, cls=""):
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'


def line_chart(series, ylo, yhi, ystep, ylabel, fmt, xmax, w=680, h=270):
    """series: list of (name, colour, [(x, y)]). Values above yhi are not drawn."""
    l, r, t, b = 52, 16, 30, 36
    X = lambda x: l + (w - l - r) * (x - 1) / (xmax - 1)
    Y = lambda y: t + (h - t - b) * (yhi - y) / (yhi - ylo)
    s = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img">']
    k = ylo
    while k <= yhi + 1e-9:
        s.append(f'<line x1="{l}" x2="{w - r}" y1="{Y(k):.1f}" y2="{Y(k):.1f}" stroke="{GRID}"/>'
                 f'<text x="{l - 6}" y="{Y(k) + 3:.1f}" text-anchor="end" class="ax">{fmt(k)}</text>')
        k += ystep
    step = 20 if xmax <= 120 else 40
    for x in [1] + list(range(step, xmax + 1, step)):
        s.append(f'<text x="{X(x):.1f}" y="{h - 20}" text-anchor="middle" class="ax">{x}</text>')
    s.append(f'<text x="{(l + w - r) / 2}" y="{h - 5}" text-anchor="middle" class="ax">epoch</text>')
    s.append(f'<text x="4" y="11" class="ax">{ylabel}</text>')
    lx = l + 130
    for name, col, pts in series:
        p = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in pts if y <= yhi)
        s.append(f'<polyline points="{p}" fill="none" stroke="{col}" stroke-width="1.8" stroke-linejoin="round"/>')
        s.append(f'<rect x="{lx}" y="4" width="14" height="4" fill="{col}"/><text x="{lx + 19}" y="11" class="lg">{name}</text>')
        lx += 30 + 6.2 * len(name)
    return "".join(s) + "</svg>"


def hbar(items, fmt, colour=BLUE, w=680, label_w=150):
    top = max(v for _, v in items)
    rh = 21
    s = [f'<svg viewBox="0 0 {w} {rh * len(items) + 4}" width="100%" role="img">']
    for i, (name, v) in enumerate(items):
        y = i * rh + 3
        bw = (w - label_w - 70) * v / top
        s.append(f'<text x="{label_w - 8}" y="{y + 11}" text-anchor="end" class="lg">{html.escape(name)}</text>'
                 f'<path d="M{label_w},{y} h{max(bw - 4, 0):.1f} q4,0 4,4 v7 q0,4 -4,4 h-{max(bw - 4, 0):.1f} z" fill="{colour}"/>'
                 f'<text x="{label_w + bw + 6:.1f}" y="{y + 11}" class="lg">{fmt(v)}</text>')
    return "".join(s) + "</svg>"


def mean_curve(runs):
    ms = [metrics(r) for r in runs]
    n = min(len(m) for m in ms)
    return [(i + 1, st.mean(m[i]["val_cer"] for m in ms)) for i in range(n)]


ctl = ["EXP-B1-001", "EXP-B1-002", "EXP-B1-003"]
aug = ["EXP-B1-A1-S1", "EXP-B1-A1-S2", "EXP-B1-A1-S3"]
long_ = ["EXP-B1-L1-S1", "EXP-B1-L1-S2", "EXP-B1-L1-S3"]
now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")


def seed_rows(runs):
    out = []
    for seed, r in enumerate(runs, 1):
        b = best(metrics(r))
        out.append((r, seed, b["epoch"], b["val_cer"], b["val_wer"], b["val_line_accuracy"]))
    return out


def agg(rows, i):
    v = [r[i] for r in rows]
    return st.mean(v), st.stdev(v)


C, A = seed_rows(ctl), seed_rows(aug)


def seed_table(rows):
    body = [(r[0], r[1], r[2], pct(r[3]), pct(r[4]), pct(r[5], 1)) for r in rows]
    c, w, e = agg(rows, 3), agg(rows, 4), agg(rows, 5)
    body.append(("<b>Mean ± SD</b>", "", "", f"<b>{pct(c[0])} ± {100 * c[1]:.2f}</b>",
                 f"{pct(w[0])} ± {100 * w[1]:.2f}", f"{pct(e[0], 1)} ± {100 * e[1]:.1f}"))
    return table(["Experiment", "Seed", "Best epoch", "CER", "WER", "Exact lines"], body)


test = json.loads((RUNS / "EXP-B1-001" / "test_evaluations.jsonl").read_text().splitlines()[0])
A1 = json.loads((RES / "EXP-B1-001-A1" / "report.json").read_text(encoding="utf-8"))
T1 = json.loads((RES / "EXP-B1-001-T1" / "report.json").read_text(encoding="utf-8"))
b001 = metrics("EXP-B1-001")
v001 = best(b001)

curve_series = [("100 epochs, mean of 3", BLUE, mean_curve(ctl)),
                ("stronger augmentation, mean of 3", ORANGE, mean_curve(aug))]
L = seed_rows(long_)
curve_series.append(("240 epochs, 3 seeds", AQUA, mean_curve(long_)))

loss_series = [("training loss", BLUE, [(x["epoch"], x["train_loss"]) for x in b001]),
               ("validation loss", ORANGE, [(x["epoch"], x["val_loss"]) for x in b001])]


def conf(rep):
    return [(f"{d['ref']} read as {d['hyp']}", d["count"]) for d in rep["top_substitutions"][:8]]


order = ["<=20", "21-35", "36-50", ">50"]
names = {"<=20": "20 or fewer", "21-35": "21–35", "36-50": "36–50", ">50": "over 50"}
len_rows = [(names[k], A1["cer_by_reference_length"][k]["lines"], pct(A1["cer_by_reference_length"][k]["cer"], 1),
             T1["cer_by_reference_length"][k]["lines"], pct(T1["cer_by_reference_length"][k]["cer"], 1)) for k in order]

cm, am, lm = agg(C, 3)[0], agg(A, 3)[0], agg(L, 3)[0]

page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>Handwritten text recognition and prescription understanding: results report</title>
<style>
@page {{ size: A4; margin: 14mm 15mm 11mm; }}
body {{ font: 10.2pt/1.45 "Segoe UI", Arial, sans-serif; color: {INK}; margin: 0; }}
h1 {{ font-size: 21pt; line-height: 1.2; margin: 0 0 4px; }}
h2 {{ font-size: 13.5pt; margin: 18px 0 6px; border-bottom: 1.5px solid {INK}; padding-bottom: 2px; break-after: avoid; }}
h3 {{ font-size: 11pt; margin: 12px 0 4px; break-after: avoid; }}
p, ul {{ margin: 5px 0; }} ul {{ padding-left: 18px; }}
table {{ border-collapse: collapse; width: 100%; margin: 6px 0; font-size: 9pt; }}
th {{ text-align: left; border-bottom: 1px solid {INK}; padding: 3px 6px 3px 0; }}
td {{ border-bottom: 1px solid {GRID}; padding: 2.5px 6px 2.5px 0; vertical-align: top; font-variant-numeric: tabular-nums; }}
tr, svg, .keep {{ break-inside: avoid; }}
.ax {{ font-size: 9px; fill: {MUTED}; }} .lg {{ font-size: 10px; fill: {INK}; }}
.sub {{ color: {MUTED}; }} .cap {{ color: {MUTED}; font-size: 8.5pt; }}
.tiles {{ display: flex; gap: 8px; margin: 12px 0; }}
.tile {{ flex: 1; border: 1px solid {GRID}; border-radius: 6px; padding: 8px 10px; }}
.tile b {{ display: block; font-size: 18pt; line-height: 1.2; }}
.note {{ border-left: 3px solid {ORANGE}; padding: 2px 0 2px 10px; }}
.page {{ break-before: page; }}
</style></head><body>

<h1>Handwritten text recognition and medical prescription understanding</h1>
<p class="sub">Training results and datasets · status as of {now} · research prototype, work in progress</p>
<div class="tiles">
<div class="tile">Baseline, IAM validation<b>{pct(cm)}</b>character error, mean of 3 seeds</div>
<div class="tile">Stronger augmentation<b>{pct(am)}</b>validation, mean of 3 seeds</div>
<div class="tile">Baseline, IAM test<b>{pct(test['cer'])}</b>one seed, evaluated once</div>
</div>
<p class="note"><b>Not for clinical use.</b> The system is a research recogniser. It is not validated on patients and never recommends, prescribes or changes medication. No prescription-understanding result is claimed yet.</p>

<h2>1. Summary</h2>
<ul>
<li>A reproducible line-level recogniser (7.32 million parameters) was built and trained on the IAM handwriting database.</li>
<li>Stronger augmentation lowered validation character error by {100 * (cm - am):.2f} points, a small but consistent gain that only just passed the rule set before the runs.</li>
<li>Test error of the first baseline is {pct(test['cer'])}, above the published 4.62% of a comparable model. The target set for this stage was <b>not met</b>.</li>
<li>A longer 240-epoch schedule, as used in that paper, lowered validation error by {100 * (am - lm):.2f} points. This is below the 0.2 points required in advance, so 100 epochs stays the default.</li>
</ul>
<p><b>Measures.</b> CER (character error rate) = character edits needed to turn predictions into references, divided by reference characters. WER is the same for words. Lower is better. "Exact lines" = share of lines with no error.</p>

<h2>2. Datasets</h2>
<h3>2.1 IAM Handwriting Database 3.0 (primary, general English handwriting)</h3>
<p>13,353 text lines, 1,539 pages, 657 writers; 300 dpi greyscale. Licence CC BY-NC 4.0 (non-commercial), obtained from Zenodo record 19003721 with checksums verified.</p>
{table(["Split (Aachen)", "Lines", "Pages", "Writers", "Use"],
       [("Train", "6,482", "747", "283", "model fitting"), ("Validation", "976", "116", "56", "all choices"),
        ("Test", "2,915", "336", "161", "final measurement only")])}
<p>No writer appears in more than one split (checked from the source files). 79 distinct characters; 15.5% of test words never occur in training. 2,009 lines carry IAM's own segmentation-error flag.</p>

<h3>2.2 Prescription and other data</h3>
{table(["Dataset", "Content", "Licence", "State and concerns"], [
 ("RxHandBD v3", "5,578 handwritten word crops", "CC BY 4.0 / MIT", "Used by the earlier model. Local copy is square 128×128; no writer IDs; no ethics statement"),
 ("Doctor's Handwritten Prescription BD v2", "4,680 crops of 78 medicine names", "CC BY 4.0, research use", "Used by the earlier model. Closed vocabulary; near-duplicates between train and test"),
 ("Local clinical images", "129 photos and scans, unlabelled", "unknown", "Contain identifiers. Local qualitative use only; no figures, no accuracy claims"),
 ("CVL, RIMES, Bentham", "other handwriting collections", "CC BY-NC / CC BY", "Reviewed, not downloaded"),
 ("RxNorm, DailyMed, Synthea, MIMIC-IV", "terminology and clinical text", "various", "Reviewed, not used")])}

<h2>3. Method</h2>
{table(["Part", "Setting"], [
 ("Input", "Line image, height 64, aspect ratio kept, width at most 1,600"),
 ("Model", "Residual CNN, column-wise max pooling, 3-layer bidirectional LSTM (256), CTC output with an auxiliary CTC shortcut"),
 ("Decoding", "Greedy; no dictionary or language model"),
 ("Optimiser", "AdamW, learning rate 0.001, divided by 10 at 50% and 75% of epochs; batch 16"),
 ("Augmentation", "rotation, slant, vertical scale, brightness, contrast, gamma, stroke thickness"),
 ("Reproducibility", "fixed seeds, deterministic mode, CTC loss on CPU; interrupted runs resume exactly (tested)"),
 ("Hardware", "NVIDIA RTX 3070 (8 GB), PyTorch 2.14.1; about 65–80 s per epoch")])}
<p>Before full training, four checks passed: memorising 100 lines (CER 0.02%), identical results for repeated runs, identical results after resume, and a short pilot on the full set. 46 automated tests accompany the code.</p>

<h2>4. Training results (validation set)</h2>
<h3>4.1 Baseline, 100 epochs (control)</h3>{seed_table(C)}
<h3>4.2 Stronger augmentation, 100 epochs</h3>{seed_table(A)}
<p>Changed together: probability 0.5→0.8, rotation ±1°→±2°, slant ±0.3→±0.5, vertical scale 0.9–1.1→0.8–1.2, wider brightness, contrast and gamma, stroke change 25%→30%. Rule set in advance: mean gain above 0.2 points and no seed worse than 4.23%. Measured gain: {100 * (cm - am):.3f} points. Because several settings changed, the effect of each is unknown.</p>
<div class="keep"><h3>4.3 Validation error during training</h3>
{line_chart(curve_series, 0.03, 0.12, 0.015, "validation CER", lambda v: f"{100 * v:.1f}%", 240)}
<p class="cap">Values above 12% (the first epochs) are not drawn. The two 100-epoch lines end at epoch 100. The stronger-augmentation and 240-epoch runs share settings up to epoch 50, so their lines overlap there.</p></div>
<div class="keep"><h3>4.4 Training and validation loss, baseline seed 1</h3>
{line_chart(loss_series, 0.0, 0.8, 0.2, "loss", lambda v: f"{v:.1f}", 100)}
<p class="cap">Values above 0.8 (first epochs) are not drawn. Validation loss stops falling while training loss keeps dropping: the model fits the training writers better than new ones.</p></div>
<div class="keep"><h3>4.5 240-epoch schedule, stronger augmentation</h3>{seed_table(L)}
<p>Rule set in advance: the three-seed mean must beat {pct(am)} (100 epochs) by more than 0.2 points. Measured gain: {100 * (am - lm):.3f} points, so the rule was <b>not met</b> and 100 epochs stays the default. All three seeds improved, but training takes about 5.0 hours per seed instead of 2.1. The runs were interrupted three times in total (two for seed 1, one for seed 3) and resumed from saved state.</p></div>

<div class="keep"><h3>4.6 Preprocessing screen, one seed each</h3>{table(["Step", "Best validation CER", "Gain over 3.94% control", "WER", "Promoted"], [("stretch", "3.90%", "0.03", "16.67%", "no"), ("median", "3.91%", "0.03", "16.58%", "no"), ("binarize", "3.99%", "-0.06", "17.04%", "no"), ("deskew", "3.93%", "0.01", "16.40%", "no")])}<p>Rule set in advance: a step gets more seeds only if it beats the control by at least 0.10 points. None did, so preprocessing stays off. One seed per step means this shows "not promoted", not "no effect".</p></div>

<h2 class="page">5. Test result and error analysis (baseline, seed 1)</h2>
{table(["Measure", "Validation (976 lines)", "Test (2,915 lines)"], [
 ("CER", pct(v001['val_cer']), f"<b>{pct(test['cer'])}</b>"),
 ("95% interval, resampling writers", "3.27% – 5.06%", "5.59% – 7.81%"),
 ("WER", pct(v001['val_wer']), pct(test['wer'])),
 ("Exact lines", pct(v001['val_line_accuracy'], 1), pct(test['line_accuracy'], 1)),
 ("Median writer CER", pct(A1['writer_cer']['median'], 1), pct(T1['writer_cer']['median'], 1)),
 ("Worst writer CER", pct(A1['writer_cer']['max'], 1), pct(T1['writer_cer']['max'], 1))])}
<p>The test set was evaluated once, for this model only. The augmented and 240-epoch models have not been tested.</p>
<div class="keep"><h3>5.1 Most frequent character confusions, test set</h3>{hbar(conf(T1), lambda v: f"{v}")}</div>
<h3>5.2 Error by line length</h3>
{table(["Reference characters", "Validation lines", "Validation CER", "Test lines", "Test CER"], len_rows)}
<h3>5.3 Checks that could change the numbers</h3>
{table(["Question", "Finding"], [
 ("Comparison with published 4.62%", "Reported on a test set after 240 epochs without extra data; split inherited from earlier work. Our tested run used 100 epochs and different line images, so the gap mixes several differences. 240 epochs gained 0.19 points on validation; not measured on test"),
 ("Lines impossible for the model", "2 of 2,915 test lines are too narrow; even if perfect, CER would be 6.58% instead of 6.63%"),
 ("Effect of evaluation batch size", "Validation CER 4.18% for single unpadded lines, 4.04% for padded batches"),
 ("Segmentation-flagged lines", "Validation CER 5.71% on flagged lines, 3.75% on the others"),
 ("Wrong reference labels", "3 of the 6 worst validation lines have wrong labels (model right); 0 of 12 random high-error lines. Labels left unchanged"),
 ("Writer variation", "One test writer has 49% CER. Not investigated, to keep the test set out of diagnosis")])}

<h2>6. Earlier prescription word model (exploratory)</h2>
<p>An ImageNet ConvNeXt-Tiny + BiLSTM + CTC model trained before this study's logging, on the two prescription word sets.</p>
{table(["Subset", "CER", "WER", "Exact words"], [("Validation, all", "16.50%", "40.14%", "–"),
 ("Test, all (1,862)", "33.65%", "66.40%", "35.8%"), ("Test, RxHandBD (1,115)", "49.17%", "–", "6.9%"),
 ("Test, Doctor's BD (747)", "9.59%", "–", "78.8%")])}
<p>Training settings are only partly recorded, the test set had already been inspected, and one data source has near-duplicates. These numbers must not be presented as a reliable accuracy.</p>

<h2>7. Problems met and how they were handled</h2>
{table(["Problem", "Handling"], [
 ("Evaluation at a different image size from training (CER 52% instead of 16.5%)", "Image size is now stored in checkpoints"),
 ("GPU CTC gradients made repeated runs differ", "CTC loss computed on the CPU; repeat runs identical"),
 ("Training runs stopped early five times (killed process, shutdown, two desktop-app updates that closed the terminal, power off)", "Resumed from saved state"),
 ("First augmentation runs started with unchanged settings", "Stopped, set aside as void, relaunched after checking the saved configuration")])}

<h2>8. Limitations</h2>
<ul>
<li>Three seeds per configuration; one seed on the test set. Validation gains of about 0.2 points are near the limit of what this can show.</li>
<li>One reviewer looked at label errors; no agreement measurement and no clinician review.</li>
<li>The literature search was targeted, not systematic. No novelty is claimed.</li>
<li>No prescription page understanding, confidence-based rejection or clinical evaluation has been done yet.</li>
</ul>

<h2>9. Status and next steps</h2>
{table(["Stage", "Work", "State"], [
 ("1", "Literature, datasets, licences", "first pass done"), ("2", "IAM acquisition and exploration", "done"),
 ("3", "Pipeline, tests, baseline", "done"), ("4", "Training, test evaluation, error analysis", "run; target not met"),
 ("5", "Comparative experiments", "in progress (augmentation, schedule and preprocessing done; transformer experiments pending)"),
 ("6", "Prescription data and annotation", "not started"), ("7", "Domain adaptation, lexicon, confidence", "not started"),
 ("8", "Full evaluation and ablations", "not started"), ("9", "Paper", "not started")])}
<p class="cap">Sources: experiment registry, dataset register and result files under research/ in the project repository. Retsinas et al., arXiv:2404.11339. IAM: Marti and Bunke, 2002.</p>
</body></html>"""

OUT.write_text(page, encoding="utf-8")
print(OUT)
