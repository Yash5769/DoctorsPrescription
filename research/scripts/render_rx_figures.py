"""Render the prescription paper's figures as standalone PNG (300 dpi) and PDF files from the same .dat data the
LaTeX figures use (paper/ieee_rx/figures). The pipeline figure is a schematic. Output: paper/ieee_rx/figures/rendered/.
    python research/scripts/render_rx_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

FIG = Path(__file__).resolve().parents[2] / "paper/ieee_rx/figures"
OUT = FIG / "rendered"
COL = {"val": "#1f4e9c", "testA": "#b22222", "dbd": "#2e7d32"}
NAME = {"val": "RxHandBD val-A", "testA": "RxHandBD test-A", "dbd": "Doctor's BD test"}
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.grid": True, "grid.color": "#e5e5e5"})


def dat(name):
    lines = (FIG / name).read_text().split("\n")
    head = lines[0].split()
    rows = [l.split() for l in lines[1:] if l.strip()]
    return {h: [r[i] for r in rows] for i, h in enumerate(head)}


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=300)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def curves():
    d = dat("curves_p1.dat")
    it = [int(x) for x in d["iter"]]
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    ax.plot(it, [float(x) for x in d["p1"]], color=COL["val"], lw=1.4, label="Fine-tuned from IAM")
    ax.plot(it, [float(x) for x in d["p1max"]], color=COL["val"], lw=0.6, alpha=0.5)
    ax.plot(it, [float(x) for x in d["p1s"]], color=COL["testA"], lw=1.4, ls="--", label="From scratch")
    ax.plot(it, [float(x) for x in d["p1smax"]], color=COL["testA"], lw=0.6, ls="--", alpha=0.5)
    ax.set(xlabel="Training iteration", ylabel="val-A CER (%)", ylim=(10, 40), xlim=(0, 20000))
    ax.legend(frameon=False)
    save(fig, "fig_curves")


def strata():
    d = dat("strata.dat")
    x = range(len(d["group"]))
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    for off, key, lab, c in ((-0.18, "valcf", "val-A", COL["val"]), (0.18, "testcf", "test-A", COL["testA"])):
        v = [float(y) for y in d[key]]
        bars = ax.bar([i + off for i in x], v, 0.36, color=c, label=lab)
        ax.bar_label(bars, fmt="%.1f", fontsize=6)
    ax.set_xticks(list(x), d["group"])
    ax.set(ylabel="Case-insensitive exact (%)", ylim=(0, 100))
    ax.legend(frameon=False)
    save(fig, "fig_strata")


def trade():
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    for k, m in (("val", "o"), ("testA", "s"), ("dbd", "^")):
        d = dat(f"trade_{k}.dat")
        ax.plot([float(x) for x in d["wrd"]], [float(y) for y in d["exact"]], marker=m, ms=3, color=COL[k], label=NAME[k])
    ax.set(xlabel="Wrong real drug (% of outputs)", ylabel="Exact reads (%)", xlim=(0, 47), ylim=(10, 72))
    ax.legend(frameon=False, loc="lower right")
    save(fig, "fig_trade")


def riskcov():
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    for k in ("val", "testA", "dbd"):
        d = dat(f"riskcov_{k}.dat")
        cov = [int(x) for x in d["cov"]]
        ax.plot(cov, [float(y) for y in d["risk"]], color=COL[k], lw=1.3, label=f"Error, {NAME[k]}")
        ax.plot(cov, [float(y) for y in d["wrd"]], color=COL[k], lw=1.0, ls="--", label=f"WRD, {NAME[k]}")
    ax.set(xlabel="Coverage (accepted words, %)", ylabel="% of accepted words", xlim=(5, 100), ylim=(0, 45))
    ax.legend(frameon=False, fontsize=5.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    save(fig, "fig_riskcov")


def examples():
    meta = json.loads((FIG / "examples.json").read_text())["examples"]
    titles = {"correct": "(a) correct without the lexicon", "lexicon_fixed": "(b) corrected by lexicon decoding",
              "wrong_real_drug": "(c) a different real drug", "case_only": "(d) wrong only in case"}
    fig, axes = plt.subplots(4, 2, figsize=(3.5, 4.2))
    for r, (k, items) in enumerate(meta.items()):
        for c, e in enumerate(items):
            ax = axes[r][c]
            ax.imshow(Image.open(FIG / "examples" / f"{e['id']}.png").convert("L"), cmap="gray")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            ax.set_xlabel(f"{e['reference']}: {e['free']} \u2192 {e['output']}", fontsize=6)
        axes[r][0].set_title(titles[k], fontsize=7, loc="left")
    save(fig, "fig_examples")


def pipeline():
    steps = ["IAM lines\n6,482 (train)", "HTR-VT, 3 seeds\ntrained on IAM", "Fine-tune each seed\non 4,017 RxHandBD",
             "Sequence-level\nensemble", "Lexicon decoding\nwith margin \u03b4", "Per-char. likelihood\n+ Platt; abstain"]
    fig, ax = plt.subplots(figsize=(7.2, 1.6))
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 2)
    ax.axis("off")
    for i, t in enumerate(steps):
        ax.add_patch(FancyBboxPatch((i + 0.06, 1.05), 0.86, 0.75, boxstyle="round,pad=0.02", fc="#f2f2f2", ec="k", lw=0.6))
        ax.text(i + 0.49, 1.42, t, ha="center", va="center", fontsize=6.5)
        if i < 5:
            ax.annotate("", (i + 1.06, 1.42), (i + 0.92, 1.42), arrowprops=dict(arrowstyle="-|>", lw=0.7))
    for x, t in ((2, "Grey, ink crop,\nwidth \u00d71.5, height 64"), (4, "Drug list\n(15,101 names)\n+ training labels")):
        ax.add_patch(FancyBboxPatch((x + 0.06, 0.1), 0.86, 0.6, boxstyle="round,pad=0.02", fc="#f2f2f2", ec="k", lw=0.6))
        ax.text(x + 0.49, 0.4, t, ha="center", va="center", fontsize=6)
        ax.annotate("", (x + 0.49, 1.05), (x + 0.49, 0.72), arrowprops=dict(arrowstyle="-|>", lw=0.7))
    save(fig, "fig_pipe")


if __name__ == "__main__":
    for f in (curves, strata, trade, riskcov, examples, pipeline):
        f()
    print(sorted(p.name for p in OUT.iterdir()))
