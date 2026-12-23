"""README figures and output files, made from the same model the app uses.

    python tools/make_figures.py

Writes
    reports/predictions.csv     every galaxy: model likelihood, survey result, agreement
    reports/results.json        headline scores
    figures/results.png         out-of-fold ROC curve and likelihoods by survey result
    figures/model_comparison.png    from reports/model_comparison.json (checks/compare_models.py)
    figures/gallery.png         needs GALEX near-UV cutouts, see below

The gallery reads FITS cutouts (300 x 300 px, 1.5 arcsec per pixel, one file per galaxy, for
example NGC_3190.fits) from the folder in GALEX_CUTOUTS. They come from the CDS hips2fits
service and are not stored here. Without that folder the gallery step is skipped.
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent.parent
FIGURES, REPORTS = ROOT / "figures", ROOT / "reports"
os.chdir(ROOT)                     # app.py reads the catalogue from the working folder
sys.path.insert(0, str(ROOT))
import app  # noqa: E402  (fits the model on import)

BG, INK, MUTED, GRID = "#0b0b12", "#1a1a1a", "#6b6b66", "#e6e6e0"
ACCENT, GREY = "#6a4fe0", "#8f8f88"
UV = LinearSegmentedColormap.from_list("uv", ["#000000", "#140a3a", "#3b1f8f", "#7b5cff", "#c9bbff", "#ffffff"])

df = app.df.copy()
df["expected"] = df["agn_likelihood"] >= 0.5
y, p = app.y, df["agn_likelihood"].values
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "text.color": INK, "axes.labelcolor": INK})


def reports():
    REPORTS.mkdir(exist_ok=True)
    out = df[["galaxy_id", "nuclear_type", "galaxy_shape", "log_bh_mass", "log_oiii_lum"]].copy()
    out["model_likelihood"] = df["agn_likelihood"].round(3)
    out["core_found"] = df["core_identified"]
    out["result"] = np.select(
        [df["expected"] & df["core_identified"], df["expected"], df["core_identified"]],
        ["expected and found", "expected, not found", "found, not expected"], "neither")
    out.sort_values("model_likelihood", ascending=False).to_csv(REPORTS / "predictions.csv", index=False, lineterminator="\n")
    res = {
        "galaxies": len(df), "cores_found": int(y.sum()),
        "roc_auc_5fold_x10": {"mean": round(float(app.auc), 3), "sd": round(float(app.auc_sd), 3)},
        "roc_auc_out_of_fold": round(float(roc_auc_score(y, p)), 3),
        "at_50_percent": {k: int(v) for k, v in out["result"].value_counts().items()},
    }
    (REPORTS / "results.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


def results():
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.9), gridspec_kw=dict(width_ratios=[1, 1.45], wspace=0.24))
    fpr, tpr, _ = roc_curve(y, p)
    a.plot([0, 1], [0, 1], color=GREY, lw=1, ls="--")
    a.fill_between(fpr, tpr, color=ACCENT, alpha=0.10, lw=0)
    a.plot(fpr, tpr, color=ACCENT, lw=2.2)
    a.text(0.60, 0.52, "coin flip", color=MUTED, fontsize=10, rotation=40, ha="center", va="center")
    a.text(0.97, 0.06, f"AUC {roc_auc_score(y, p):.2f}", fontsize=19, ha="right")
    a.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="share of core-less galaxies flagged", ylabel="share of radio cores caught")
    a.set_title("ROC curve, every galaxy scored unseen", loc="left", fontsize=12)

    bins = np.linspace(0, 1, 11)
    n_no, _ = np.histogram(p[y == 0], bins)
    n_yes, _ = np.histogram(p[y == 1], bins)
    mid, w = (bins[:-1] + bins[1:]) / 2, 0.041
    b.bar(mid - w / 2 - 0.001, n_no, w, color=GREY, label=f"no core found ({(y == 0).sum()})")
    b.bar(mid + w / 2 + 0.001, n_yes, w, color=ACCENT, label=f"radio core found ({(y == 1).sum()})")
    b.axvline(0.5, color=INK, lw=0.9, ls=":")
    b.set_xticks(bins, [f"{t:.0%}" for t in bins])
    b.set(xlim=(0, 1), xlabel="model likelihood of a radio core", ylabel="galaxies")
    b.yaxis.grid(True, color=GRID, lw=0.8), b.set_axisbelow(True)
    b.legend(frameon=False, loc="upper right")
    b.set_title("What the model said, split by what the survey found", loc="left", fontsize=12)
    fig.savefig(FIGURES / "results.png", dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def comparison():
    f = REPORTS / "model_comparison.json"
    if not f.exists():
        return print("no reports/model_comparison.json: run checks/compare_models.py first")
    scores = json.loads(f.read_text(encoding="utf-8"))["roc_auc"]
    fig, ax = plt.subplots(figsize=(10, 2.9))
    names = list(scores)[::-1]
    for i, name in enumerate(names):
        s, c = scores[name], ACCENT if "(app)" in name else GREY
        ax.plot([s["mean"] - s["sd"], s["mean"] + s["sd"]], [i, i], color=c, lw=6, alpha=0.28, solid_capstyle="round")
        ax.plot(s["mean"], i, "o", ms=11, color=c, mec="white", mew=1.5)
        ax.text(s["mean"], i + 0.24, f"{s['mean']:.2f}", ha="center", fontsize=11)
    ax.axvline(0.5, color=MUTED, lw=1, ls="--")
    ax.text(0.505, -0.55, "coin flip", color=MUTED, fontsize=10)
    ax.set_yticks(range(len(names)), [n.replace("(app)", "(used here)") for n in names])
    ax.set(xlim=(0.48, 0.9), ylim=(-0.7, len(names) - 0.35), xlabel="ROC-AUC, nested cross-validation (bar = 1 standard deviation over 30 splits)")
    ax.tick_params(axis="y", length=0)
    fig.savefig(FIGURES / "model_comparison.png", dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def stretch(path, size):
    from astropy.io import fits
    img = np.nan_to_num(np.squeeze(fits.getdata(path)).astype(float))[::-1]
    c, h = np.array(img.shape) // 2, size // 2
    edge = np.concatenate([img[:20].ravel(), img[-20:].ravel()])
    img = np.clip(img[c[0] - h:c[0] + h, c[1] - h:c[1] + h] - np.median(edge), 0, None)
    img = np.arcsinh(img / (3 * max(np.std(edge[edge < np.percentile(edge, 95)]), 1e-6)))
    return img / np.percentile(img, 99.8)


def gallery(ncol=5):
    folder = Path(os.environ.get("GALEX_CUTOUTS", ""))
    path = {g: folder / f"{g.split()[0]}_{int(g.split()[1]):04d}.fits" if g.split()[1].isdigit() else folder / "none"
            for g in df["galaxy_id"]}
    d = df[df["galaxy_id"].map(lambda g: path[g].is_file())]
    if d.empty:
        return print("GALEX_CUTOUTS not set or empty: gallery skipped")
    print(len(d), "galaxies with a GALEX cutout")
    core = d["core_identified"]
    rows = [("Expected, and found", "#9d86ff", d[d["expected"] & core], False),
            ("Expected, but not found", "#ff8c42", d[d["expected"] & ~core], False),
            ("Found, but not expected", "#ffd166", d[~d["expected"] & core], True),
            ("Not expected, and not found", "#5ec8ff", d[~d["expected"] & ~core], True)]
    fig = plt.figure(figsize=(12, 11.9), facecolor=BG)
    for k, (title, colour, sel, ascending) in enumerate(rows):
        pick = sel.sort_values("agn_likelihood", ascending=ascending).head(ncol)
        top = 0.992 - k * 0.245
        fig.text(0.012, top, title, color=colour, fontsize=16, fontweight="bold", va="top")
        for i, g in enumerate(pick.itertuples()):
            ax = fig.add_axes([0.012 + i * 0.1965, top - 0.219, 0.19, 0.1916])
            ax.imshow(stretch(path[g.galaxy_id], 260), cmap=UV, vmin=0, vmax=1, interpolation="lanczos")
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(True), s.set_color(colour), s.set_linewidth(1.6)
            box = dict(facecolor="black", alpha=0.55, pad=2, lw=0)
            ax.text(0.04, 0.95, g.galaxy_id, transform=ax.transAxes, color="white", fontsize=11, va="top", bbox=box)
            ax.text(0.96, 0.05, f"{g.agn_likelihood:.0%}", transform=ax.transAxes, color="white", fontsize=14,
                    ha="right", bbox=box)
    fig.savefig(FIGURES / "gallery.png", dpi=120, facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    reports()
    results()
    comparison()
    gallery()
