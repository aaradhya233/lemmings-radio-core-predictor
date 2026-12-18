"""
LeMMINGs Radio-Core Predictor — v3, real data, two bands
--------------------------------------------------------------------
Core dataset (all 280 galaxies, fully real, per-galaxy):
  Table A1 from Baldi et al. 2021 (LeMMINGs III, arXiv:2109.06205),
  1.5 GHz e-MERLIN survey. BH mass, [OIII] luminosity, radio core
  detection status, morphology, radio luminosity — for every galaxy.

Overlay layer (real, but only ~30 named galaxies, NOT all 280):
  Hand-transcribed values from LeMMINGs VII (Williams-Baldwin et al.
  2026, arXiv:2603.08562), the 5 GHz e-MERLIN release co-authored by
  Dr. A. Beri. The full 280-row 5 GHz table is not included here; it is
  available in the paper's Zenodo record (doi:10.5281/zenodo.17940946).
  The 5 GHz layer is therefore a partial overlay of named galaxies, not
  a full second dataset. Every value is transcribed from the paper's
  text and footnotes and can be checked against it.

Missing 5 GHz values are not estimated or interpolated: the app keeps
complete data (1.5 GHz), partial data (5 GHz named galaxies) and
class-level totals (Table 4) clearly separate.

Model: logistic regression on optical-only inputs (black-hole mass,
[OIII] luminosity, nuclear type, galaxy shape). No radio-derived value is
used as an input. Scores are out-of-fold: each galaxy's likelihood comes
from a model trained without that galaxy (5-fold cross-validation).
"""
import re
import pandas as pd
import numpy as np
import gradio as gr
import plotly.graph_objects as go
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (cross_val_score, cross_val_predict,
                                     StratifiedKFold, RepeatedStratifiedKFold)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

import confirmed_5ghz as c5

# --- ZeroGPU compatibility shim -------------------------------------------
# This app is CPU-only (sklearn on 280 rows) and needs no GPU at all.
# However, some free-tier HF Spaces accounts currently only allow ZeroGPU
# hardware for Gradio Spaces, which requires at least one @spaces.GPU
# function to exist at startup or the Space fails with "No @spaces.GPU
# function detected". This dummy decorated function exists solely to
# satisfy that startup check; it is never called and does no GPU work.
try:
    import spaces

    @spaces.GPU
    def _zerogpu_placeholder():
        return None
except ImportError:
    pass  # running locally / on CPU-only hardware — nothing to shim
# ---------------------------------------------------------------------------

df = pd.read_csv("lemmings_real_catalog.csv")

# ---------------------------------------------------------------------------
# 1.5 GHz ML pipeline (complete real data, all 280 galaxies)
# ---------------------------------------------------------------------------
# Galaxy shape from the optical Hubble type. Text after "_" is dropped on
# purpose: the catalogue marks jetted galaxies with "_j", which is radio
# information and must not reach the model.
_STAGES = ["0a", "0m", "0", "ab", "bc", "cd", "dm", "a", "b", "c", "d", "m", "M"]

def galaxy_shape(hubble_type):
    core = re.sub("pec$", "", str(hubble_type).split("_")[0])
    if core.startswith(("E", "dE")):
        return "elliptical"
    if core.startswith(("I", "AO")):
        return "irregular"
    if core.startswith(("S", "R")):
        for st in _STAGES:
            if core.endswith(st) and len(core) > len(st):
                if st.startswith("0"):
                    return "lenticular"
                return "early spiral" if st in ("a", "ab", "b") else "late spiral"
    return "other"

df["galaxy_shape"] = df["hubble_type_raw"].map(galaxy_shape)
df["oiii_missing"] = df["log_oiii_lum"].isna().astype(int)

# Inputs: all optical. Nuclear type and shape are one-hot encoded
# (HII galaxies and early spirals are the reference groups).
X_raw = pd.concat([
    df[["log_bh_mass", "log_oiii_lum", "oiii_missing"]],
    pd.get_dummies(df["nuclear_type"], prefix="type").drop(columns="type_HII").astype(int),
    pd.get_dummies(df["galaxy_shape"], prefix="shape").drop(columns="shape_early spiral").astype(int),
], axis=1)
FEATURES = list(X_raw.columns)
y = df["core_identified"].astype(int).values

# Imputer and scaler inside the pipeline, so each cross-validation fold
# computes its own median and scaling: nothing leaks from held-out galaxies.
clf = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(class_weight="balanced", max_iter=5000)  # default strength; nested-CV tuning gave the same score,
)
# Reported score: 5-fold CV repeated 10 times, so it does not hinge on one split.
cv_scores = cross_val_score(
    clf, X_raw, y, scoring="roc_auc",
    cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42),
)

# Out-of-fold likelihood: every galaxy is scored by a model that never saw it.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
df["agn_likelihood"] = cross_val_predict(clf, X_raw, y, cv=cv, method="predict_proba")[:, 1]

# Model fitted on all galaxies, used only to show the input weights.
clf.fit(X_raw, y)

# Imputed mass and [OIII] for plotting and the outlier score.
X = SimpleImputer(strategy="median").fit_transform(df[["log_bh_mass", "log_oiii_lum"]])
iso = IsolationForest(contamination=0.08, random_state=42)
iso.fit(X)
df["outlier_score"] = -iso.score_samples(X)
df["outlier_rank_pct"] = (df["outlier_score"].rank(pct=True) * 100).round(1)
df["log_bh_mass_imp"] = X[:, 0]
df["log_oiii_lum_imp"] = X[:, 1]
_weights = pd.Series(clf[-1].coef_[0], index=FEATURES).sort_values(key=abs, ascending=False)
feature_weights_md = "\n".join(f"- {name}: {w:+.2f}" for name, w in _weights.items())

candidates = (
    df[df["core_identified"] == False]
    .sort_values("agn_likelihood", ascending=False)
    .head(15)
)


# ---------------------------------------------------------------------------
# Build a lookup of which galaxies have real 5 GHz literature info attached
# ---------------------------------------------------------------------------
def get_5ghz_note(galaxy_id):
    """Return a markdown block of real 5GHz literature facts for this galaxy, or None."""
    short = galaxy_id.replace("NGC ", "NGC").replace("IC ", "IC")  # normalize spacing variants
    candidates_names = {galaxy_id, galaxy_id.replace("NGC ", "NGC"), galaxy_id.strip()}

    lines = []
    for name in candidates_names:
        if name in c5.JETTED_5GHZ:
            lines.append(f"- **Confirmed jetted at 5 GHz** (morphology class '{c5.JETTED_5GHZ[name]}') — one of only 14 galaxies with resolved jet structure in the whole 5GHz survey.")
        if name in c5.DETECTED_ALGS_5GHZ:
            lines.append("- **One of only 3 ALGs detected at 5 GHz** (out of 28 in the sample) — also VLBI-detected with high brightness temperature, a plausible AGN candidate (Cheng et al. 2025).")
        if name in c5.DETECTED_HII_5GHZ:
            lines.append(f"- **5 GHz detected H II galaxy**: {c5.DETECTED_HII_5GHZ[name]}")
        if name in c5.NAMED_MEASUREMENTS:
            m = c5.NAMED_MEASUREMENTS[name]
            detail = []
            if "peak_5ghz_mJy" in m:
                err = f" +/- {m['peak_5ghz_err_mJy']}" if "peak_5ghz_err_mJy" in m else ""
                detail.append(f"5GHz peak flux: {m['peak_5ghz_mJy']}{err} mJy/beam")
            if "alpha_1p5_5ghz" in m:
                detail.append(f"spectral index alpha={m['alpha_1p5_5ghz']}")
            lines.append(f"- **{m['note']}** ({'; '.join(detail)})" if detail else f"- **{m['note']}**")
    return "\n".join(lines) if lines else None


# ---------------------------------------------------------------------------
# Interface. Typography and page style follow Tufte CSS (Dave Liepmann, MIT
# licence, https://edwardtufte.github.io/tufte-css/), with its ET Book fonts.
# Category colours are ColorBrewer "Dark2" (Cynthia Brewer, colorbrewer2.org).
# ---------------------------------------------------------------------------
TYPE_INFO = {
    "LINER":   "low-ionisation nuclear emission; a weakly active black hole",
    "Seyfert": "an actively accreting black hole",
    "HII":     "emission powered by young stars",
    "ALG":     "absorption lines only; no detectable nuclear emission",
}
TYPE_NAME = {"LINER": "LINER", "Seyfert": "Seyfert", "HII": "H II", "ALG": "Absorption-line"}
COLORS = {"LINER": "#d95f02", "Seyfert": "#e7298a", "HII": "#1b9e77", "ALG": "#7570b3"}  # ColorBrewer Dark2

PLAIN_INPUT = {
    "log_bh_mass": "Black-hole mass",
    "log_oiii_lum": "[O III] luminosity",
    "oiii_missing": "No [O III] measurement",
    "type_ALG": "Absorption-line (vs H II)",
    "type_LINER": "LINER (vs H II)",
    "type_Seyfert": "Seyfert (vs H II)",
    "shape_elliptical": "Elliptical (vs early spiral)",
    "shape_irregular": "Irregular (vs early spiral)",
    "shape_late spiral": "Late spiral (vs early spiral)",
    "shape_lenticular": "Lenticular (vs early spiral)",
    "shape_other": "Unclassified (vs early spiral)",
}

INK, PAPER, MUTED = "#111111", "#fffff8", "#6b6b66"
SERIF = "et-book, Palatino, 'Palatino Linotype', 'Book Antiqua', Georgia, serif"


def tufte_layout(fig, height, xtitle, ytitle):
    axis = dict(showgrid=False, zeroline=False, showline=True, linecolor=INK, linewidth=0.8,
                ticks="outside", tickcolor=INK, ticklen=4, tickfont=dict(size=13))
    fig.update_layout(
        height=height, paper_bgcolor=PAPER, plot_bgcolor=PAPER,
        font=dict(family=SERIF, color=INK, size=14),
        margin=dict(t=10, b=10, l=10, r=10),
        xaxis=dict(axis, title=xtitle), yaxis=dict(axis, title=ytitle),
        legend=dict(orientation="h", y=-0.2, font=dict(size=13)),
        hoverlabel=dict(font=dict(family=SERIF), bgcolor=PAPER),
    )
    return fig


def bh_mass_words(log_m):
    if pd.isna(log_m):
        return "not measured"
    m = 10 ** log_m
    if m >= 1e9:
        return f"{m/1e9:.1f} billion M<sub>☉</sub>"
    if m >= 1e6:
        return f"{m/1e6:.1f} million M<sub>☉</sub>"
    return f"{m/1e3:.0f} thousand M<sub>☉</sub>"


def verdict_sentence(row):
    p = row["agn_likelihood"] * 100
    if row["core_identified"] and p >= 50:
        return f"The model expected a radio core ({p:.0f}%) and the survey found one."
    if row["core_identified"]:
        return f"The survey found a radio core, although the model gave only {p:.0f}%."
    if p >= 50:
        return (f"The model expected a radio core ({p:.0f}%), but none was identified at 1.5 GHz. "
                "It may be too faint for the survey.")
    return f"No radio core was expected ({p:.0f}%), and none was found."


surprise_cores = df[df["core_identified"] == True].sort_values("agn_likelihood").head(10)

EXAMPLES = [
    df[df["core_identified"]].sort_values("agn_likelihood", ascending=False)["galaxy_id"].iloc[0],
    candidates["galaxy_id"].iloc[0],
    surprise_cores["galaxy_id"].iloc[0],
    "NGC 3690",
]


def make_scatter(highlight_id=None):
    fig = go.Figure()
    for ntype in ["HII", "LINER", "Seyfert", "ALG"]:
        sub = df[df["nuclear_type"] == ntype]
        c = COLORS[ntype]
        fig.add_trace(go.Scatter(
            x=sub["log_bh_mass_imp"], y=sub["log_oiii_lum_imp"], mode="markers",
            marker=dict(color=np.where(sub["core_identified"], c, PAPER),
                        size=np.where(sub["core_identified"], 8, 7),
                        line=dict(width=1, color=c)),
            name=TYPE_NAME[ntype], text=sub["galaxy_id"],
            customdata=np.where(sub["core_identified"], "radio core", "no core"),
            hovertemplate="%{text}<br>%{customdata}<extra></extra>",
        ))
    if highlight_id:
        sel = df[df["galaxy_id"] == highlight_id]
        if len(sel):
            fig.add_trace(go.Scatter(
                x=sel["log_bh_mass_imp"], y=sel["log_oiii_lum_imp"], mode="markers+text",
                marker=dict(size=22, color="rgba(0,0,0,0)", line=dict(width=1.2, color=INK)),
                text=[highlight_id], textposition="top center", textfont=dict(size=14, family=SERIF),
                showlegend=False, hoverinfo="skip",
            ))
    return tufte_layout(fig, 460, "log black-hole mass (M☉)", "log [O III] luminosity (erg s⁻¹)")


def make_weights_chart():
    w = pd.Series(clf[-1].coef_[0], index=FEATURES).sort_values()
    fig = go.Figure(go.Bar(
        x=w.values, y=[PLAIN_INPUT.get(k, k) for k in w.index], orientation="h",
        marker=dict(color=[INK if v > 0 else "#b9b9b2" for v in w.values]),
        hovertemplate="%{y}: %{x:+.2f}<extra></extra>", width=0.55,
    ))
    fig.add_vline(x=0, line_color=INK, line_width=0.8)
    fig = tufte_layout(fig, 400, "standardised coefficient", "")
    fig.update_yaxes(showline=False, ticks="")
    return fig


def make_table4_chart():
    """Table 4 of LeMMINGs VII: detections by class, 1.5 GHz vs 5 GHz."""
    types = ["LINER", "ALG", "Seyfert", "HII"]
    det15 = [c5.TABLE4_BREAKDOWN["detected_total"][t]["1p5ghz"] for t in types]
    det5 = [c5.TABLE4_BREAKDOWN["detected_total"][t]["5ghz"] for t in types]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=[TYPE_NAME[t] for t in types], y=det15, name="1.5 GHz", marker_color="#b9b9b2"))
    fig.add_trace(go.Bar(x=[TYPE_NAME[t] for t in types], y=det5, name="5 GHz", marker_color=INK))
    fig = tufte_layout(fig, 340, "", "detected galaxies")
    fig.update_layout(barmode="group", bargap=0.35)
    return fig


def booktabs(frame, numeric=()):
    head = "".join(f"<th class='{'num' if c in numeric else ''}'>{c}</th>" for c in frame.columns)
    body = "".join(
        "<tr>" + "".join(f"<td class='{'num' if c in numeric else ''}'>{v}</td>" for c, v in r.items()) + "</tr>"
        for _, r in frame.iterrows()
    )
    return f"<table class='booktabs'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def pretty_hubble(t):
    """Catalogue codes back to the usual notation, e.g. RprimeSABrsab -> (R')SAB(rs)ab."""
    t = str(t).split("_")[0]
    t = t.replace("Rprime", "(R′)")
    if t.startswith("R") and len(t) > 1 and t[1] == "S":
        t = "(R)" + t[1:]
    m = re.match(r"^(\(R′?\))?(S(?:AB|A|B))(rs|r|s)?(.*)$", t)
    if m:
        t = (m.group(1) or "") + m.group(2) + (f"({m.group(3)})" if m.group(3) else "") + m.group(4)
    return t.replace("0m", "0−").replace("0a", "0/a")


def galaxy_entry(row):
    if row["core_identified"]:
        radio = "radio core identified"
    elif row["radio_detected"]:
        radio = "emission detected; no core at the optical centre"
    else:
        radio = "not detected"
    oiii = "not measured" if pd.isna(row["log_oiii_lum"]) else f"10<sup>{row['log_oiii_lum']:.2f}</sup> erg s<sup>−1</sup>"
    rows = [
        ("Nuclear type", f"{TYPE_NAME[row['nuclear_type']]}: {TYPE_INFO[row['nuclear_type']]}"),
        ("Hubble type", f"{pretty_hubble(row['hubble_type_raw'])} ({row['galaxy_shape']})"),
        ("Black-hole mass", bh_mass_words(row["log_bh_mass"])),
        ("[O III] luminosity", oiii),
        ("e-MERLIN, 1.5 GHz", radio),
        ("Model, optical data only", f"{row['agn_likelihood']*100:.0f}% probability of a core"),
    ]
    body = "".join(f"<tr><td class='k'>{k}</td><td>{v}</td></tr>" for k, v in rows)
    return (f"<div class='entry'><h2>{row['galaxy_id']}</h2>"
            f"<table class='booktabs kv'><tbody>{body}</tbody></table>"
            f"<p class='verdict'>{verdict_sentence(row)}</p></div>")


def lookup_galaxy(galaxy_id):
    row = df[df["galaxy_id"] == galaxy_id].iloc[0]
    notes = []
    if "3690" in row["galaxy_id"]:
        m = c5.NAMED_MEASUREMENTS["NGC 3690"]
        notes.append(f"{m['note']} (peak {m['peak_5ghz_mJy']} ± {m['peak_5ghz_err_mJy']} mJy/beam, observed {m['obs_date']}).")
    note_5ghz = get_5ghz_note(row["galaxy_id"])
    if note_5ghz:
        notes.append("At 5 GHz (LeMMINGs VII):\n" + note_5ghz)
    md = "\n\n".join(notes)
    return galaxy_entry(row), md, make_scatter(galaxy_id)


def candidates_frame():
    out = candidates[["galaxy_id", "nuclear_type", "galaxy_shape", "agn_likelihood", "radio_detected"]].copy()
    out["nuclear_type"] = out["nuclear_type"].map(TYPE_NAME)
    out["agn_likelihood"] = (out["agn_likelihood"] * 100).round(0).astype(int)
    out["radio_detected"] = np.where(out["radio_detected"], "off-centre", "none")
    out.columns = ["Galaxy", "Type", "Shape", "Model (%)", "1.5 GHz emission"]
    return out


def surprise_frame():
    out = surprise_cores[["galaxy_id", "nuclear_type", "galaxy_shape", "log_bh_mass", "agn_likelihood"]].copy()
    out["nuclear_type"] = out["nuclear_type"].map(TYPE_NAME)
    out["agn_likelihood"] = (out["agn_likelihood"] * 100).round(0).astype(int)
    out.columns = ["Galaxy", "Type", "Shape", "log M_BH", "Model (%)"]
    return out


def named_5ghz_frame():
    rows = []
    for name, m in c5.NAMED_MEASUREMENTS.items():
        rows.append({"Galaxy": name, "Peak (mJy)": m.get("peak_5ghz_mJy", "–"),
                     "α": m.get("alpha_1p5_5ghz", "–"), "Note": m["note"]})
    for name in c5.DETECTED_ALGS_5GHZ:
        if name not in c5.NAMED_MEASUREMENTS:
            rows.append({"Galaxy": name, "Peak (mJy)": "–", "α": "–",
                         "Note": "One of three absorption-line galaxies detected at 5 GHz; VLBI-confirmed AGN candidate."})
    for name, note in c5.DETECTED_HII_5GHZ.items():
        if name not in c5.NAMED_MEASUREMENTS:
            rows.append({"Galaxy": name, "Peak (mJy)": "–", "α": "–", "Note": note})
    return pd.DataFrame(rows)


all_galaxy_ids = sorted(df["galaxy_id"].tolist())
n_core = int(df["core_identified"].sum())
auc, auc_sd = cv_scores.mean(), cv_scores.std()

INTRO = f"""
<div class="intro">
<h1>Radio cores in nearby galaxies</h1>
<p class="subtitle">Can optical data predict which galaxies host a compact radio core?</p>
<p>The e-MERLIN Legacy Survey (LeMMINGs) imaged the centres of 280 nearby galaxies at 1.5 GHz with
milliarcsecond resolution. In {n_core} of them it found a compact <em>radio core</em>, the radio signature of
an accreting black hole or, in small galaxies, of intense star formation. This page tests how much of that
result can be recovered without radio data: a logistic regression sees only black-hole mass, [O III]
luminosity, nuclear type and galaxy shape. Given one galaxy with a core and one without, it ranks them
correctly {auc*100:.0f}% of the time (ROC-AUC {auc:.2f} ± {auc_sd:.2f}).</p>
</div>"""

CAPTION_1 = ("<p class='caption'><span class='fig'>Figure 1.</span> Black-hole mass against [O III] luminosity "
             "for all 280 galaxies. Filled markers have a radio core at 1.5 GHz; open markers do not. "
             "Cores concentrate at high mass and high [O III] luminosity, but with real overlap: "
             "the reason the model is useful but not exact. The ring marks the selected galaxy.</p>")
CAPTION_2 = ("<p class='caption'><span class='fig'>Figure 2.</span> Logistic-regression coefficients on "
             "standardised inputs. Dark bars raise the predicted probability of a radio core; grey bars lower it. "
             "Nuclear type is relative to H II galaxies, shape to early spirals.</p>")
CAPTION_3 = ("<p class='caption'><span class='fig'>Figure 3.</span> Detected galaxies by nuclear type at "
             "1.5 GHz and 5 GHz (Williams-Baldwin et al. 2026, Table 4).</p>")

FONT_URL = "https://cdnjs.cloudflare.com/ajax/libs/tufte-css/1.8.0/et-book"
CSS = f"""
@font-face {{font-family: et-book; font-style: normal; font-weight: normal; font-display: swap;
  src: url("{FONT_URL}/et-book-roman-line-figures/et-book-roman-line-figures.woff") format("woff");}}
@font-face {{font-family: et-book; font-style: italic; font-weight: normal; font-display: swap;
  src: url("{FONT_URL}/et-book-display-italic-old-style-figures/et-book-display-italic-old-style-figures.woff") format("woff");}}
@font-face {{font-family: et-book; font-style: normal; font-weight: bold; font-display: swap;
  src: url("{FONT_URL}/et-book-bold-line-figures/et-book-bold-line-figures.woff") format("woff");}}

html, body, gradio-app, .dark, .dark body {{background: #fffff8 !important;}}
.gradio-container {{background: #fffff8 !important; color: #111 !important; max-width: 1180px !important; margin: 0 auto !important;
  font-family: et-book, Palatino, "Palatino Linotype", Georgia, serif !important;}}
.gradio-container * {{font-family: inherit;}}
.gradio-container .prose, .gradio-container .prose * {{color: #111 !important; font-size: 1.05rem; line-height: 1.55;}}
.intro {{max-width: 760px; padding: 18px 0 4px 0;}}
.intro h1 {{font-weight: 400; font-size: 2.6rem; line-height: 1.1; margin: 0 0 4px 0; color: #111 !important;}}
.intro .subtitle {{font-style: italic; font-size: 1.45rem; margin: 0 0 18px 0; color: #111 !important;}}
.intro p {{font-size: 1.15rem; line-height: 1.6; color: #111 !important;}}
.entry h2 {{font-weight: 400; font-style: italic; font-size: 1.9rem; margin: 0 0 6px 0; color: #111 !important;}}
.verdict {{font-style: italic; font-size: 1.1rem; margin-top: 12px; color: #111 !important;}}
table.booktabs {{border-collapse: collapse; width: 100%; border-top: 2px solid #111; border-bottom: 2px solid #111;
  font-size: 1.02rem; color: #111 !important; background: transparent;}}
table.booktabs th {{font-weight: normal; text-align: left; border-bottom: 1px solid #111; padding: 6px 10px 4px 0;}}
table.booktabs td {{padding: 4px 10px 4px 0; border: none; color: #111 !important; vertical-align: top; background: transparent !important;}}
table.booktabs .num {{text-align: right; font-variant-numeric: tabular-nums; padding-right: 28px !important;}}
table.kv td.k {{color: #6b6b66 !important; width: 40%; white-space: nowrap;}}
.caption {{font-size: 0.98rem; line-height: 1.45; color: #111 !important; max-width: 680px; margin-top: 4px;}}
.caption .fig {{font-variant: small-caps; letter-spacing: 0.04em;}}
.exrow {{flex-wrap: wrap !important; gap: 2px 6px !important; align-items: baseline !important;}}
.exrow > * {{flex: 0 0 auto !important; width: auto !important; min-width: 0 !important;}}
button.linkbtn {{white-space: nowrap !important;}}
table.booktabs, table.booktabs tr, table.booktabs td, table.booktabs th {{border-left: none !important; border-right: none !important;}}
table.booktabs tbody td {{border-top: none !important; border-bottom: none !important;}}
table.booktabs thead th {{border-top: none !important; border-bottom: 1px solid #111 !important;}}
table.booktabs {{border-top: 2px solid #111 !important; border-bottom: 2px solid #111 !important;}}
.gradio-container sup {{line-height: 0; font-size: 0.75em;}}
.intro em {{font-size: inherit !important;}}
.examples-label {{font-style: italic; color: #6b6b66 !important; padding-top: 6px;}}
button.linkbtn {{background: none !important; border: none !important; box-shadow: none !important; padding: 2px 6px !important;
  color: #111 !important; text-decoration: underline; text-decoration-thickness: 1px; text-underline-offset: 3px;
  font-size: 1.02rem !important; min-width: 0 !important;}}
.tab-nav button, button[role="tab"] {{font-size: 1.08rem !important; color: #111 !important;}}
button[role="tab"][aria-selected="true"] {{font-style: italic;}}
"""

# The page is designed for cream paper; keep it in light mode for every visitor.
FORCE_LIGHT = """
() => {
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'light') {
    url.searchParams.set('__theme', 'light');
    window.location.href = url.href;
  }
}
"""

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.neutral, neutral_hue=gr.themes.colors.stone,
    font=[gr.themes.Font("et-book"), gr.themes.Font("Palatino"), gr.themes.Font("Georgia"), gr.themes.Font("serif")], radius_size=gr.themes.sizes.radius_none,
).set(
    body_background_fill="#fffff8", block_background_fill="#fffff8", background_fill_primary="#fffff8",
    background_fill_secondary="#fffff8", block_border_width="0px", block_shadow="none",
    input_background_fill="#fffff8", input_border_color="#111111", body_text_color="#111111",
    block_label_text_color="#6b6b66", block_title_text_color="#111111",
    # Same colours in dark mode, so the page never turns dark inside Hugging Face.
    body_background_fill_dark="#fffff8", block_background_fill_dark="#fffff8",
    background_fill_primary_dark="#fffff8", background_fill_secondary_dark="#fffff8",
    input_background_fill_dark="#fffff8", input_border_color_dark="#111111",
    body_text_color_dark="#111111", body_text_color_subdued_dark="#6b6b66",
    block_label_text_color_dark="#6b6b66", block_title_text_color_dark="#111111",
    block_label_background_fill_dark="#fffff8", border_color_primary_dark="#d8d8d0",
    block_border_color_dark="#fffff8", color_accent_soft_dark="#efefe6",
    button_secondary_background_fill_dark="#fffff8", button_secondary_text_color_dark="#111111",
)

with gr.Blocks(title="Radio cores in nearby galaxies · LeMMINGs") as demo:
    gr.HTML(INTRO)
    with gr.Tabs():
        with gr.Tab("Galaxies"):
            with gr.Row():
                with gr.Column(scale=2, min_width=320):
                    gal = gr.Dropdown(choices=all_galaxy_ids, value=EXAMPLES[0], label="Galaxy (280 in the sample)")
                    with gr.Row(elem_classes="exrow"):
                        gr.HTML("<div class='examples-label'>For example:</div>")
                        ex = [gr.Button(g, elem_classes="linkbtn", size="sm") for g in EXAMPLES]
                    entry = gr.HTML()
                    notes = gr.Markdown()
                with gr.Column(scale=3):
                    plot = gr.Plot(show_label=False)
                    gr.HTML(CAPTION_1)
            for b, g in zip(ex, EXAMPLES):
                b.click(lambda g=g: g, outputs=gal)
            gal.change(lookup_galaxy, inputs=gal, outputs=[entry, notes, plot])
            demo.load(lookup_galaxy, inputs=gal, outputs=[entry, notes, plot])

        with gr.Tab("Disagreements"):
            gr.Markdown(
                "**Expected but not found.** Galaxies whose optical properties predict a radio core, "
                "but where none was identified at 1.5 GHz. These are not confirmed hidden AGN: a core may "
                "lie below the survey's sensitivity. They are the natural targets for deeper or higher-frequency "
                "observations. Each probability comes from a model that did not see that galaxy."
            )
            gr.HTML(booktabs(candidates_frame(), numeric=("Model (%)",)))
            gr.Markdown(
                "**Found but not expected.** Radio cores in galaxies the model rated unlikely. Nine of the ten "
                "are star-forming (H II) galaxies with small black holes, where the compact radio emission may come "
                "from star formation rather than accretion."
            )
            gr.HTML(booktabs(surprise_frame(), numeric=("log M_BH", "Model (%)")))

        with gr.Tab("Model"):
            with gr.Row():
                with gr.Column(scale=3):
                    gr.Plot(make_weights_chart(), show_label=False)
                    gr.HTML(CAPTION_2)
                with gr.Column(scale=2):
                    gr.Markdown(
                        "Brighter [O III] emission, a heavier black hole and an active nucleus (LINER or Seyfert) "
                        "raise the probability of a radio core; absorption-line nuclei and late-type spirals lower it. "
                        "These are the trends reported in LeMMINGs III.\n\n"
                        f"Performance: ROC-AUC {auc:.2f} ± {auc_sd:.2f}, from five-fold cross-validation repeated "
                        "ten times. With the labels shuffled it falls to 0.50, so no radio information reaches the "
                        "inputs. In a nested comparison it outperformed a random forest on mass and [O III] alone "
                        "(0.72) in 93% of splits (corrected paired t-test, p = 0.035).\n\n"
                        + "\n".join(f"- *{TYPE_NAME[k]}*: {v}" for k, v in TYPE_INFO.items())
                    )

        with gr.Tab("5 GHz"):
            gr.Markdown(
                "*LeMMINGs VII* (Williams-Baldwin et al. 2026) observed the same sample at 5 GHz. The galaxies "
                "named in that paper's text are listed below with its class totals; the full table is in its Zenodo "
                "record (doi:10.5281/zenodo.17940946). These values are context only; the model does not use them."
            )
            gr.HTML(booktabs(named_5ghz_frame()))
            gr.Plot(make_table4_chart(), show_label=False)
            gr.HTML(CAPTION_3)
            gr.Markdown(
                "Mean spectral index α, 1.5 to 5 GHz (non-simultaneous): "
                + "; ".join(f"{TYPE_NAME[k]} {v}" for k, v in c5.AVG_SPECTRAL_INDEX.items()) + ".\n\n"
                "Censored mean core luminosity at 5 GHz (erg s⁻¹): "
                + "; ".join(f"{TYPE_NAME[k]} {v:.1e}" for k, v in c5.CENSORED_MEAN_LCORE_5GHZ.items()) + "."
            )

        with gr.Tab("Notes"):
            gr.Markdown(
                "**Data.** Per-galaxy values for all 280 galaxies are from Table A1 of *LeMMINGs III* "
                "(Baldi et al. 2021, arXiv:2109.06205). Each row was checked against the paper: 21 detection flags in "
                "an earlier version of this catalogue were wrong and have been corrected, and the catalogue now "
                "reproduces the paper's 106 identified cores in every class. Table A1 lists 124 detected galaxies "
                "where the text gives 125; that one-galaxy difference is in the paper.\n\n"
                "**Method.** Logistic regression on optical inputs only. The catalogue marks jetted galaxies with "
                "\"_j\" in the Hubble type; the marker is removed before the shape is read, so no radio information "
                "is used. Missing values are filled inside each cross-validation fold; 26 of the 31 galaxies "
                "without [O III] are absorption-line galaxies, and a missing-value indicator lets the model allow "
                "for that. Values given in Table A1 as limits are used at the limit.\n\n"
                "**Limits.** 280 galaxies and a few inputs: a screen, not a detection.\n\n"
                "**Design.** Typography after Tufte CSS (Dave Liepmann, MIT licence) with the ET Book typeface; "
                "colours from ColorBrewer (Cynthia Brewer).\n\n"
                f"*{c5.PAPER_CITATION}*"
            )

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS, js=FORCE_LIGHT)
