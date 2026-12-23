"""
Fair comparison of the radio-core models used in app.py.

  - Nested cross-validation: model settings are tuned only on the training
    folds, then scored on held-out galaxies.
  - Corrected repeated k-fold t-test (Nadeau & Bengio 2003) for paired
    comparisons on the same splits.
  - Label-shuffling (permutation) test: a model with no leak from the
    radio answer into its inputs must fall to ROC-AUC ~0.5.

Run from the repository root:
    python checks/compare_models.py           # full run, about 10 minutes on a laptop CPU
    python checks/compare_models.py --quick   # fast smoke test

The full run writes reports/model_comparison.json, which tools/make_figures.py plots.
"""
import json
import os
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, permutation_test_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"   # the parallel workers read this
sys.stdout.reconfigure(encoding="utf-8")
QUICK = "--quick" in sys.argv
N_JOBS = 3
ROOT = Path(__file__).resolve().parent.parent

# Same shape grouping as app.py. Text after "_" (e.g. the "_j" jetted marker,
# which is radio information) is dropped on purpose.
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


df = pd.read_csv(ROOT / "lemmings_real_catalog.csv")
y = df["core_identified"].astype(int).values
df["shape"] = df["hubble_type_raw"].map(galaxy_shape)
df["oiii_missing"] = df["log_oiii_lum"].isna().astype(int)

X_two = df[["log_bh_mass", "log_oiii_lum"]]
X_new = pd.concat([
    df[["log_bh_mass", "log_oiii_lum", "oiii_missing"]],
    pd.get_dummies(df["nuclear_type"], prefix="type", drop_first=True).astype(int),
    pd.get_dummies(df["shape"], prefix="shape", drop_first=True).astype(int),
], axis=1)


def rf():
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(n_estimators=150, class_weight="balanced",
                                                random_state=42, n_jobs=1))


def lr():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(class_weight="balanced", max_iter=5000))


RF_GRID = {"randomforestclassifier__max_depth": [3, 4, 6],
           "randomforestclassifier__min_samples_leaf": [1, 5]}
LR_GRID = {"logisticregression__C": [0.01, 0.1, 1, 10]}

configs = {
    "Random forest, mass + [OIII]": (rf, RF_GRID, X_two),
    "Random forest, all optical inputs":      (rf, RF_GRID, X_new),
    "Logistic, mass + [OIII]":                (lr, LR_GRID, X_two),
    "Logistic, all optical inputs (app)":     (lr, LR_GRID, X_new),
}

inner = StratifiedKFold(5, shuffle=True, random_state=1)
outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=1 if QUICK else 6, random_state=7)


def score_split(name, train, test):
    make, grid, X = configs[name]
    search = GridSearchCV(make(), grid, cv=inner, scoring="roc_auc").fit(X.iloc[train], y[train])
    return roc_auc_score(y[test], search.predict_proba(X.iloc[test])[:, 1])


# Every split is independent, so they run side by side. Results do not depend on N_JOBS.
splits = list(outer.split(X_two, y))
flat = Parallel(n_jobs=N_JOBS)(delayed(score_split)(name, tr, te) for name in configs for tr, te in splits)
scores = {name: flat[i * len(splits):(i + 1) * len(splits)] for i, name in enumerate(configs)}

print("Nested cross-validated ROC-AUC")
for name, s in scores.items():
    print(f"  {name:42s} {np.mean(s):.3f} ± {np.std(s):.3f}")


def corrected_ttest(a, b, k=5):
    diff = np.array(a) - np.array(b)
    n = len(diff)
    t = diff.mean() / np.sqrt((1 / n + 1 / (k - 1)) * diff.var(ddof=1))
    return diff.mean(), (diff > 0).mean(), 2 * stats.t.sf(abs(t), n - 1)


base = "Random forest, mass + [OIII]"
print("\nPaired against the baseline (corrected repeated k-fold t-test)")
tests = {}
for name in configs:
    if name != base:
        d, wins, p = corrected_ttest(scores[name], scores[base])
        tests[name] = {"gain": round(d, 3), "better_in": round(wins, 3), "p": round(p, 4)}
        print(f"  {name:42s} {d:+.3f}, better in {wins*100:.0f}% of splits, p = {p:.3f}")

score, perm, p = permutation_test_score(
    lr(), X_new, y, cv=StratifiedKFold(5, shuffle=True, random_state=3),
    scoring="roc_auc", n_permutations=20 if QUICK else 300, random_state=0, n_jobs=N_JOBS)
print(f"\nLabel-shuffling test: real {score:.3f}, shuffled mean {perm.mean():.3f}, p = {p:.4f}")

if not QUICK:
    out = ROOT / "reports" / "model_comparison.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        "outer_splits": len(splits),
        "roc_auc": {k: {"mean": round(float(np.mean(v)), 3), "sd": round(float(np.std(v)), 3)} for k, v in scores.items()},
        "against_baseline": tests,
        "label_shuffling": {"real": round(float(score), 3), "shuffled_mean": round(float(perm.mean()), 3), "p": round(float(p), 4)},
    }, indent=2) + "\n", encoding="utf-8")
    print("written ->", out.relative_to(ROOT))
