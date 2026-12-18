"""
Confirmed real 5 GHz (LeMMINGs VII, Williams-Baldwin et al. 2026, MNRAS stag532,
arXiv:2603.08562 -- A. Beri is a co-author) per-galaxy values.

Data note:
The full 280-row 5 GHz table (Tables 2/3 of the paper) is in the online
supplementary material / Zenodo record (doi:10.5281/zenodo.17940946) and is not
included here. Everything below is transcribed by hand from values printed in
the paper's text, footnotes and the first rows of its tables. Nothing is
estimated or interpolated, and every value can be checked against the paper.

This is a real but INCOMPLETE per-galaxy set (~30 named galaxies out of 280).
"""

# 14 real "jetted" (B/C morphology) galaxies at 5 GHz -- footnote 7
JETTED_5GHZ = {
    "NGC 1167": "B", "NGC 2273": "B", "NGC 2639": "B", "NGC 2683": "B",
    "NGC 2655": "C", "NGC 2841": "B", "NGC 3348": "B", "NGC 3504": "C",
    "NGC 3516": "B", "NGC 4036": "B", "NGC 4151": "C", "NGC 4589": "C",
    "NGC 4736": "B", "NGC 6703": "B",
}

# Real named 5 GHz detected ALGs (3 total in whole 280-galaxy sample)
DETECTED_ALGS_5GHZ = ["NGC 507", "NGC 2300", "NGC 3348"]

# Real named 5 GHz detected HII galaxies with follow-up VLBI diagnosis
DETECTED_HII_5GHZ = {
    "NGC 2782": "Ring-like complex (E) morphology; VLBI T_B up to 1e6K; possibly starburst-driven outflow (Jogee et al. 1998), not clear-cut AGN.",
    "NGC 3245": "High brightness-temp core (T_B>1e6K); probable LLAGN (Liuzzo et al. 2009).",
    "NGC 3504": "Triple (C) morphology; may host weak LINER nucleus (Alonso-Herrero et al. 2000); probable LLAGN.",
    "NGC 3665": "Radio-loud; classified Fanaroff-Riley type-1 radio galaxy (3 kpc-scale VLA jets, Parma et al. 1986).",
}

# Named single-galaxy real measurements pulled directly from running text
NAMED_MEASUREMENTS = {
    "NGC 3690": {
        "note": "Real anomaly: part of interacting system Arp 299. Detected component "
                 "corresponds to Arp 299-B, a tidal disruption event (Mattila et al. 2018), "
                 "not a standard AGN. Classified 'unidentified' at 1.5 GHz but included here.",
        "peak_5ghz_mJy": 2.79, "peak_5ghz_err_mJy": 0.24, "obs_date": "2019-08-03",
    },
    "NGC 1275": {"note": "Brightest core in the whole 5 GHz sample.", "peak_5ghz_mJy": 25300.0},
    "NGC 3735": {"note": "Faintest detected core in the whole 5 GHz sample.", "peak_5ghz_mJy": 0.31},
    "NGC 3079": {"note": "Most inverted/steepest positive spectral index in sample.", "alpha_1p5_5ghz": 1.5},
    "NGC 1167": {"note": "Steepest (most negative) spectral index in sample; large-scale radio jet.", "alpha_1p5_5ghz": -1.3},
    "NGC 3642": {
        "note": "LINER spiral. Detected at 5 GHz but only an upper limit at 1.5 GHz -- "
                 "one of only 2 sources detected at 5 GHz and not 1.5 GHz.",
        "peak_5ghz_mJy": 0.55, "peak_5ghz_err_mJy": 0.06, "alpha_1p5_5ghz": 0.32,
    },
    "NGC 4138": {
        "note": "LINER lenticular. Detected at 5 GHz but only an upper limit at 1.5 GHz.",
        "peak_5ghz_mJy": 0.53, "peak_5ghz_err_mJy": 0.03, "alpha_1p5_5ghz": -0.3,
    },
    "NGC 1961": {"note": "Variable LINER core: dropped from 1.2+/-0.3 mJy (2002/03 MERLIN) to this value.", "peak_5ghz_mJy": 0.86, "peak_5ghz_err_mJy": 0.073},
    "NGC 7217": {"note": "Variable LINER core: dropped from 5.0+/-0.5 mJy (2002/03) to this value -- an 8.9-sigma decrease over ~16 yr.", "peak_5ghz_mJy": 0.52, "peak_5ghz_err_mJy": 0.04},
    "NGC 3718": {"note": "Long-term flux INCREASE: 6.1 mJy (2002/03) -> 8.85 mJy (2011) -> this value (2019), up ~40% total.", "peak_5ghz_mJy": 10.48, "peak_5ghz_err_mJy": 0.53},
    "NGC 2655": {"note": "Triple (C) source, 'S-shaped' at 1.5GHz; high X-ray column density (potential obscured AGN).", "peak_5ghz_mJy": 11.11, "peak_5ghz_err_mJy": 0.61},
    "NGC 4589": {"note": "Triple (C) source; potential Compton-Thick AGN candidate (X-ray).", "peak_5ghz_mJy": 17.61, "peak_5ghz_err_mJy": 0.88},
}

# First rows of Table 2 (non-detections, basic properties) exactly as printed in the paper
TABLE2_SAMPLE_ROWS = [
    {"galaxy_id": "NGC 7817", "dist_mpc": 31.5, "block": "04", "quality": "++", "rms_ujy": 73, "det_5ghz": False, "log_L5ghz_upper": 36.34, "nuclear_type": "HII"},
    {"galaxy_id": "IC 10",    "dist_mpc": 1.3,  "block": "04", "quality": "++", "rms_ujy": 73, "det_5ghz": False, "log_L5ghz_upper": 33.57, "nuclear_type": "HII"},
    {"galaxy_id": "NGC 147",  "dist_mpc": 0.7,  "block": "04", "quality": "++", "rms_ujy": 76, "det_5ghz": False, "log_L5ghz_upper": 33.05, "nuclear_type": "ALG"},
    {"galaxy_id": "NGC 185",  "dist_mpc": 0.7,  "block": "04", "quality": "++", "rms_ujy": 72, "det_5ghz": False, "log_L5ghz_upper": 33.02, "nuclear_type": "LINER"},
    {"galaxy_id": "NGC 205",  "dist_mpc": 0.7,  "block": "04", "quality": "++", "rms_ujy": 71, "det_5ghz": False, "log_L5ghz_upper": 33.02, "nuclear_type": "ALG"},
]

# First rows of Table 3 (detected sources, flux measurements) exactly as printed
TABLE3_SAMPLE_ROWS = [
    {"galaxy_id": "NGC 266", "f_peak_mJy": 1.15, "f_peak_err": 0.07, "f_total_mJy": 1.15, "f_total_err": 0.08},
    {"galaxy_id": "NGC 315", "f_peak_mJy": 629.0, "f_peak_err": 32.0, "f_total_mJy": 629.0, "f_total_err": 32.0},
    {"galaxy_id": "NGC 410", "f_peak_mJy": 0.63, "f_peak_err": 0.04, "f_total_mJy": 0.63, "f_total_err": 0.05},
    {"galaxy_id": "NGC 507", "f_peak_mJy": 1.24, "f_peak_err": 0.08, "f_total_mJy": 1.26, "f_total_err": 0.1},
]

# Table 4 aggregate breakdown: 5 GHz counts, with 1.5 GHz counts in parens in the paper
TABLE4_BREAKDOWN = {
    #                LINER      ALG       Seyfert    HII        Total
    "A_core":        {"5ghz": 35, "1p5ghz": 37, "type": "LINER"},
    "detected_total": {
        "LINER":   {"5ghz": 44, "1p5ghz": 58},
        "ALG":     {"5ghz": 3,  "1p5ghz": 7},
        "Seyfert": {"5ghz": 9,  "1p5ghz": 13},
        "HII":     {"5ghz": 12, "1p5ghz": 47},
        "Total":   {"5ghz": 68, "1p5ghz": 125},
    },
    "core_identified": {
        "LINER":   {"5ghz": 44, "1p5ghz": 56},
        "ALG":     {"5ghz": 3,  "1p5ghz": 5},
        "Seyfert": {"5ghz": 9,  "1p5ghz": 12},
        "HII":     {"5ghz": 12, "1p5ghz": 33},
        "Total":   {"5ghz": 68, "1p5ghz": 106},
    },
    "sample_size": {
        "LINER": 94, "ALG": 28, "Seyfert": 18, "HII": 140, "Total": 280,
    },
}

# Real censored-mean core luminosities (erg/s) per class at 5 GHz (survival-analysis
# means accounting for non-detections -- ASURV package)
CENSORED_MEAN_LCORE_5GHZ = {
    "LINER": 2.5e35, "Seyfert": 4.2e35, "HII": 2.6e33, "ALG": 3.0e33,
}
# Real UNcensored (detections-only) mean luminosities
UNCENSORED_MEAN_LCORE_5GHZ = {
    "Seyfert": 2.6e36, "LINER": 1.6e37, "HII": 3.5e36, "ALG": 1.0e37,
}

# Real average spectral index (alpha) per class, 1.5-to-5GHz, non-simultaneous
AVG_SPECTRAL_INDEX = {"LINER": 0.13, "Seyfert": -0.01, "HII": 0.18, "ALG": 0.17}

PAPER_CITATION = (
    "Williams-Baldwin, D.R.A., Baldi, R.D., Beswick, R.J., ... Beri, A., et al. (2026), "
    "'LeMMINGs VII: 5 GHz, 50 mas e-MERLIN observations of a statistically complete sample "
    "of nearby AGN', MNRAS, 548(2), stag532, arXiv:2603.08562"
)
