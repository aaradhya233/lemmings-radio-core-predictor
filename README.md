# Can visible light tell us which galaxies hide a radio core?

Some nearby galaxies have a compact radio source at their centre, the radio signature of an active black hole. Finding one takes a radio telescope array. This project asks how far ordinary optical data can get: a model sees only the black-hole mass, the [O III] brightness, the type of nucleus and the galaxy's shape, and predicts whether the e-MERLIN radio survey LeMMINGs found a core.

**Live app:** [LeMMINGs explorer on Hugging Face](https://huggingface.co/spaces/aaradhya233/LeMMINGs_Hidden_AGN_Candidate_Explorer)

![Twenty galaxies from the sample, grouped by whether the model expected a radio core and whether the survey found one](figures/gallery.png)

*Twenty galaxies from the sample. The number is the model's likelihood of a radio core; the rows compare it with what the survey found. Each row shows the five clearest cases among the 58 sample galaxies with a GALEX near-UV image at hand. The images (false colour) are for illustration: the model never sees a picture, only catalogue values.*

## Repository structure

```
├── app.py                            the Gradio app and the model
│                                       · galaxy shape from the Hubble type (radio jet marker removed)
│                                       · logistic regression, every galaxy scored by a model that never saw it
│                                       · galaxy look-up, disagreement lists, charts, 5 GHz notes
├── lemmings_real_catalog.csv         1.5 GHz catalogue: 280 galaxies from LeMMINGs III, Table A1
├── confirmed_5ghz.py                 5 GHz values transcribed from LeMMINGs VII, with the citation
│
├── checks/
│   └── compare_models.py             fair model comparison: nested cross-validation, paired test, label shuffling
├── tools/
│   └── make_figures.py               the figures and output files below
│
├── reports/
│   ├── predictions.csv               all 280 galaxies: model likelihood, survey result, agreement
│   ├── results.json                  headline scores
│   └── model_comparison.json         output of checks/compare_models.py
├── figures/                          README figures and app screenshots
│
├── requirements.txt
└── LICENSE                           MIT
```

## In one minute

- **Data:** 280 nearby galaxies from the LeMMINGs survey, observed with e-MERLIN at 1.5 GHz. 106 have an identified radio core.
- **Answer:** yes, partly. Shown one galaxy with a core and one without, the model picks the right one **77% of the time** (ROC-AUC 0.77 ± 0.06). A coin flip gives 50%.
- **What gives a core away:** bright [O III] emission, a heavy black hole and a LINER or Seyfert nucleus. Late-type spirals and absorption-line nuclei point the other way.
- **Most useful output:** the galaxies where model and survey disagree. 41 galaxies look as if they should have a core but none was identified. They are natural targets for deeper observations.

![ROC curve, and model likelihoods split by survey result](figures/results.png)

At a 50% cut-off, over all 280 galaxies ([`reports/predictions.csv`](reports/predictions.csv)):

| | Survey found a core | No core identified |
|---|---:|---:|
| **Model expected a core** | 74 | 41 |
| **Model did not expect one** | 32 | 133 |

## The app

![The Galaxies tab: one galaxy's facts, and where it sits in the sample](figures/app_galaxies.png)

*Pick any of the 280 galaxies to see its measurements, what the survey found and what the model expected. Filled markers have a radio core.*

![The Model tab: which inputs raise or lower the likelihood](figures/app_model.png)

*The model is simple enough to read: dark bars raise the likelihood of a core, grey bars lower it.*

## Expected, but not found

The ten strongest cases. The full list is in [`reports/predictions.csv`](reports/predictions.csv).

| Galaxy | Nucleus | Shape | Model likelihood |
|---|---|---|---:|
| NGC 5273 | Seyfert | lenticular | 94% |
| NGC 3646 | LINER | ring | 93% |
| NGC 3185 | Seyfert | lenticular | 91% |
| NGC 4125 | LINER | elliptical | 88% |
| NGC 4026 | LINER | lenticular | 88% |
| NGC 4169 | Seyfert | lenticular | 86% |
| NGC 3193 | LINER | elliptical | 85% |
| IC 520 | LINER | early spiral | 85% |
| NGC 5395 | LINER | early spiral | 82% |
| NGC 3190 | LINER | early spiral | 81% |

These are **not confirmed hidden black holes**. A core may simply be too faint for the survey at 1.5 GHz.

## How it works

1. **Catalogue.** Black-hole mass, [O III] luminosity, nuclear type, radio detection and core identification for each galaxy, from Table A1 of *LeMMINGs III*. All 280 rows were checked against the paper, and the core counts match it in every class (56 LINER, 12 Seyfert, 5 absorption-line, 33 H II).
2. **No radio clues in the inputs.** The catalogue marks jetted galaxies with `_j` in the Hubble type. That is radio information, so it is removed before the shape is read.
3. **Model.** Logistic regression on black-hole mass, [O III] luminosity, nuclear type and galaxy shape. Missing values are filled inside each cross-validation fold, and a flag marks missing [O III].
4. **Honest scores.** Every likelihood is out-of-fold: it comes from a model trained without that galaxy. The headline AUC is 5-fold cross-validation repeated 10 times.

### Was the model choice fair?

![Four models compared with nested cross-validation](figures/model_comparison.png)

Four models were scored on the same 30 held-out splits, with settings tuned only on the training folds ([`checks/compare_models.py`](checks/compare_models.py)).

- The logistic regression beats a random forest that sees only mass and [O III] (0.72) in 93% of splits (corrected paired t-test, p = 0.035).
- The other three models are close to each other (0.76, 0.76 and 0.77). The logistic regression is used because it does at least as well and its weights can be read directly.
- **Leak check:** with the radio answers shuffled, the score falls to 0.50, as it should if no radio information slips into the inputs.

## Limitations

- **Small sample.** 280 galaxies and a handful of inputs: a first screen, not a detection.
- **Limits used as values.** 11 [O III] and 6 black-hole values in Table A1 are upper or lower limits, used at the limit. The catalogue flags them.
- **Missing [O III].** 26 of the 31 galaxies without a value are absorption-line galaxies, which have no emission lines. Their filled-in value is not physical; the missing flag and the nuclear type let the model allow for it.
- **One-galaxy gap in the paper.** Table A1 lists 124 detected galaxies, the paper's text says 125. The difference is among the absorption-line galaxies.
- **5 GHz is context only.** About 30 named galaxies are transcribed from the text of *LeMMINGs VII*. The model does not use them. The full table is in the paper's [Zenodo record](https://doi.org/10.5281/zenodo.17940946).

## How to run

```bash
pip install -r requirements.txt
python app.py                         # opens at http://127.0.0.1:7860

pip install matplotlib scipy          # only for the two scripts below
python checks/compare_models.py       # reports/model_comparison.json, about 10 minutes on a laptop
python tools/make_figures.py          # reports/ and figures/
```

The `spaces` package is only needed on Hugging Face. The galaxy gallery also needs `astropy` and a folder of GALEX cutouts; see the top of `tools/make_figures.py`.

## Data and credits

- *LeMMINGs III*: Baldi et al. 2021, [arXiv:2109.06205](https://arxiv.org/abs/2109.06205) (1.5 GHz catalogue)
- *LeMMINGs VII*: Williams-Baldwin et al. 2026, [arXiv:2603.08562](https://arxiv.org/abs/2603.08562) (5 GHz values)
- Gallery images: GALEX near-UV data from NASA MAST, through the CDS hips2fits service
- App typography after [Tufte CSS](https://edwardtufte.github.io/tufte-css/) (Dave Liepmann, MIT licence) with ET Book; colours from [ColorBrewer](https://colorbrewer2.org) (Cynthia Brewer)

## Author

**Aaradhya Sahu** · [github.com/aaradhya233](https://github.com/aaradhya233)
