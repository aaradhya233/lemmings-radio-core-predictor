# LeMMINGs Radio-Core Predictor

**Live app:** [huggingface.co/spaces/aaradhya233/LeMMINGs_Hidden_AGN_Candidate_Explorer](https://huggingface.co/spaces/aaradhya233/LeMMINGs_Hidden_AGN_Candidate_Explorer)

Which nearby galaxies show a compact radio core at the centre, the radio signature of an active black hole? This project uses real e-MERLIN survey data to test how well optical properties alone (black-hole mass, [OIII] luminosity, nuclear type, galaxy shape) predict a radio core, and lists the galaxies where a core was expected but not identified.

## Data

- **1.5 GHz (all 280 galaxies):** per-galaxy values from Table A1 of *LeMMINGs III* (Baldi et al. 2021, [arXiv:2109.06205](https://arxiv.org/abs/2109.06205)), an e-MERLIN survey of the Palomar sample of nearby galaxies: black-hole mass, [OIII] luminosity, nuclear type, radio detection and core identification. All 280 rows were checked against Table A1: 106 galaxies have an identified core (56 LINER, 12 Seyfert, 5 ALG, 33 HII), as in the paper. Table A1 lists 124 detected galaxies; the paper's text gives 125. The one-galaxy gap is among the absorption-line galaxies (6 detected in Table A1, 7 in the text) and comes from the paper itself.
- **5 GHz (about 30 named galaxies):** values transcribed by hand from the text of *LeMMINGs VII* (Williams-Baldwin et al. 2026, [arXiv:2603.08562](https://arxiv.org/abs/2603.08562)), plus its class-level totals (Table 4). The full 280-row 5 GHz table is not included; it is in the paper's Zenodo record (doi:10.5281/zenodo.17940946).

## Method

- A logistic regression predicts whether a galaxy has an identified radio core at 1.5 GHz. Inputs, all optical: log black-hole mass, log [OIII] luminosity, nuclear type (LINER, Seyfert, HII, ALG) and galaxy shape (elliptical, lenticular, early spiral, late spiral, irregular), grouped from the Hubble type.
- **No radio information is used as an input.** The catalogue marks jetted galaxies in the Hubble-type text ("_j"); that marker is removed before the shape is read.
- Missing values are filled with the training-fold median, inside the cross-validation, and a flag marks missing [OIII].
- **Scores are out-of-fold:** each galaxy's likelihood comes from a model trained without that galaxy (5-fold stratified cross-validation). The reported ROC-AUC is from 5-fold cross-validation repeated 10 times: about 0.77 ± 0.06.
- **Model choice was tested fairly** (nested cross-validation, settings tuned only on training folds, corrected paired t-test). The logistic regression beat the earlier Random Forest on mass and [OIII] (0.72) in 93% of splits (p = 0.035). Most of the gain comes from the simpler model; nuclear type and shape add a little (+0.01, not significant) and make the weights easier to read. A label-shuffling test gives 0.50, so no answer leaks into the inputs.
- An Isolation Forest flags galaxies that do not fit the general mass-[OIII] pattern.
- The **top 15 list** shows galaxies without an identified core, ranked by their out-of-fold likelihood.

## Limitations

- A galaxy on the top 15 list is not a confirmed hidden AGN: its core may simply be too faint for e-MERLIN at 1.5 GHz.
- 280 galaxies and a handful of inputs: the ranking is a first screen, not a detection.
- Values given in Table A1 as upper or lower limits (11 [OIII], 6 black-hole masses) are used at the limit value. The catalogue flags them.
- 26 of the 31 galaxies with no [OIII] value are absorption-line galaxies, which have no emission lines; their median-filled value is not physical, and the missing-[OIII] flag and nuclear type let the model correct for this.
- The 5 GHz layer is partial and is shown as literature notes; it is not used by the model.

## Run it locally

```bash
pip install -r requirements.txt
python app.py
```

Then open the local address Gradio prints (usually http://127.0.0.1:7860). The `spaces` package is only needed on Hugging Face; the app runs without it.

## Repository structure

```
├── app.py                      the Gradio app and the model
│                                 · catalogue loading, galaxy shape from the Hubble type (jet marker removed)
│                                 · logistic regression on optical inputs, out-of-fold scores (5-fold CV)
│                                 · Isolation Forest for galaxies off the mass-[OIII] pattern
│                                 · charts (Tufte style), galaxy look-up, top-15 candidate list, 5 GHz notes
├── lemmings_real_catalog.csv   1.5 GHz per-galaxy catalogue: 280 galaxies from LeMMINGs III Table A1,
│                                 checked row by row (nuclear type, black-hole mass, [OIII], radio detection, core)
├── confirmed_5ghz.py           5 GHz values transcribed from LeMMINGs VII, with the paper citation
├── requirements.txt            gradio, pandas, numpy, scikit-learn, plotly, spaces (Hugging Face)
├── LICENSE                     MIT
└── README.md
```

## Credits

Data from the LeMMINGs survey papers cited above (Baldi et al. 2021; Williams-Baldwin et al. 2026). Code: MIT licence.

Author: Aaradhya Sahu
