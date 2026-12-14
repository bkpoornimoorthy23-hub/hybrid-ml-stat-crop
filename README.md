# Beyond headline accuracy: hybrid ML + statistical-testing framework for crop yield and disease-risk models

Analysis code for the manuscript *"Beyond Headline Accuracy: A Hybrid Machine-Learning and Statistical-Testing Framework for Crop Yield and Disease-Risk Models, with Validation on FAO and CY-Bench Data"*.

Every machine-learning comparison in the paper is paired with a matched statistical test. Fold comparisons use the corrected resampled t-test (Nadeau & Bengio, 2003), and models are evaluated with within-crop, within-country and within-region R².

## Contents

| Script | Manuscript section |
|---|---|
| `scripts/00_clean_kaggle_data.py` | 3.1: missing-value recoding, integrity checks and flag columns (cleaned file, 75,000 × 43) |
| `scripts/00_build_cybench_season_features.py` | 3.8: season-level CY-Bench feature table (run once; needs the 6.2 GB Zenodo download) |
| `scripts/make_engineered_features.py` | 26 engineered features (Supplementary Table S1) |
| `scripts/01_clean_and_screen.py` | 3.1–3.2: cleaning, Table 1, assumption checks |
| `scripts/02_study1_yield_models.py` | 3.3: Study 1 models, repeated 5×2 cross-validation |
| `scripts/03_study2_disease_risk.py` | 3.4: Study 2 disease-risk models and tests |
| `scripts/04_study1_tests_and_study3.py` | Study 1 per-crop metrics, SHAP and tests; Study 3 scenario (original features) |
| `scripts/05_engineered_feature_ablation.py` | 3.5, 4.4: engineered-feature ablation, Figure 6 |
| `scripts/06_full_models_and_reruns.py` | 4.2–4.5: full feature set, all Study 1–3 tests, Figures 2–5 and 7 |
| `scripts/07_fao_validation.py` | 3.7, 4.6: FAO-based external validation, Figure 8 |
| `scripts/08_cybench_validation.py` | 3.8, 4.7: CY-Bench real-NDVI validation, Table 11, Figure 9 |
| `scripts/09_corrected_resampled_tests.py` | Corrected resampled t-tests (Tables 4 and 6) |
| `scripts/10_figure1_framework.py` | Figure 1 |

The scripts contain the code as it was run, in the original order. Later steps reuse variables from earlier ones, so run them through `run_all.py`, which shares one Python namespace across steps.

## Data (not redistributed here)

Put the input files in `data/` and `work/.cache/`:

1. **Synthetic farm data:** Abdul Malik (2026), *AI Powered Agriculture: The Future Crop Production*, Kaggle, https://doi.org/10.34740/KAGGLE/DSV/16752925 (licence CC BY-NC-SA 4.0). Save the download as `data/modern_agriculture_ai_crop_production_2020_2050.csv`; `00_clean_kaggle_data.py` writes the cleaned file and `make_engineered_features.py` the engineered features.
2. **FAO-based validation data:** the `yield_df.csv` compilation of FAOSTAT yield and pesticide data with country climate records, from the Kaggle "Crop yield prediction dataset" (R. Patel). Save it as `work/.cache/ext/cyp/yield_df.csv`.
3. **CY-Bench:** Kallenberg et al. (2026), *Earth System Science Data* 18, 3997–4018, https://doi.org/10.5194/essd-18-3997-2026; data v1.10, https://doi.org/10.5281/zenodo.17279151 (EUPL-1.2). Unzip `cybench-data.zip` into `work/.cache/cybench/` and run `python scripts/00_build_cybench_season_features.py` once. It writes `work/.cache/cybench/cybench_season_features.csv` (250,200 region–year rows).

## Running

```bash
pip install -r requirements.txt
python scripts/run_all.py                 # all steps; tables and figures go to outputs/
python scripts/run_all.py 01_clean_and_screen.py   # a single step
```

The full run takes from tens of minutes to a few hours on a laptop. The CY-Bench step alone fits 384 models (224 in the main analysis and 160 in the sensitivity run).

Tested versions: Python 3.13, scikit-learn 1.9.1, XGBoost 3.4.1, SHAP 0.54.1, SciPy 1.18.1, statsmodels 0.15.0, scikit-posthocs 0.19.0, pandas 3.0.5. Random seeds are fixed in each script.

## Licence

Code: MIT (see `LICENSE`). Data remain under their own licences listed above.
