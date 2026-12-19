# MammoAtlas — Three-Zone Breast Cancer Risk Stratification

An interactive Streamlit research dashboard for the Data Mining & Visualization final project. It documents the **Wisconsin Diagnostic Breast Cancer (WDBC)** benchmark, comparing Logistic Regression, Random Forest and XGBoost with a three-way decision framework.

**This is a research and classroom demonstration, not a clinical tool.** Case Explorer only displays precomputed scores on historical benchmark records. No personal medical data or new measurements are accepted.

## What's inside

- Overview — animated, conceptual cell morphology illustration and study metrics.
- Dataset Explorer — all 30 features with interactive histogram, boxplot, pairwise scatterplot, Mann–Whitney U, and filtered CSV.
- Feature Selection — correlation heatmap, feature stability, interpretation and permutation importance.
- Model Comparison — reported repeated 5×5 CV metrics, raw/sigmoid reliability curves, test ROC and precision–recall curves.
- Threshold Lab — movable 0–1 score boundaries, trained OOF data only; zone composition, NPV, PPV, missed malignant cases.
- Held-out Results — frozen three-zone evaluation, confusion matrices, ordinary case-bootstrap uncertainty.
- Case Explorer — de-identified benchmark sample picker with recorded model score, zone, actual label, and selected morphology values.

## Quick start

Python 3.12 recommended.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Publish to GitHub and Streamlit Community Cloud

1. Create a new repository on https://github.com/new (suggested name: `mammo-atlas`).
2. Extract this ZIP to a local folder. From that folder, upload **all files and folders** to the new repository, including hidden `.streamlit/config.toml`. You can also run:
   ```bash
   git init -b main
   git add .
   git commit -m "Build MammoAtlas research dashboard"
   git remote add origin https://github.com/YOUR_USERNAME/mammo-atlas.git
   git push -u origin main
   ```
   Use your actual GitHub username, authentication via GitHub CLI or your normal Git workflow. If the repository already has commits, use the GitHub upload interface or clone it before copying files.
3. At https://share.streamlit.io/, connect your own GitHub account. Create a new app, choose the repository, branch `main`, and main file path `app.py`.
4. In advanced settings choose Python 3.12 if available, then deploy. Streamlit's generated URL is the actual dashboard link for the paper/presentation.

No secrets, runtime model fitting, or large model downloads are required to run the dashboard. The bundled historical score files drive the interactive analysis.

## Method and reproducibility

The original student notebook was used as the source of reported repeated-CV, permutation and bootstrap tables. Benchmark OOF and hold-out probabilities were independently regenerated from the supplied dataset using the original tuned hyperparameters, fixed seed 42, stratified 80/20 split, five-fold OOF strategy, calibration comparison and scikit-learn 1.6.1 + XGBoost 3.4.1. The resulting OOF Brier scores, boundaries, hold-out ROC-AUC and zone counts match the notebook.

To regenerate the probability files:

```bash
python -m pip install -r requirements-reproduce.txt
python reproduce.py
```

This script recreates predictions for the preselected feature subset and tuned parameters; it does not rerun the original hyperparameter search or full feature-selection search. Original notebook and paper are not included to avoid publishing coursework or author contact information without permission.

The decision rules match notebook code: low score < 0.12, observation 0.12 ≤ score ≤ 0.49, high score > 0.49. XGBoost used the **raw** probabilities rather than sigmoid calibration after Brier-score comparison. On OOF, false negatives below the lower bound declined from 10 to 3. On held-out test, low 67 B/2 M, observation 5 B/0 M, high 0 B/40 M. The two missed malignant samples remained missed. Clinical validity has not been established.

Model comparisons may be optimistic because feature selection was performed on the full training set before CV; the held-out test was separated. The bootstrap in the original notebook used ordinary case-level resampling, not stratified resampling.

## Run tests

```bash
python tests/smoke_test.py
```

Tests navigate all seven Streamlit pages, exercise the threshold slider and explorer filters, and assert reproduced sample counts and threshold results.

## Data source

Wisconsin Diagnostic Breast Cancer (WDBC), [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), dataset version supplied by the project (Kaggle `yasserh/breast-cancer-dataset`). Original ID column removed. Sample labels use the row index only. The dataset is used for research and teaching.

## Visual identity

Palette: #F8E9A1, #F76C6C, #A8D0E6, #374785, #24305E. Typography: Libre Baskerville and Be Vietnam Pro via Google Fonts, with local fallbacks. Original CSS illustration with reduced-motion support.
