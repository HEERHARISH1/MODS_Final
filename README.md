# Multi-Task Temporal Learning for Early Prediction of MODS in Trauma ICU Patients

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![MIMIC-IV](https://img.shields.io/badge/Dataset-MIMIC--IV_v2.2-lightgrey.svg)](https://physionet.org/content/mimiciv/2.2/)

Official code repository for the research paper:
> **"Multi-Task Temporal Learning for Early Prediction of Multiple Organ Dysfunction Syndrome in Trauma ICU Patients"**

---

## 📌 Overview

Multiple organ dysfunction syndrome (MODS) is a major cause of adverse outcomes in critically injured trauma patients. This repository predicts MODS on ICU days 2–7 using only data from the first 24 hours of the ICU stay (no overlap between predictor and outcome windows), with 28-day mortality as an auxiliary task. MODS is defined as ≥2 concurrent organ failures on the same ICU day; patients with MODS on day 1 are excluded. A 0–48 h → days 3–7 sensitivity analysis is also provided. The framework combines:
1. **Linear-Gaussian Dynamic Bayesian Network (LG-DBN):** models transitions between 4-hour slices for 20 physiological variables; a mutual-information gate keeps the most informative variables (K = 2 in the primary analysis: diastolic BP and GCS total), whose predictions, residuals and uncertainty form an additional input stream.
2. **Dual-stream Transformer with gated fusion:** separate Transformer encoders for the raw time series and the DBN features, an MLP for static features, and a learned sigmoid gate (2 Transformer layers, dropout 0.20, weight decay 3×10⁻⁴, early-stopping patience 35).
3. **Multi-task focal loss:** a MODS head and an auxiliary mortality head trained with focal loss (γ = 2, α = 0.75); five-seed ensemble.

---

## 📊 Key Results

Leakage-free primary analysis: predictors from 0–24 h, MODS on ICU days 2–7. Held-out test set (n = 92; 27 MODS events, 6 deaths) from MIMIC-IV v2.2, using a three-way split by de-identified admission year (train 430 / early-stopping validation 92 / test 92). Values are point estimates with 95% bootstrap confidence intervals (1,000 resamples). Mortality results are based on 6 events and are exploratory.

| Model | MODS AUROC | MODS AUPRC | Mort-28d AUROC | Mort-28d AUPRC |
| :--- | :---: | :---: | :---: | :---: |
| **Hybrid DBN-Transformer (ours, 5 seeds)** | **0.766** (0.648–0.880) | **0.643** (0.450–0.810) | 0.686 (0.502–0.841) | 0.117 (0.048–0.278) |
| Hybrid (single seed) | 0.755 (0.641–0.869) | 0.606 (0.415–0.777) | 0.694 (0.502–0.858) | 0.119 (0.046–0.298) |
| XGBoost | 0.753 (0.629–0.861) | 0.611 (0.435–0.779) | 0.653 (0.418–0.870) | 0.133 (0.041–0.374) |
| Logistic Regression | 0.609 (0.481–0.740) | 0.417 (0.283–0.616) | 0.583 (0.292–0.854) | 0.105 (0.037–0.275) |
| ISS proxy | 0.544 (0.426–0.668) | 0.369 (0.241–0.513) | 0.386 (0.236–0.559) | 0.059 (0.022–0.117) |
| SOFA-24h* | 0.500 | 0.293 | 0.500 | 0.065 |
| No skill (prevalence) | 0.500 | 0.293 | 0.500 | 0.065 |

\*Organ-failure count, constant in this test set; not a valid SOFA baseline (see [RESULTS.md](RESULTS.md), §6).

- **Hybrid vs XGBoost (paired bootstrap, same patients):** Δ MODS AUROC +0.014 (−0.040 to +0.070), p = 0.63. The two models are statistically indistinguishable.
- **Corrected ablation (same 5 seeds for every variant, paired Δ):** DBN features Δ AUROC −0.028 (p = 0.051); multi-task learning Δ 0.000 (p = 1.00); feature gate Δ −0.019 (p = 0.18). No component improves MODS discrimination significantly.
- **Calibration:** the hybrid's Brier score (0.256) is worse than the no-skill reference (0.207); recalibration is needed before clinical-utility claims.
- **Sensitivity analysis (0–48 h → days 3–7, n = 282):** hybrid MODS AUROC 0.733 (0.554–0.892); conclusions unchanged.

Full results, ablation tables, the before/after comparison with the earlier (leaky) design, and limitations are in **[RESULTS.md](RESULTS.md)**. Aggregate summary files are in [`results/`](results/) and the figures are in [`figures/`](figures/).

---

## 🔒 Data Access & Ethics Notice

This project utilizes the **MIMIC-IV (v2.2)** clinical database provided by PhysioNet. 

In strict adherence to the **PhysioNet Credentialed Health Data Use Agreement (DUA)** and **HIPAA privacy regulations**:
* **No patient-level records, individual stay IDs, or derived clinical datasets are distributed in this repository.**
* To reproduce the pipeline on raw data, researchers must complete CITI training and request credentialed access to MIMIC-IV on [PhysioNet](https://physionet.org/content/mimiciv/2.2/).
* Data extraction is automated via BigQuery using Google Cloud Platform (see [Data Preparation](#-data-preparation)).

---

## 📁 Repository Structure

```
.
├── data/
│   ├── __init__.py
│   └── loader.py               # BigQuery extraction & parquet caching for MIMIC-IV
├── models/
│   ├── __init__.py
│   └── pipeline.py             # Complete Hybrid DBN-Transformer implementation
├── figures/                    # ROC / PR / calibration / DCA figures (primary analysis)
├── results/                    # Aggregate metrics only (no patient-level data)
│   ├── results.csv             # Table I, primary analysis (0–24 h)
│   ├── obs24h/                 # Primary: results, ablation, paired tests, cohort summary
│   └── obs48h/                 # Sensitivity: 0–48 h → days 3–7
├── utils/
│   ├── __init__.py
│   └── logging_utils.py        # Logging configuration
├── RESULTS.md                  # Full revised results and ablation
├── run_pipeline.py             # Top-level execution entrypoint
├── requirements.txt            # Python dependencies
├── LICENSE                     # MIT License
└── README.md
```

---

## 🚀 Getting Started

### 1. Installation

Clone this repository and create a virtual environment:

```bash
git clone https://github.com/HEERHARISH1/MODS_Final.git
cd MODS_Final

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Data Preparation

Set your Google Cloud project ID (which has BigQuery access to PhysioNet datasets):

```bash
# On Linux/macOS
export GCP_PROJECT="your-google-cloud-project-id"

# On Windows PowerShell
$env:GCP_PROJECT="your-google-cloud-project-id"
```

Optionally keep the MIMIC-IV cache outside synced folders (OneDrive, Dropbox) and git:

```bash
export MIMIC_CACHE_DIR="/path/outside/repo/mimic-cache"     # Windows: $env:MIMIC_CACHE_DIR="C:\mimic-cache"
```

Tables are downloaded from BigQuery on the first run with `--download` and cached as Parquet. Projects without billing (BigQuery sandbox) are supported.

### 3. Training & Evaluation

Primary analysis (0–24 h predictors → MODS on ICU days 2–7), including the ablation study:

```bash
python run_pipeline.py --download --obs-hours 24 --skip-interpretability --output-dir outputs/obs24h
```

Sensitivity analysis (0–48 h predictors → MODS on ICU days 3–7):

```bash
python run_pipeline.py --obs-hours 48 --skip-interpretability --output-dir outputs/obs48h
```

Remove `--skip-interpretability` to also compute SHAP, integrated gradients and attention maps (slow on CPU); add `--skip-ablation` to train only the main models. Each run writes `final_results.csv`, `ablation_summary.csv`, `ablation_paired_deltas.csv`, `ablation_classical_dbn.csv`, `paired_hybrid_vs_xgboost.csv`, `cohort_summary.json` and figures to the output directory. Run `python run_pipeline.py --help` for all options.

---

## ⚖️ License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
