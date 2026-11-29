# Multi-Task Temporal Learning for Early Prediction of MODS in Trauma ICU Patients

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![MIMIC-IV](https://img.shields.io/badge/Dataset-MIMIC--IV_v2.2-lightgrey.svg)](https://physionet.org/content/mimiciv/2.2/)

Official code repository for the research paper:
> **"Multi-Task Temporal Learning for Early Prediction of Multiple Organ Dysfunction Syndrome in Trauma ICU Patients"**

---

## 📌 Overview

Multiple organ dysfunction syndrome (MODS) is a major cause of adverse outcomes in critically injured trauma patients. This repository predicts MODS (ICU days 2–7) from the first 48 hours of ICU data, with 28-day mortality as an auxiliary task. The framework combines:
1. **Linear-Gaussian Dynamic Bayesian Network (LG-DBN):** models transitions between 4-hour slices for 20 physiological variables; its predictions and residuals form an additional input stream.
2. **Dual-stream Transformer with gated fusion:** separate Transformer encoders for the raw time series and the DBN features, an MLP for static features, and a learned sigmoid gate (2 Transformer layers, dropout 0.20, weight decay 3×10⁻⁴, early-stopping patience 35).
3. **Multi-task focal loss:** a MODS head and an auxiliary mortality head trained with focal loss (γ = 2, α = 0.75); five-seed ensemble.

---

## 📊 Key Results

Held-out test set (n = 92; 16 MODS events, 6 deaths) from MIMIC-IV v2.2, using a three-way split by de-identified admission year (train 430 / early-stopping validation 92 / test 92). Values are point estimates with 95% bootstrap confidence intervals (1,000 resamples). Mortality results are based on 6 events and are exploratory.

| Model | MODS AUROC | MODS AUPRC | MODS Brier | Mort-28d AUROC | Mort-28d AUPRC | Mort-28d Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hybrid DBN-Transformer (ours, 5 seeds)** | **0.854** (0.754–0.936) | **0.588** (0.384–0.807) | **0.129** | **0.750** (0.522–0.904) | **0.156** (0.054–0.411) | **0.085** |
| Hybrid (single seed) | 0.845 (0.760–0.923) | 0.482 (0.312–0.734) | 0.138 | 0.417 (0.183–0.652) | 0.064 (0.026–0.155) | 0.119 |
| XGBoost | 0.894 (0.814–0.959) | 0.669 (0.459–0.870) | 0.101 | 0.758 (0.543–0.915) | 0.174 (0.057–0.450) | 0.062 |
| Logistic Regression | 0.789 (0.685–0.892) | 0.511 (0.299–0.756) | 0.178 | 0.657 (0.417–0.866) | 0.126 (0.040–0.335) | 0.094 |
| Standalone DBN residual score | 0.801 | 0.428 | 0.138 | — | — | — |
| ISS proxy | 0.485 (0.342–0.634) | 0.272 (0.114–0.451) | — | 0.386 (0.236–0.559) | 0.059 (0.022–0.117) | — |
| SOFA-24h* | 0.500 (0.500–0.500) | 0.174 (0.098–0.250) | — | 0.500 (0.500–0.500) | 0.065 (0.022–0.120) | — |
| No skill (prevalence) | 0.500 | 0.174 | 0.144 | 0.500 | 0.065 | 0.061 |

\*Near-constant in this cohort; reported for completeness only.

XGBoost achieved higher point estimates than the hybrid model, with overlapping confidence intervals. See the paper for calibration, decision-curve and ablation results.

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
├── figures/                    # Generated when the pipeline runs (written to outputs/pipeline/)
├── results/                    # Benchmark metrics
│   └── results.csv             # Evaluation performance summary (Table I)
├── utils/
│   ├── __init__.py
│   └── logging_utils.py        # Logging configuration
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

Download and cache the required tables:

```bash
python data/loader.py
```
*This queries MIMIC-IV tables from BigQuery and saves local Parquet caches under `data/cache/`.*

### 3. Training & Evaluation

To run the complete pipeline (data preprocessing, DBN structure learning, Transformer ensemble training, validation, ablation study, and figure generation):

```bash
python run_pipeline.py
```

Outputs including calibration curves, ROC/PR curves, and evaluation tables will be generated in `outputs/pipeline/`.

---

## ⚖️ License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
