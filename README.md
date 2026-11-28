# Hybrid DBN-Transformer for Early Prediction of MODS & 28-Day Mortality

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![MIMIC-IV](https://img.shields.io/badge/Dataset-MIMIC--IV_v2.2-lightgrey.svg)](https://physionet.org/content/mimiciv/2.2/)

Official code repository for the research paper:
> **"Hybrid Dynamic Bayesian Network–Transformer for Early Prediction of Multiple Organ Dysfunction Syndrome and 28-Day Mortality in Critically Ill Patients"**

---

## 📌 Overview

Multiple Organ Dysfunction Syndrome (MODS) is a leading cause of morbidity and mortality in Intensive Care Units (ICUs). This framework combines:
1. **Linear-Gaussian Dynamic Bayesian Network (LG-DBN):** Models multi-organ causal transition dynamics and inter-variable physiological dependencies across 4-hour temporal slices.
2. **Dual-Stream Temporal Transformer:** Captures long-range non-linear physiological trajectories using multi-head self-attention, feature-wise attention, and static risk gating.
3. **Multi-Task & Focal Loss Optimization:** Jointly predicts post-48h MODS onset and 28-day in-hospital mortality with class-imbalance calibrated loss functions.

---

## 📊 Key Results

Evaluated on the held-out test cohort from MIMIC-IV v2.2 using chronological 3-way splits (train / early-stopping-val / test):

| Model | MODS AUROC (95% CI) | MODS AUPRC (95% CI) | MODS Brier | Mort-28d AUROC (95% CI) | Mort-28d AUPRC (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Hybrid DBN-Transformer (Ours)** | **0.943** (0.888–0.981) | **0.780** (0.580–0.918) | **0.086** | **0.850** (0.760–0.921) | **0.233** (0.101–0.515) |
| XGBoost Baseline | 0.945 (0.891–0.985) | 0.778 (0.587–0.919) | — | 0.796 (0.664–0.903) | 0.186 (0.076–0.431) |
| Logistic Regression | 0.802 (0.670–0.910) | 0.481 (0.273–0.716) | — | 0.704 (0.512–0.851) | 0.133 (0.056–0.306) |
| SOFA-24h (Clinical Baseline) | 0.500 (0.500–0.500) | 0.155 (0.095–0.216) | — | 0.500 (0.500–0.500) | 0.069 (0.026–0.121) |
| ISS Proxy | 0.489 (0.353–0.620) | 0.245 (0.105–0.402) | — | 0.410 (0.266–0.571) | 0.064 (0.026–0.124) |

*Full evaluation figures (ROC, PR curves, Calibration, Decision Curve Analysis, Attention Maps, and Global SHAP attribution) are available in the [`figures/`](figures/) directory.*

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
├── configs/
│   ├── __init__.py
│   └── config.py               # Hyperparameters, clinical criteria, and GCP settings
├── data/
│   ├── __init__.py
│   └── loader.py               # BigQuery extraction & parquet caching for MIMIC-IV
├── models/
│   ├── __init__.py
│   └── pipeline.py             # Complete Hybrid DBN-Transformer implementation
├── figures/                    # Publication figures (PDF & PNG)
│   ├── fig_roc_mods.png
│   ├── fig_calibration_mods.png
│   ├── fig_dca_mods.png
│   ├── shap_global.png
│   └── attn_aggregate.png
├── results/                    # Aggregated benchmark metrics & DCA curves
│   ├── results.csv
│   ├── dca_mods.csv
│   └── dca_mortality.csv
├── paper/                      # IEEE manuscript LaTeX sources
│   ├── main.tex
│   └── references.bib
├── utils/
│   ├── __init__.py
│   └── logging_utils.py        # Logging configuration
├── run_pipeline.py             # Top-level execution entrypoint
├── requirements.txt            # Python dependencies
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

## 📜 Citation

If you use this codebase or architecture in your research, please cite our paper:

```bibtex
@inproceedings{mods_hybrid_dbn_transformer,
  title     = {Hybrid Dynamic Bayesian Network--Transformer for Early Prediction of Multiple Organ Dysfunction Syndrome and 28-Day Mortality in Critically Ill Patients},
  author    = {Author Name},
  booktitle = {IEEE Conference on Healthcare Informatics (ICHI)},
  year      = {2026}
}
```

---

## ⚖️ License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
