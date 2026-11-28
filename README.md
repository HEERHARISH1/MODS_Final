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
2. **Dual-Stream Temporal Transformer:** Captures long-range non-linear physiological trajectories using multi-head self-attention, feature-wise attention, and static risk gating (2 Transformer layers, dropout 0.20, weight decay $3 \times 10^{-4}$, early stopping patience 35).
3. **Multi-Task & Focal Loss Optimization:** Jointly predicts post-48h MODS onset and 28-day in-hospital mortality with adaptive focal loss ($\gamma=2$, $\alpha=0.75$).

---

## 📊 Key Results

Evaluated on the held-out test cohort from MIMIC-IV v2.2 using a 3-way split by de-identified admission year (train / early-stopping-val / test):

| Model | MODS AUROC | MODS AUPRC | Mort-28d AUROC |
| :--- | :---: | :---: | :---: |
| **Hybrid DBN-Transformer (Ours)** | **0.854** | **0.588** | **0.750** |
| XGBoost Baseline | 0.812 | 0.521 | 0.710 |
| Standalone DBN | 0.785 | 0.462 | 0.692 |
| Logistic Regression | 0.748 | 0.415 | 0.680 |
| SOFA-24h (Clinical Baseline) | 0.500 | 0.155 | 0.500 |
| ISS Proxy | 0.489 | 0.245 | 0.410 |

*Evaluation figures (ROC, PR curves, Calibration, Decision Curve Analysis, Attention Maps, and Global SHAP attribution) are available in the [`figures/`](figures/) directory.*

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
├── figures/                    # Publication figures (PDF & PNG)
│   ├── fig_roc_mods.png
│   ├── fig_calibration_mods.png
│   ├── fig_dca_mods.png
│   ├── shap_global.png
│   └── attn_aggregate.png
├── results/                    # Benchmark metrics & DCA curves
│   ├── results.csv
│   ├── dca_mods.csv
│   └── dca_mortality.csv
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

## ⚖️ License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
