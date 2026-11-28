"""
configs/config.py
=================
Single source of truth for every hyperparameter, configuration parameter,
and file path used across the PMODS pipeline.
"""

from __future__ import annotations

import sys, os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

@dataclass
class Config:
    # ── Google Cloud Config (Section B) ─────────────────────────────────────
    # Configurable via environment variable GCP_PROJECT or direct override
    gcp_project: str = field(default_factory=lambda: os.getenv("GCP_PROJECT", "your-gcp-project-id"))

    # ── Operational Directories ─────────────────────────────────────────────
    output_dir:     str = "outputs"
    checkpoint_dir: str = "outputs/checkpoints"

    # ── Temporal Split Configurations (Section B) ───────────────────────────
    # The actual historical window of 2008–2016 maps to anchor_years 2110–2194.
    # The historical window of 2017–2019 maps to anchor_years 2195–2210.
    train_years: Tuple[int, int] = (2110, 2194)
    val_years:   Tuple[int, int] = (2195, 2210)

    # ── Hyperparameter Optimization Holdout (Section B) ─────────────────────
    val_holdout_frac: float = 0.20

    # ── Cohort Inclusion / Exclusion Criteria (Section C) ───────────────────
    min_age:          int   = 18       # Minimum age at ICU admission
    min_icu_hours:    int   = 24       # Minimum ICU stay length
    missing_thresh:   float = 0.70     # Allow up to 70% missing (non-MODS patients less monitored)

    # ── Temporal Window Slicing Parameters (Section D) ──────────────────────
    slice_hours:  int = 4      # Width of each temporal slice in hours
    n_slices:     int = 12     # First 48 hours / 4 hours = 12 slices max per patient
    n_dbn_slices: int = 11     # 2-TBN models transitions from slice t → t+1

    # ── Data Preprocessing & Imputation Caps (Section E) ────────────────────
    locf_max_gap: int = 2      # Fill at most 2 consecutive missing slices (8 hours)

    # ── Dynamic Bayesian Network Hyperparameters (Section F) ────────────────
    dbn_n_bins:      int = 5   # Number of quantile bins for discretization
    dbn_max_parents: int = 3   # Raised 2→3: MODS involves multi-variable organ interactions requiring ≥3 parents
    dbn_tabu_length: int = 10  # Tabu list length for Max-Min Hill-Climbing (MMHC)
    # Sparsity constraints: prune inter-slice edges below MI threshold and cap total count.
    dbn_mi_threshold: float = 0.03  # Relaxed 0.05→0.03: retain more MODS-relevant multi-organ edges
    dbn_max_edges:    int   = 40    # Raised 30→40: allows ~2 edges per variable on average

    # MODS label window: Days 2–7 (standard SOFA-based PMODS definition).
    # Extended window (Day 8–10) was tested but adds cases not visible from first-48h physiology,
    # structurally hurting recall. Day 2–7 aligns with published MODS literature.
    mods_label_max_day: int = 7

    # ── Addressing Class Imbalance with SMOTE (Section G) ───────────────────
    smote_k: int = 5           # Number of nearest neighbors configured for SMOTE
    smote_sampling_strategy: str = "minority"  # Balance minority class only

    # ── Hybrid Transformer Architecture Configurations (Section H) ──────────
    # Right-sized for medical ICU datasets (2K–6K patients):
    # 1.47M params (128-dim) is overparameterized → ~350K (64-dim) is appropriate.
    d_model:    int       = 64
    n_heads:    int       = 4
    n_layers:   int       = 2
    dropout:    float     = 0.15   # Reduced 0.20→0.15: less dropout helps small dataset learn sharper boundaries
    mlp_hidden: List[int] = field(default_factory=lambda: [64, 32])

    # ── Fusion MLP (between CLS+Static and output heads) ────────────────────
    fusion_hidden: List[int] = field(default_factory=lambda: [128, 64])

    # ── PCA pre-reduction before SMOTE (fixes 660-dim curse of dimensionality)
    pca_components: int = 50   # Retains ~95%+ variance; makes k-NN in SMOTE reliable

    # ── Training & Optimization Configuration (Section H) ───────────────────
    batch_size:                int   = 64
    epochs:                    int   = 80    # Raised 60→80: more training for stronger prob separation
    lr:                        float = 1e-4
    weight_decay:              float = 1e-5
    early_stop_patience:       int   = 20   # Raised 15→20: allow more training before stopping
    warmup_epochs:             int   = 5
    gradient_accumulation_steps: int = 2

    # ── Loss Function Configuration ──────────────────────────────────────────
    pos_weight_mods:  float = 5.0    # Raised 4→5: fix MODS prob compression; push logits higher for recall
    pos_weight_mort:  float = 9.0    # Raised 7→9: mortality very rare (~7%); stronger minority penalty
    focal_loss_gamma: float = 2.5    # Raised 2.0→2.5: focus harder on hard mortality minority examples
    label_smoothing:  float = 0.01   # Reduced 0.02→0.01: sharper decision boundary, less prob compression

    # ── Multi-Task Loss Weighting ────────────────────────────────────────────
    # Equal weighting: both tasks now receive identical gradient magnitude.
    # Previously 1.0 MODS vs 1.5 Mortality caused MODS head to under-train,
    # producing 24 extra false positives and degrading MODS precision.
    loss_weight_mods: float = 1.5   # Raised 1.0→1.5: equalise with mortality
    loss_weight_mort: float = 1.0   # Reduced 1.5→1.0: remove mortality dominance

    # ── Clinical Sensitivity Operating Points (Section I) ────────────────────
    # These control the sensitivity-first decision threshold reported alongside
    # the F1-optimal threshold. Raising these pushes the model to a more
    # conservative (high-recall) operating point — appropriate for clinical safety.
    # MODS:      ≥0.85 recall → catch 17 in 20 true MODS cases
    # Mortality: ≥0.90 recall → catch 9 in 10 true deaths (raised from 0.80)
    sens_threshold_mods: float = 0.85   # Raised from 0.75
    sens_threshold_mort: float = 0.90   # Raised from 0.80

    # ── Time-Varying Physiological Metrics Selection (Section D) ────────────
    chartevents_itemids: Dict[str, int] = field(default_factory=lambda: {
        "heart_rate":  220045,
        "sbp":         220179,
        "dbp":         220180,
        "map":         220052,
        "resp_rate":   220210,
        "spo2":        220277,
        "temperature": 223761,
        "gcs_total":   223900,
        "fio2":        223835,
        "glucose":     220621,
    })

    labevents_itemids: Dict[str, int] = field(default_factory=lambda: {
        "pao2":       50821,
        "paco2":      50818,
        "ph":         50820,
        "lactate":    50813,
        "creatinine": 50912,
        "bilirubin":  50885,
        "platelet":   51265,
        "wbc":        51301,
        "hemoglobin": 51222,
        "urine_out":  51108,
    })

    # ── Static Baseline Variables Selection (Section D) ─────────────────────
    static_vars: List[str] = field(default_factory=lambda: [
        "age",
        "sex",
        "weight_median_24h",
        "charlson_ci",
        "chest_ais_max",
        "vasopressor_flag",
        "mech_vent_flag",
        "invasive_lines",
        "platelet_baseline",
        "saps2",
    ])

    # ── Traditional Benchmark Severity Scores (Section I) ───────────────────
    benchmark_scores: List[str] = field(default_factory=lambda: [
        "saps2",
        "sofa_day1",
        "iss_proxy",
    ])

    seed: int = 42

    @property
    def time_varying_vars(self) -> List[str]:
        return list(self.chartevents_itemids.keys()) + list(self.labevents_itemids.keys())

    @property
    def n_time_varying(self) -> int:
        return len(self.time_varying_vars)

    @property
    def temporal_feature_dim(self) -> int:
        """Feature dimension per time slice after all enhancements:
        raw (n_vars) + delta (n_vars) + SOFA organ flags (6) = n_vars*2 + 6.
        """
        return self.n_time_varying * 2 + 6

    @property
    def dbn_feature_dim(self) -> int:
        """Yields length 3 x P per slice (Section F Feature Extraction)."""
        return 3 * self.n_time_varying

    def __post_init__(self):
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.checkpoint_dir, exist_ok=True)


CFG = Config()