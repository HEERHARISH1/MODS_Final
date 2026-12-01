#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
pipeline.py  |  Hybrid DBN-Transformer for MODS & 28-Day Mortality Prediction
================================================================================

This implementation follows the methodology described in the paper:
"Hybrid Dynamic Framework for Predicting Multiple Organ Dysfunction Syndrome
in Trauma Patients". It combines a Linear-Gaussian Dynamic Bayesian Network
(LG-DBN) with a dual-stream Transformer encoder and multi-task learning.

Key methodological properties:
    1. Three-way split by de-identified admission year (train / early-stopping-val / test).
       The test set is never used for parameter fitting, checkpoint
       selection, or hyperparameter choices — it is scored exactly once.
    2. DBN nMAE is reported on BOTH the training set (in-sample fit)
       and the held-out test set (generalisation). Only the test-set
       number should be used to support generalisation claims.
    3. Cohort size is logged at every filtering stage so the numbers in
       the manuscript can be copied directly from the run log rather than
       re-derived by hand.
    4. The ablation study trains each variant with the same
       train/stopval/test protocol as the main model and scores all
       variants on the SAME held-out test set with matching bootstrapped
       confidence intervals, providing directly comparable results.
    5. The Hybrid model is trained as a seed-ensemble (default 5 members,
       same train/stopval split, different random initialisation and
       minibatch order) and predictions are averaged. This is a standard
       variance-reduction technique — it does NOT touch the test set
       during model selection and should not be confused with test-set
       tuning.
    6. Missing data is handled via MICE-inspired iterative imputation
       within each time slice, using the full set of physiological
       variables as predictors for each missing value.
    7. Class imbalance is addressed through focal loss with adaptive
       gamma, providing more robust gradient signals for rare positive
       cases compared to weighted cross-entropy alone.
    8. Model interpretability includes SHAP GradientExplainer, attention
       profile extraction, and Integrated Gradients for temporal
       attribution.

Outputs:
    outputs/pipeline/
        figures/          -> ROC, PR, calibration, DCA, and training curves
        ablations/        -> CSV results of all ablation experiments
        shap/             -> SHAP values and importance plots
        attention/        -> Attention heatmaps
        integrated_grad/  -> Integrated Gradients temporal attribution
        models/           -> Trained model checkpoints
        logs/             -> Detailed run logs
================================================================================
"""

import os
import sys
import json
import logging
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
from datetime import datetime
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from sklearn.linear_model import LassoCV, LinearRegression, LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    roc_curve,
    precision_recall_curve,
    mutual_info_score,
)
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler
from sklearn.calibration import calibration_curve
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.neighbors import KNeighborsRegressor

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import seaborn as sns
from scipy.stats import gaussian_kde
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter
from scipy.ndimage import uniform_filter1d

warnings.filterwarnings("ignore")

# =============================================================================
# 0.  CONSTANTS & GLOBAL STYLE
# =============================================================================
PALETTE = {
    "Hybrid": "#1F4E79",
    "XGBoost": "#2E74B5",
    "Logistic_Regression": "#6DBFA7",
    "Standalone_DBN_risk": "#F4A261",
    "Baseline_SOFA_24h": "#E05C5C",
    "Baseline_SAPS2_proxy": "#C8A2C8",
    "Baseline_ISS_proxy": "#888888",
    "treat_all": "#AAAAAA",
    "Full_Model": "#1F4E79",
    "No_DBN": "#E05C5C",
    "No_Static": "#F4A261",
    "No_MultiTask": "#6DBFA7",
    "No_Gate": "#C8A2C8",
}

LABELS = {
    "Hybrid": "Hybrid DBN-Transformer (ours)",
    "XGBoost": "XGBoost baseline",
    "Logistic_Regression": "Logistic Regression",
    "Standalone_DBN_risk": "Standalone DBN residual risk",
    "Baseline_SOFA_24h": "SOFA-24h",
    "Baseline_SAPS2_proxy": "SAPS-II proxy",
    "Baseline_ISS_proxy": "ISS",
    "Full_Model": "Full Hybrid Model",
    "No_DBN": "Without DBN Stream",
    "No_Static": "Without Static Features",
    "No_MultiTask": "Single-Task (MODS only)",
    "No_Gate": "Without Feature Gating",
}

sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.1)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "legend.fontsize": 8,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})


# =============================================================================
# 1.  LOGGING SETUP
# =============================================================================
def setup_logging(output_dir: Path) -> logging.Logger:
    """Configure dual-stream logging to console and rotating file."""
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"run_{timestamp}.log"

    logger = logging.getLogger("MODS_Pipeline")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S"
    )
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_format = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    file_handler.setFormatter(file_format)
    logger.addHandler(file_handler)

    logger.info(f"Logging initialized. Log file: {log_file}")
    return logger


# =============================================================================
# 2.  CONFIGURATION
# =============================================================================
@dataclass
class PipelineConfig:
    """Central configuration container for the hybrid prediction pipeline."""

    # ---- Paths ----
    # Resolved relative to the repository root (same place data/loader.py writes).
    cache_dir: str = str(Path(__file__).resolve().parent.parent / "data" / "cache")
    output_dir: str = "outputs/pipeline"

    # ---- Three-way split by de-identified admission year fractions ----
    train_frac: float = 0.70
    stopval_frac: float = 0.15
    # test_frac is implied: 1 - train_frac - stopval_frac

    # ---- Cohort selection criteria ----
    min_age: int = 18
    min_iss: int = 9
    # ---- Prediction design (non-overlapping windows) ----
    # Predictors use ONLY [0, obs_hours). The outcome is assessed ONLY on ICU
    # days that start at or after obs_hours, up to outcome_end_hours (day 7).
    # Patients with MODS on any day inside the observation window are excluded
    # (prevalent, not incident, MODS). Patients must still be in the ICU at the
    # prediction time, so min_icu_hours is forced to equal obs_hours.
    #   obs_hours=24 -> predictors 0-24h, outcome ICU days 2-7 (24-168h)
    #   obs_hours=48 -> predictors 0-48h, outcome ICU days 3-7 (48-168h)
    obs_hours: int = 24
    outcome_end_hours: int = 168
    slice_hours: int = 4
    min_icu_hours: int = 24   # overwritten in __post_init__ (= obs_hours)
    n_slices: int = 6         # overwritten in __post_init__ (= obs_hours / slice_hours)

    # ---- Physiological variable names (20 total) ----
    vital_names: List[str] = field(default_factory=lambda: [
        "heart_rate", "sbp", "dbp", "map", "resp_rate",
        "spo2", "temperature", "gcs_total", "fio2", "glucose",
    ])
    lab_names: List[str] = field(default_factory=lambda: [
        "pao2", "paco2", "ph", "lactate", "creatinine",
        "bilirubin", "platelet", "wbc", "hemoglobin", "urine_out",
    ])
    intervention_names: List[str] = field(default_factory=lambda: [
        "mechanical_ventilation", "vasopressor", "renal_replacement",
    ])

    # ---- Static feature names (10 total) ----
    # icu_los_h was removed: min(LOS, obs_hours) encodes whether the patient
    # left the ICU before the window closed, which is not known at prediction
    # time. With the landmark design (LOS >= obs_hours) it would also be constant.
    static_base: List[str] = field(default_factory=lambda: [
        "age", "iss_proxy", "sex", "chest_ais_max",
    ])
    static_ext: List[str] = field(default_factory=lambda: [
        "weight_median", "saps2_proxy", "vasopressor_first24h",
        "mechvent_first24h", "invasive_line_first24h", "platelet_min_first24h",
    ])

    # ---- Model architecture ----
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 128
    dropout: float = 0.20
    static_hidden: List[int] = field(default_factory=lambda: [64, 32])

    # ---- Training hyperparameters ----
    seed: int = 42
    batch_size: int = 32
    max_epochs: int = 120
    lr_max: float = 5e-4
    weight_decay: float = 3e-4
    early_stop_patience: int = 35
    early_stop_delta: float = 0.002

    # ---- Focal loss parameters (adaptive gamma) ----
    focal_gamma_mods: float = 2.0
    focal_gamma_mort: float = 2.0
    focal_alpha_mods: float = 0.75
    focal_alpha_mort: float = 0.75

    # ---- DBN configuration ----
    dbn_max_nmae: float = 0.40
    dbn_mi_threshold: float = 0.02
    dbn_lasso_alphas: int = 30
    dbn_lasso_cv: int = 5

    # ---- MICE imputation ----
    mice_max_iter: int = 10
    mice_n_neighbors: int = 5

    # ---- Evaluation ----
    n_bootstrap: int = 1000
    shap_background_samples: int = 80
    shap_explain_samples: int = 40
    integrated_grad_steps: int = 50

    # ---- Ensemble configuration ----
    # Ablations use the SAME number of seeds and the SAME seed values as the
    # main ensemble, so the ablation "Full_Model" row is the main model itself.
    n_ensemble_main: int = 5
    ensemble_base_seed: int = 100

    # ---- Device ----
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    def __post_init__(self) -> None:
        if self.obs_hours % 24 != 0 or self.obs_hours % self.slice_hours != 0:
            raise ValueError("obs_hours must be a multiple of 24 and of slice_hours")
        if self.outcome_end_hours <= self.obs_hours:
            raise ValueError("outcome_end_hours must exceed obs_hours")
        self.n_slices = self.obs_hours // self.slice_hours
        self.min_icu_hours = self.obs_hours

    @property
    def obs_days(self) -> int:
        """Number of ICU days covered by the observation window."""
        return self.obs_hours // 24

    @property
    def outcome_days(self) -> Tuple[int, int]:
        """First and last ICU day (1-indexed) on which MODS is assessed."""
        return self.obs_days + 1, self.outcome_end_hours // 24

    @property
    def test_frac(self) -> float:
        return max(0.0, 1.0 - self.train_frac - self.stopval_frac)

    @property
    def phys_names(self) -> List[str]:
        return self.vital_names + self.lab_names

    @property
    def static_names(self) -> List[str]:
        return self.static_base + self.static_ext

    @property
    def n_phys(self) -> int:
        return len(self.phys_names)

    @property
    def n_interv(self) -> int:
        return len(self.intervention_names)

    @property
    def n_static(self) -> int:
        return len(self.static_names)

    @property
    def raw_feature_dim(self) -> int:
        """5 * n_phys (raw, missing, roc, min, max) + n_interv."""
        return 5 * self.n_phys + self.n_interv


# =============================================================================
# 3.  DATA LOADER & COHORT CONSTRUCTION
# =============================================================================
class MIMICDataLoader:
    """
    Load and validate MIMIC-IV parquet cache files.

    Responsible for reading raw parquet tables from the cache directory
    and performing initial type harmonisation. Cohort construction is
    delegated to `build_cohort`.
    """

    def __init__(self, cfg: PipelineConfig, logger: logging.Logger):
        self.cfg = cfg
        self.log = logger
        self._validate_cache()

    def _validate_cache(self) -> None:
        """Verify that all required parquet files exist in the cache directory."""
        required_tables = [
            "admissions", "patients", "icustays", "chartevents",
            "labevents", "diagnoses", "procedureevents", "inputevents",
        ]
        missing = [
            f"{t}.parquet" for t in required_tables
            if not Path(self.cfg.cache_dir, f"{t}.parquet").exists()
        ]
        if missing:
            raise FileNotFoundError(
                f"Missing cache files: {missing}. "
                f"Please run the data preparation script first."
            )

    def _safe_read(self, stem: str) -> pd.DataFrame:
        """
        Read a parquet file with fallback handling for schema metadata.

        Some parquet files written by older versions of pyarrow may have
        incorrect pandas metadata. This method attempts a direct read first,
        then falls back to schema-metadata repair.
        """
        path = Path(self.cfg.cache_dir, f"{stem}.parquet")
        try:
            df = pd.read_parquet(str(path))
            self.log.debug(f"  Loaded {stem}: {len(df):,} rows")
            return df
        except Exception:
            table = pq.read_table(str(path))
            meta = table.schema.metadata or {}
            if b"pandas" in meta:
                pm = json.loads(meta[b"pandas"])
                for col_meta in pm.get("columns", []):
                    numpy_type = col_meta.get("numpy_type", "")
                    if numpy_type in ("dbdate", "dbtime", "dbnumeric"):
                        col_meta["pandas_type"] = "unicode"
                        col_meta["numpy_type"] = "object"
                meta = dict(meta)
                meta[b"pandas"] = json.dumps(pm).encode()
                table = table.replace_schema_metadata(meta)
            df = table.to_pandas()
            self.log.debug(f"  Loaded (repaired) {stem}: {len(df):,} rows")
            return df

    def load_all(self) -> Dict[str, pd.DataFrame]:
        """Load all required MIMIC-IV tables from the parquet cache."""
        self.log.info("Loading MIMIC-IV parquet cache...")
        tables = {
            "admissions": self._safe_read("admissions"),
            "patients": self._safe_read("patients"),
            "icustays": self._safe_read("icustays"),
            "chartevents": self._safe_read("chartevents"),
            "labevents": self._safe_read("labevents"),
            "diagnoses": self._safe_read("diagnoses"),
            "procedureevents": self._safe_read("procedureevents"),
            "inputevents": self._safe_read("inputevents"),
        }

        # Harmonise ID column types across all tables
        id_columns = ["stay_id", "subject_id", "hadm_id"]
        for df in tables.values():
            for col in id_columns:
                if col in df.columns:
                    df[col] = df[col].astype(int)

        self.log.info(
            f"Loaded {len(tables)} tables. "
            f"Total ICU stays: {len(tables['icustays']):,}"
        )
        return tables

    def build_cohort(self, tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Construct the trauma cohort with explicit inclusion/exclusion criteria.

        Each filtering stage logs the remaining cohort size. These logged
        numbers should be copied directly into the manuscript to ensure
        exact reproducibility of the cohort attrition table.
        """
        self.log.info("Building trauma cohort...")
        adm = tables["admissions"]
        pat = tables["patients"]
        icu = tables["icustays"]
        diag = tables["diagnoses"]

        # Select first ICU stay per patient
        first_icu = (
            icu.sort_values(["subject_id", "intime"])
            .groupby("subject_id", as_index=False)
            .first()
        )

        # Merge with patient and admission data
        cohort = (
            first_icu
            .merge(
                pat[["subject_id", "anchor_age", "anchor_year", "gender"]],
                on="subject_id",
                how="left"
            )
            .merge(
                adm[["hadm_id", "admittime", "dischtime", "deathtime", "hospital_expire_flag"]],
                on="hadm_id",
                how="left"
            )
        )
        self.log.info(f"  Raw first-ICU-stay cohort: {len(cohort):,}")

        # Parse timestamps
        for col in ["intime", "outtime", "admittime", "deathtime"]:
            cohort[col] = pd.to_datetime(cohort[col], errors="coerce")

        # Age filter
        cohort = cohort[cohort["anchor_age"] >= self.cfg.min_age].copy()
        self.log.info(f"  After age >= {self.cfg.min_age}: {len(cohort):,}")

        # ICU length of stay (capped at observation window)
        full_los_hours = (
            (cohort["outtime"] - cohort["intime"]).dt.total_seconds() / 3600.0
        )
        cohort["icu_los_h"] = np.minimum(float(self.cfg.obs_hours), full_los_hours)
        cohort = cohort[cohort["icu_los_h"] >= self.cfg.min_icu_hours].copy()
        self.log.info(f"  After ICU LOS >= {self.cfg.min_icu_hours}h: {len(cohort):,}")

        # Derived demographic columns
        cohort["age"] = cohort["anchor_age"].astype(int)
        cohort["sex"] = (cohort["gender"] == "M").astype(int)
        cohort["split_year"] = cohort["intime"].dt.year.astype(int)

        # Compute ISS proxy from ICD-10 diagnosis codes
        iss_df = self._compute_iss_proxy(diag)
        cohort = cohort.merge(iss_df, on="hadm_id", how="left")
        cohort["iss_proxy"] = cohort["iss_proxy"].fillna(0).astype(int)
        cohort["chest_ais_max"] = cohort["chest_ais_max"].fillna(0).astype(int)

        # ISS filter
        cohort = cohort[cohort["iss_proxy"] >= self.cfg.min_iss].copy()
        self.log.info(
            f"  After ISS proxy >= {self.cfg.min_iss} "
            f"(>=2 injured regions): {len(cohort):,}"
        )

        # 28-day mortality label
        cohort["mortality_28d"] = cohort["hospital_expire_flag"].fillna(0).astype(int)
        died_within_28d = (
            cohort["deathtime"].notna()
            & ((cohort["deathtime"] - cohort["admittime"]).dt.days <= 28)
        )
        cohort.loc[died_within_28d, "mortality_28d"] = 1

        cohort = cohort.reset_index(drop=True)
        self.log.info(
            f"  Cohort after ISS filter (before day-1 MODS exclusion): "
            f"{len(cohort):,} patients"
        )
        return cohort

    @staticmethod
    def _compute_iss_proxy(diag: pd.DataFrame) -> pd.DataFrame:
        """
        Compute an ISS proxy from ICD-10 codes.

        The ISS proxy is defined as (number of distinct injured anatomical
        regions) × 5. A threshold of ISS proxy >= 9 is equivalent to
        requiring injury in at least 2 distinct body regions.

        Also extracts a binary chest AIS indicator (any S2* code).
        """
        def _injury_regions(codes: pd.Series) -> int:
            """Count distinct anatomical regions from ICD-10 codes."""
            regions = set()
            for code in codes:
                code = str(code).upper().strip()
                if code.startswith("S0"):
                    regions.add("head")
                elif code.startswith("S1"):
                    regions.add("neck")
                elif code.startswith("S2"):
                    regions.add("thorax")
                elif code.startswith("S3"):
                    regions.add("abdomen")
                elif code.startswith(("S4", "S5", "S6")):
                    regions.add("upper_limb")
                elif code.startswith(("S7", "S8", "S9")):
                    regions.add("lower_limb")
                elif code.startswith("T"):
                    regions.add("external")
            return len(regions)

        def _has_chest_injury(codes: pd.Series) -> int:
            """Return 1 if any code indicates thoracic injury."""
            return int(any(str(c).upper().startswith("S2") for c in codes))

        iss_df = (
            diag.groupby("hadm_id")["icd_code"]
            .agg(
                iss_proxy=lambda x: _injury_regions(x) * 5,
                chest_ais_max=_has_chest_injury,
            )
            .reset_index()
        )
        return iss_df


# =============================================================================
# 4.  FEATURE ENGINEERING
# =============================================================================
class FeatureEngineer:
    """
    Construct time-series tensors, static features, and derived variables.

    All preprocessing statistics (imputation values, z-score parameters)
    are fit exclusively on the training split and applied unchanged to
    the early-stopping-validation and test splits. This prevents any form
    of cross-split information leakage.
    """

    def __init__(self, cfg: PipelineConfig, logger: logging.Logger):
        self.cfg = cfg
        self.log = logger
        self.fitted = False

        # Statistics fit on training data
        self.train_medians: Dict[str, Dict[int, float]] = {}
        self.train_mean: Optional[np.ndarray] = None
        self.train_std: Optional[np.ndarray] = None
        self.static_mean: Optional[np.ndarray] = None
        self.static_std: Optional[np.ndarray] = None

        # MICE imputer (fit on training set only)
        self.mice_imputer: Optional[IterativeImputer] = None
        self.mice_valid_cols = None

        # Item ID to variable name mappings
        self._chart_id_map = {
            220045: "heart_rate", 220179: "sbp", 220180: "dbp",
            220052: "map", 220210: "resp_rate", 220277: "spo2",
            223761: "temperature", 223900: "gcs_total", 223835: "fio2",
            220621: "glucose",
        }
        self._lab_id_map = {
            50821: "pao2", 50818: "paco2", 50820: "ph",
            50813: "lactate", 50912: "creatinine", 50885: "bilirubin",
            51265: "platelet", 51301: "wbc", 51222: "hemoglobin",
            51108: "urine_out",
        }
        self._id_to_var = {**self._chart_id_map, **self._lab_id_map}

    # -------------------------------------------------------------------------
    # 4.1  Time-sliced event extraction
    # -------------------------------------------------------------------------
    def build_events(
        self,
        tables: Dict[str, pd.DataFrame],
        cohort: pd.DataFrame,
        max_hours: Optional[float] = None,
    ) -> pd.DataFrame:
        """
        Extract physiological measurements and bin them into 4-hour slices.

        max_hours=None  -> predictor events, [0, obs_hours) only.
        max_hours=H     -> label events, [0, H); used ONLY to compute the
                           outcome, never as model input.

        Returns a DataFrame with columns:
            stay_id, charttime, intime, hours_in, slice_idx, variable, valuenum
        """
        is_predictor = max_hours is None
        horizon = float(self.cfg.obs_hours if is_predictor else max_hours)
        self.log.info(
            f"Building {'predictor' if is_predictor else 'outcome-label'} "
            f"events, window [0, {horizon:.0f}h)..."
        )
        ce = tables["chartevents"]
        le = tables["labevents"]
        icu = tables["icustays"]

        valid_stay_ids = set(cohort["stay_id"].astype(int))
        icu_ref = icu[["stay_id", "intime"]].copy()
        icu_ref["intime"] = pd.to_datetime(icu_ref["intime"])

        def _process_events(
            df: pd.DataFrame, source_name: str
        ) -> pd.DataFrame:
            """Extract, align, and slice events from a single source table."""
            sub = df[df["stay_id"].isin(valid_stay_ids)].copy()
            if len(sub) == 0:
                return pd.DataFrame(
                    columns=["stay_id", "charttime", "intime",
                             "hours_in", "slice_idx", "variable", "valuenum"]
                )
            sub["charttime"] = pd.to_datetime(sub["charttime"])
            sub = sub.merge(icu_ref, on="stay_id", how="left")
            sub["hours_in"] = (
                (sub["charttime"] - sub["intime"]).dt.total_seconds() / 3600.0
            )
            # Half-open window: an event at exactly obs_hours belongs to the
            # outcome period, not to the predictors.
            sub = sub[
                (sub["hours_in"] >= 0) & (sub["hours_in"] < horizon)
            ].copy()
            sub["slice_idx"] = (
                (sub["hours_in"] // self.cfg.slice_hours)
                .astype("Int64")
                .clip(0, self.cfg.n_slices - 1)
            )
            sub["variable"] = sub["itemid"].map(self._id_to_var)
            sub = sub.dropna(subset=["variable", "valuenum"])
            sub["stay_id"] = sub["stay_id"].astype(int)
            return sub[
                ["stay_id", "charttime", "intime", "hours_in",
                 "slice_idx", "variable", "valuenum"]
            ]

        chart_events = _process_events(ce, "chartevents")
        lab_events = _process_events(le, "labevents")
        events = pd.concat([chart_events, lab_events], ignore_index=True)

        self.log.info(
            f"  Extracted {len(events):,} events across "
            f"{events['stay_id'].nunique():,} stays"
        )
        return events

    # -------------------------------------------------------------------------
    # 4.2  MODS label computation
    # -------------------------------------------------------------------------
    def compute_mods(
        self, label_events: pd.DataFrame, cohort: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Define MODS as >= 2 organ failures on the SAME ICU day (24-h block
        from ICU admission), on any day in the outcome window.

        label_events must cover [0, outcome_end_hours). Passing the
        predictor events (truncated at obs_hours) would silently compute the
        label from the predictor window only; this is checked below.

        Outcome window : ICU days obs_days+1 .. 7 (no overlap with predictors).
        Exclusion      : MODS on any ICU day 1 .. obs_days (already present at
                         prediction time, so not an incident outcome).
        """
        first_day, last_day = self.cfg.outcome_days
        self.log.info(
            f"Computing MODS labels: predictors [0, {self.cfg.obs_hours}h), "
            f"outcome ICU days {first_day}-{last_day} "
            f"[{self.cfg.obs_hours}h, {self.cfg.outcome_end_hours}h)..."
        )
        max_h = float(label_events["hours_in"].max()) if len(label_events) else 0.0
        if max_h < self.cfg.obs_hours:
            raise ValueError(
                f"label_events end at {max_h:.1f}h, inside the observation "
                f"window; the outcome would be computed from predictor data. "
                f"Build them with build_events(..., max_hours=outcome_end_hours)."
            )
        ev = label_events.copy()
        ev["icu_day"] = (
            ((ev["charttime"] - ev["intime"]).dt.total_seconds() / 86400.0)
            .clip(lower=0)
            .astype(int)
            + 1
        )

        def _sofa_organ_failures(grp: pd.DataFrame) -> int:
            """
            Count organ failures using SOFA criteria.
            Returns 1 if >= 2 organ failures are present, else 0.
            """
            def _safe_mean(var: str) -> float:
                vals = grp[grp["variable"] == var]["valuenum"]
                return float(vals.mean()) if len(vals) > 0 else np.nan

            pao2 = _safe_mean("pao2")
            fio2 = _safe_mean("fio2")
            creatinine = _safe_mean("creatinine")
            bilirubin = _safe_mean("bilirubin")
            platelets = _safe_mean("platelet")
            map_val = _safe_mean("map")
            gcs = _safe_mean("gcs_total")

            failures = 0
            # Respiratory
            if (not np.isnan(pao2)) and (not np.isnan(fio2)):
                if (pao2 / max(fio2 / 100.0, 0.21)) < 300:
                    failures += 1
            # Renal
            if (not np.isnan(creatinine)) and creatinine >= 2.0:
                failures += 1
            # Hepatic
            if (not np.isnan(bilirubin)) and bilirubin >= 2.0:
                failures += 1
            # Coagulation
            if (not np.isnan(platelets)) and platelets < 100:
                failures += 1
            # Cardiovascular
            if (not np.isnan(map_val)) and map_val < 70:
                failures += 1
            # Neurologic
            if (not np.isnan(gcs)) and gcs < 13:
                failures += 1

            return int(failures >= 2)

        ev = ev[ev["stay_id"].isin(set(cohort["stay_id"].astype(int)))]

        # Incident MODS: outcome days only (strictly after the predictor window)
        outcome_ev = ev[ev["icu_day"].between(first_day, last_day)]
        mods_map: Dict[int, int] = {}
        for (sid, _), grp in outcome_ev.groupby(["stay_id", "icu_day"]):
            if _sofa_organ_failures(grp):
                mods_map[int(sid)] = 1

        # Prevalent MODS: any day inside the predictor window (exclude them)
        obs_ev = ev[ev["icu_day"].between(1, self.cfg.obs_days)]
        pre_existing: Dict[int, bool] = {}
        for (sid, _), grp in obs_ev.groupby(["stay_id", "icu_day"]):
            if _sofa_organ_failures(grp):
                pre_existing[int(sid)] = True

        cohort = cohort.copy()
        cohort["mods_label"] = (
            cohort["stay_id"].map(mods_map).fillna(0).astype(int)
        )
        pre_mask = cohort["stay_id"].isin(pre_existing)
        n_excluded = int(pre_mask.sum())
        cohort = cohort[~pre_mask].reset_index(drop=True)

        self.log.info(
            f"  Excluded {n_excluded:,} patients with MODS on ICU day(s) "
            f"1-{self.cfg.obs_days} (prevalent at prediction time)"
        )
        self.log.info(
            f"  Final cohort: {len(cohort):,} patients | "
            f"MODS+ = {cohort['mods_label'].sum():,} "
            f"({cohort['mods_label'].mean():.1%}) | "
            f"Mort+ = {cohort['mortality_28d'].sum():,} "
            f"({cohort['mortality_28d'].mean():.1%})"
        )
        return cohort

    # -------------------------------------------------------------------------
    # 4.3  Intervention flags
    # -------------------------------------------------------------------------
    def build_interventions(
        self, tables: Dict[str, pd.DataFrame], cohort: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Build time-sliced binary intervention flags.

        Interventions are assumed to persist for 4 hours from their start
        time. Each intervention is binned into the corresponding 4-hour
        slice(s).
        """
        self.log.info("Building intervention flags...")
        proc = tables["procedureevents"]
        inp = tables["inputevents"]
        icu = tables["icustays"]

        icu_ref = icu[["stay_id", "intime"]].copy()
        icu_ref["intime"] = pd.to_datetime(icu_ref["intime"])

        def _slice_intervention(
            df: pd.DataFrame, var_name: str, item_ids: set
        ) -> pd.DataFrame:
            """Extract and slice a specific intervention across time windows."""
            sub = df[df["itemid"].isin(item_ids)].copy()
            if len(sub) == 0:
                return pd.DataFrame(
                    columns=["stay_id", "slice_idx", "variable", "value"]
                )
            sub["starttime"] = pd.to_datetime(sub["starttime"])
            sub = sub.merge(icu_ref, on="stay_id", how="left")
            sub["hours_start"] = (
                (sub["starttime"] - sub["intime"]).dt.total_seconds() / 3600.0
            )

            rows = []
            for _, row in sub.iterrows():
                h_start = max(0.0, row["hours_start"])
                h_end = min(float(self.cfg.obs_hours), h_start + 4.0)
                slice_start = int(h_start // self.cfg.slice_hours)
                slice_end = min(
                    int(h_end // self.cfg.slice_hours) + 1,
                    self.cfg.n_slices
                )
                for sl in range(slice_start, slice_end):
                    rows.append({
                        "stay_id": int(row["stay_id"]),
                        "slice_idx": sl,
                        "variable": var_name,
                        "value": 1,
                    })
            if not rows:
                return pd.DataFrame(
                    columns=["stay_id", "slice_idx", "variable", "value"]
                )
            return pd.DataFrame(rows)

        mv = _slice_intervention(
            proc, "mechanical_ventilation", {225792, 225794}
        )
        rrt = _slice_intervention(
            proc, "renal_replacement", {225441, 229268, 225158}
        )
        vaso = _slice_intervention(
            inp, "vasopressor",
            {221906, 221749, 221662, 222315, 221986, 229617}
        )

        interventions = pd.concat([mv, rrt, vaso], ignore_index=True)
        self.log.info(f"  Built {len(interventions):,} intervention-slice entries")
        return interventions

    # -------------------------------------------------------------------------
    # 4.4  Extended static features (first-24h only)
    # -------------------------------------------------------------------------
    def build_extended_static(
        self,
        tables: Dict[str, pd.DataFrame],
        cohort: pd.DataFrame,
        events: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Compute extended static predictors from first-24h data.

        All features are restricted to the first 24 hours after ICU
        admission to avoid using future information. If `events` is
        provided, it is used for SAPS-II computation; otherwise a
        temporary event tensor is built internally.
        """
        self.log.info("Building extended static features (first 24h only)...")
        ce = tables["chartevents"]
        proc = tables["procedureevents"]
        inp = tables["inputevents"]
        icu = tables["icustays"]

        icu_ref = icu[["stay_id", "intime"]].copy()
        icu_ref["intime"] = pd.to_datetime(icu_ref["intime"])

        def _restrict_to_first_24h(
            df: pd.DataFrame, time_col: str
        ) -> pd.DataFrame:
            """Keep only rows within the first 24 hours after ICU admission."""
            df = df.copy()
            df[time_col] = pd.to_datetime(df[time_col])
            df = df.merge(icu_ref, on="stay_id", how="left")
            df["hours_in"] = (
                (df[time_col] - df["intime"]).dt.total_seconds() / 3600.0
            )
            return df[df["hours_in"].between(0, 24)]

        # Weight median (first 24h)
        wt_items = {224639, 226512, 226531}
        wt_data = ce[
            ce["itemid"].isin(wt_items)
            & ce["valuenum"].between(20, 400)
        ].copy()
        wt_data["stay_id"] = wt_data["stay_id"].astype(int)
        wt_data = _restrict_to_first_24h(wt_data, "charttime")
        wt_map = (
            wt_data.groupby("stay_id")["valuenum"]
            .median()
            .rename("weight_median")
            .reset_index()
        )

        # Platelet minimum (first 24h)
        plt_data = ce[ce["itemid"] == 51265].copy()
        plt_data["stay_id"] = plt_data["stay_id"].astype(int)
        plt_data = _restrict_to_first_24h(plt_data, "charttime")
        plt_map = (
            plt_data.groupby("stay_id")["valuenum"]
            .min()
            .rename("platelet_min_first24h")
            .reset_index()
        )

        # Procedure-based binary flags (first 24h)
        proc_24 = _restrict_to_first_24h(proc, "starttime")
        proc_24["stay_id"] = proc_24["stay_id"].astype(int)

        mv_flag = (
            proc_24[proc_24["itemid"].isin({225792, 225794})]
            .groupby("stay_id").size().gt(0)
            .astype(int).rename("mechvent_first24h").reset_index()
        )
        il_flag = (
            proc_24[proc_24["itemid"].isin({227719, 225752, 228169})]
            .groupby("stay_id").size().gt(0)
            .astype(int).rename("invasive_line_first24h").reset_index()
        )

        # Vasopressor flag (first 24h)
        inp_24 = _restrict_to_first_24h(inp, "starttime")
        inp_24["stay_id"] = inp_24["stay_id"].astype(int)
        vaso_flag = (
            inp_24[inp_24["itemid"].isin(
                {221906, 221749, 221662, 222315, 221986}
            )]
            .groupby("stay_id").size().gt(0)
            .astype(int).rename("vasopressor_first24h").reset_index()
        )

        # SAPS-II proxy (first 24h)
        if events is None:
            events = self.build_events(tables, cohort)
        ev_24 = events[events["hours_in"] < 24].copy()
        saps2_map = self._compute_saps2_proxy(ev_24)

        # Merge all extended static features
        ext = cohort[["stay_id"]].copy()
        for df_part in [wt_map, plt_map, mv_flag, vaso_flag, il_flag, saps2_map]:
            if len(df_part) > 0:
                ext = ext.merge(df_part, on="stay_id", how="left")

        fill_cols = [
            "weight_median", "platelet_min_first24h", "mechvent_first24h",
            "vasopressor_first24h", "invasive_line_first24h", "saps2_proxy",
        ]
        for col in fill_cols:
            if col not in ext.columns:
                ext[col] = 0.0
            ext[col] = ext[col].fillna(0.0)

        self.log.info(f"  Extended static features: {ext.shape[1] - 1} variables")
        return ext

    @staticmethod
    def _compute_saps2_proxy(events_24h: pd.DataFrame) -> pd.DataFrame:
        """
        Compute a SAPS-II proxy score from first-24h physiological data.

        This is a simplified mapping based on the most abnormal value
        within the first 24 hours for each physiological variable.
        """
        if len(events_24h) == 0:
            return pd.DataFrame(columns=["stay_id", "saps2_proxy"])

        def _score_for_stay(grp: pd.DataFrame) -> float:
            def _val(var: str) -> float:
                vals = grp[grp["variable"] == var]["valuenum"]
                return float(vals.mean()) if len(vals) > 0 else np.nan

            hr = _val("heart_rate")
            sbp = _val("sbp")
            temp = _val("temperature")
            gcs = _val("gcs_total")
            bili = _val("bilirubin")
            wbc = _val("wbc")
            pao2 = _val("pao2")
            fio2 = _val("fio2")
            cr = _val("creatinine")

            score = 0.0
            if not np.isnan(hr):
                if hr < 40:
                    score += 11
                elif hr >= 160:
                    score += 7
                elif hr >= 120:
                    score += 4
                elif hr >= 70:
                    score += 0
                else:
                    score += 2
            if not np.isnan(sbp):
                if sbp < 70:
                    score += 13
                elif sbp < 100:
                    score += 5
                elif sbp >= 200:
                    score += 2
            if not np.isnan(temp) and temp >= 39.0:
                score += 3
            if not np.isnan(gcs):
                if gcs < 6:
                    score += 26
                elif gcs < 9:
                    score += 13
                elif gcs < 11:
                    score += 7
                elif gcs < 14:
                    score += 5
            if not np.isnan(bili):
                if bili >= 6.0:
                    score += 9
                elif bili >= 4.0:
                    score += 4
            if not np.isnan(wbc):
                if wbc < 1.0:
                    score += 12
                elif wbc >= 20.0:
                    score += 3
            if (not np.isnan(pao2)) and (not np.isnan(fio2)):
                pf_ratio = pao2 / max(fio2 / 100.0, 0.21)
                if pf_ratio < 100:
                    score += 11
                elif pf_ratio < 200:
                    score += 9
                else:
                    score += 6
            if not np.isnan(cr):
                if cr >= 3.5:
                    score += 10
                elif cr >= 1.2:
                    score += 4
            return score

        scores = events_24h.groupby("stay_id").apply(_score_for_stay)
        return scores.rename("saps2_proxy").reset_index()

    # -------------------------------------------------------------------------
    # 4.5  Tensor construction
    # -------------------------------------------------------------------------
    def build_tensor(
        self,
        cohort: pd.DataFrame,
        events: pd.DataFrame,
        interventions: pd.DataFrame,
        static_ext: pd.DataFrame,
        fit: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """
        Construct (N, n_slices, raw_feature_dim) raw tensor and (N, n_static)
        static feature matrix.

        Parameters
        ----------
        fit : bool
            If True, imputation models and z-score statistics are
            (re-)estimated from the provided data. Must ONLY be True
            for the training split. For validation and test splits,
            use fit=False to apply previously fitted statistics.

        Returns
        -------
        X_time : np.ndarray, shape (N, n_slices, raw_feature_dim)
            Standardised time-series tensor.
        X_static : np.ndarray, shape (N, n_static)
            Standardised static feature matrix.
        meta : pd.DataFrame
            DataFrame with stay_id, mods_label, mortality_28d.
        """
        cfg = self.cfg
        phys = cfg.phys_names
        interv_names = cfg.intervention_names
        n_phys = cfg.n_phys
        n_interv = cfg.n_interv
        n_slices = cfg.n_slices
        n_feat = cfg.raw_feature_dim
        N = len(cohort)

        if N == 0:
            raise ValueError(
                "build_tensor received an empty cohort split. "
                "Check the split fractions or cohort filtering."
            )

        sid_to_idx = {
            int(s): i for i, s in enumerate(cohort["stay_id"].astype(int))
        }

        # Initialise tensor with NaN
        X = np.full((N, n_slices, n_feat), np.nan, dtype=np.float32)
        # Missingness indicators default to 1 (missing)
        X[:, :, n_phys:2 * n_phys] = 1.0

        # Fill raw physiology values (median aggregation per slice)
        phys_events = events[events["variable"].isin(phys)]
        grp = (
            phys_events.groupby(["stay_id", "slice_idx", "variable"])["valuenum"]
            .median()
            .reset_index()
        )
        for _, row in grp.iterrows():
            sid = int(row["stay_id"])
            sl = int(row["slice_idx"])
            if sid not in sid_to_idx or sl >= n_slices:
                continue
            var = row["variable"]
            if var not in phys:
                continue
            pi = sid_to_idx[sid]
            j = phys.index(var)
            X[pi, sl, j] = float(row["valuenum"])
            X[pi, sl, n_phys + j] = 0.0  # Mark as observed

        # Fill intervention flags
        if len(interventions) > 0:
            iv_grp = (
                interventions.groupby(["stay_id", "slice_idx", "variable"])["value"]
                .max()
                .reset_index()
            )
            iv_offset = 2 * n_phys
            for _, row in iv_grp.iterrows():
                sid = int(row["stay_id"])
                sl = int(row["slice_idx"])
                if sid not in sid_to_idx or sl >= n_slices:
                    continue
                if row["variable"] not in interv_names:
                    continue
                pi = sid_to_idx[sid]
                k = interv_names.index(row["variable"])
                X[pi, sl, iv_offset + k] = float(row["value"]) if not pd.isna(row["value"]) else 0.0

        # MICE imputation (fit on training set only)
        if fit:
            self._fit_mice_imputer(X, phys)
        if self.mice_imputer is not None:
            X = self._apply_mice_imputer(X, phys)

        # LOCF with variable-specific carry-forward limits
        is_vital = [v in cfg.vital_names for v in phys]
        for pi in range(N):
            for j in range(n_phys):
                series = X[pi, :, j].copy()
                if np.isnan(series).all():
                    continue
                last_valid = np.nan
                carry_count = 0
                max_locf = 3 if is_vital[j] else 1
                for t in range(len(series)):
                    if not np.isnan(series[t]):
                        last_valid = series[t]
                        carry_count = 0
                    elif not np.isnan(last_valid) and carry_count < max_locf:
                        series[t] = last_valid
                        carry_count += 1
                    else:
                        carry_count += 1
                X[pi, :, j] = series

        # Training median fallback for any remaining NaNs
        if fit:
            self.train_medians = {}
            for j, var in enumerate(phys):
                self.train_medians[var] = {}
                for sl in range(n_slices):
                    vals = X[:, sl, j]
                    valid = vals[~np.isnan(vals)]
                    self.train_medians[var][sl] = (
                        float(np.median(valid)) if len(valid) > 0 else 0.0
                    )
            self.fitted = True

        if not self.fitted:
            raise RuntimeError(
                "FeatureEngineer statistics have not been fit. "
                "Call build_tensor(..., fit=True) on the training split first."
            )

        for j, var in enumerate(phys):
            for sl in range(n_slices):
                mask = np.isnan(X[:, sl, j])
                if mask.any():
                    X[mask, sl, j] = self.train_medians.get(var, {}).get(sl, 0.0)

        # Derived features: rate of change, rolling min/max
        roc_offset = 2 * n_phys + n_interv
        rmin_offset = roc_offset + n_phys
        rmax_offset = rmin_offset + n_phys

        X[:, 1:, roc_offset:roc_offset + n_phys] = (
            X[:, 1:, :n_phys] - X[:, :-1, :n_phys]
        )
        X[:, 0, roc_offset:roc_offset + n_phys] = 0.0

        for sl in range(n_slices):
            lo = max(0, sl - 2)
            window = X[:, lo:sl + 1, :n_phys]
            X[:, sl, rmin_offset:rmin_offset + n_phys] = window.min(axis=1)
            X[:, sl, rmax_offset:rmax_offset + n_phys] = window.max(axis=1)

        # Z-score standardisation (fit on training set only)
        if fit:
            flat = X.reshape(-1, n_feat)
            self.train_mean = np.nanmean(flat, axis=0)
            self.train_std = np.nanstd(flat, axis=0) + 1e-8
            # Do not standardise binary features
            binary_cols = (
                list(range(n_phys, 2 * n_phys))
                + list(range(2 * n_phys, 2 * n_phys + n_interv))
            )
            self.train_mean[binary_cols] = 0.0
            self.train_std[binary_cols] = 1.0

        if self.train_mean is None or self.train_std is None:
            raise RuntimeError(
                "Z-score statistics not fit. "
                "Call build_tensor(..., fit=True) on training split first."
            )

        X = (X - self.train_mean) / self.train_std
        X = np.nan_to_num(X, nan=0.0).astype(np.float32)

        # Static features
        base_cols = cfg.static_base
        ext_cols = cfg.static_ext
        Xs_base = cohort[base_cols].fillna(0).values.astype(np.float32)
        merged = cohort[["stay_id"]].merge(static_ext, on="stay_id", how="left")
        Xs_ext = merged[ext_cols].fillna(0).values.astype(np.float32)
        Xs = np.column_stack([Xs_base, Xs_ext])

        if fit:
            self.static_mean = Xs.mean(axis=0)
            self.static_std = Xs.std(axis=0) + 1e-8

        if self.static_mean is None or self.static_std is None:
            raise RuntimeError(
                "Static feature statistics not fit. "
                "Call build_tensor(..., fit=True) on training split first."
            )

        Xs = ((Xs - self.static_mean) / self.static_std).astype(np.float32)

        meta = cohort[["stay_id", "mods_label", "mortality_28d"]].reset_index(drop=True)
        self.log.info(
            f"  Tensor built: N={N} | X_time={X.shape} | X_static={Xs.shape}"
        )
        return X, Xs, meta

    # def _fit_mice_imputer(
    #     self, X: np.ndarray, phys_vars: List[str]
    # ) -> None:
    #     """
    #     Fit MICE imputer on the raw physiology channels of the training tensor.

    #     The imputer uses KNN regression as the base estimator and is fit
    #     on a flattened view of the training data (all time slices pooled).
    #     """
    #     n_phys = len(phys_vars)
    #     N, T, _ = X.shape
    #     phys_data = X[:, :, :n_phys].reshape(N * T, n_phys)

    #     # Only fit if there are missing values
    #     if not np.isnan(phys_data).any():
    #         self.log.info("  MICE: no missing values in training phys data, skipping.")
    #         self.mice_imputer = None
    #         return

    #     self.log.info(
    #         f"  Fitting MICE imputer on {phys_data.shape[0]} training samples..."
    #     )
    #     self.mice_imputer = IterativeImputer(
    #         estimator=KNeighborsRegressor(
    #             n_neighbors=self.cfg.mice_n_neighbors
    #         ),
    #         max_iter=self.cfg.mice_max_iter,
    #         random_state=self.cfg.seed,
    #         verbose=0,
    #     )
    #     self.mice_imputer.fit(phys_data)
    #     self.log.info("  MICE imputer fitted.")

    # def _apply_mice_imputer(
    #     self, X: np.ndarray, phys_vars: List[str]
    # ) -> np.ndarray:
    #     """
    #     Apply the pre-fitted MICE imputer to the physiology channels.

    #     The imputer is applied slice-by-slice to preserve the temporal
    #     structure. After imputation, the missingness indicators are
    #     updated accordingly.
    #     """
    #     if self.mice_imputer is None:
    #         return X

    #     n_phys = len(phys_vars)
    #     N, T, _ = X.shape

    #     for t in range(T):
    #         phys_slice = X[:, t, :n_phys].copy()
    #         was_missing = np.isnan(phys_slice)
    #         if not was_missing.any():
    #             continue
    #         phys_imputed = self.mice_imputer.transform(phys_slice)
    #         X[:, t, :n_phys] = phys_imputed
    #         # Update missingness indicators: 0 = observed after imputation
    #         for j in range(n_phys):
    #             X[was_missing[:, j], t, n_phys + j] = 0.0

    #     return X

    def _fit_mice_imputer(
    self, X: np.ndarray, phys_vars: List[str]
    ) -> None:
        """
        Fit MICE imputer on the raw physiology channels of the training tensor.

        Columns that are entirely NaN in the training data are skipped because
        they contain no information for the imputer. Their missing values will
        be filled later by the median fallback.
        """
        n_phys = len(phys_vars)
        N, T, _ = X.shape
        phys_data = X[:, :, :n_phys].reshape(N * T, n_phys)

        # Identify columns that are completely missing (all NaN)
        self.mice_valid_cols = ~np.isnan(phys_data).all(axis=0)
        n_valid = self.mice_valid_cols.sum()

        if n_valid == 0:
            self.log.info("  MICE: all phys columns entirely NaN in training, skipping.")
            self.mice_imputer = None
            return

        if n_valid < n_phys:
            skipped_vars = [phys_vars[i] for i in range(n_phys) if not self.mice_valid_cols[i]]
            self.log.info(
                f"  MICE: skipping {n_phys - n_valid} entirely missing columns: {skipped_vars}"
            )

        # Fit imputer only on columns with at least one observed value
        phys_data_valid = phys_data[:, self.mice_valid_cols]
        if not np.isnan(phys_data_valid).any():
            self.log.info("  MICE: no missing values in valid training phys data, skipping.")
            self.mice_imputer = None
            return

        self.log.info(
            f"  Fitting MICE imputer on {phys_data_valid.shape[0]} training samples "
            f"({n_valid} valid features)..."
        )
        self.mice_imputer = IterativeImputer(
            estimator=KNeighborsRegressor(
                n_neighbors=self.cfg.mice_n_neighbors
            ),
            max_iter=self.cfg.mice_max_iter,
            random_state=self.cfg.seed,
            verbose=0,
        )
        self.mice_imputer.fit(phys_data_valid)
        self.log.info("  MICE imputer fitted.")

    def _apply_mice_imputer(
        self, X: np.ndarray, phys_vars: List[str]
    ) -> np.ndarray:
        """
        Apply the pre-fitted MICE imputer to the physiology channels.

        The imputer was fitted only on valid (non-all-NaN) columns. Missing columns
        are imputed using the training-set median later.
        """
        if self.mice_imputer is None:
            return X

        n_phys = len(phys_vars)
        N, T, _ = X.shape

        for t in range(T):
            phys_slice = X[:, t, :n_phys].copy()
            # Extract only the columns that were used during MICE fitting
            phys_slice_valid = phys_slice[:, self.mice_valid_cols]
            was_missing_valid = np.isnan(phys_slice_valid)

            if not was_missing_valid.any():
                continue

            phys_imputed_valid = self.mice_imputer.transform(phys_slice_valid)

            # Place the imputed values back into the full slice
            phys_slice[:, self.mice_valid_cols] = phys_imputed_valid
            X[:, t, :n_phys] = phys_slice

            # Update missingness indicators for the columns that were imputed
            for idx, j in enumerate(np.where(self.mice_valid_cols)[0]):
                X[was_missing_valid[:, idx], t, n_phys + j] = 0.0

        return X

    # -------------------------------------------------------------------------
    # 4.6  Severity baselines
    # -------------------------------------------------------------------------
    def compute_severity_baselines(
        self, events: pd.DataFrame, cohort: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Compute baseline severity scores (SOFA-24h) for comparison.

        These scores use only first-24h data and serve as fair,
        non-leaking baselines against which the hybrid model is compared.
        """
        self.log.info("Computing severity baselines (SOFA-24h)...")
        ev = events.copy()
        ev["icu_day"] = (
            ((ev["charttime"] - ev["intime"]).dt.total_seconds() / 86400.0)
            .clip(lower=0).astype(int) + 1
        )
        day1 = ev[ev["icu_day"] == 1]

        def _sofa_score(grp: pd.DataFrame) -> int:
            def _val(var: str) -> float:
                vals = grp[grp["variable"] == var]["valuenum"]
                return float(vals.mean()) if len(vals) > 0 else np.nan

            pao2 = _val("pao2")
            fio2 = _val("fio2")
            cr = _val("creatinine")
            bili = _val("bilirubin")
            plt_ = _val("platelet")
            mp = _val("map")
            gcs = _val("gcs_total")

            score = 0
            if (not np.isnan(pao2)) and (not np.isnan(fio2)):
                score += int((pao2 / max(fio2 / 100.0, 0.21)) < 300)
            score += int(cr >= 2.0) if not np.isnan(cr) else 0
            score += int(bili >= 2.0) if not np.isnan(bili) else 0
            score += int(plt_ < 100) if not np.isnan(plt_) else 0
            score += int(mp < 70) if not np.isnan(mp) else 0
            score += int(gcs < 13) if not np.isnan(gcs) else 0
            return score

        sofa_map: Dict[int, int] = {}
        for (sid, _), grp in day1.groupby(["stay_id", "icu_day"]):
            sofa_map[int(sid)] = _sofa_score(grp)

        sev = cohort[["stay_id", "iss_proxy", "chest_ais_max"]].copy()
        sev["sofa_24h"] = sev["stay_id"].map(sofa_map).fillna(0).astype(int)
        self.log.info(f"  SOFA-24h computed for {len(sev):,} patients")
        return sev


# =============================================================================
# 5.  THREE-WAY SPLIT BY DE-IDENTIFIED ADMISSION YEAR
# =============================================================================
def split_cohort_three_way(
    df: pd.DataFrame,
    train_frac: float,
    stopval_frac: float,
    logger: Optional[logging.Logger] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split by de-identified ICU admission year.

    The split ensures that:
        - The training set contains the earliest admissions.
        - The early-stopping-validation set contains intermediate admissions.
        - The test set contains the most recent admissions.

    This temporal structure mimics prospective validation and prevents
    optimistic bias from random cross-validation in the presence of
    temporal distribution shifts.
    """
    if train_frac + stopval_frac >= 1.0:
        raise ValueError(
            "train_frac + stopval_frac must be < 1.0 to leave room for a test set."
        )

    df_sorted = df.sort_values(["split_year", "stay_id"]).reset_index(drop=True)
    n_total = len(df_sorted)
    n_train = int(round(n_total * train_frac))
    n_stopval = int(round(n_total * stopval_frac))

    # Ensure at least one sample in each split
    n_train = max(1, min(n_train, n_total - 2))
    n_stopval = max(1, min(n_stopval, n_total - n_train - 1))

    train = df_sorted.iloc[:n_train].reset_index(drop=True)
    stopval = df_sorted.iloc[n_train:n_train + n_stopval].reset_index(drop=True)
    test = df_sorted.iloc[n_train + n_stopval:].reset_index(drop=True)

    if logger:
        logger.info(
            f"Split by de-identified admission year: "
            f"Train={len(train)} ({len(train) / n_total:.1%}) | "
            f"Stop-Val={len(stopval)} ({len(stopval) / n_total:.1%}) | "
            f"Test={len(test)} ({len(test) / n_total:.1%})"
        )
        for name, part in [("Train", train), ("Stop-Val", stopval), ("Test", test)]:
            logger.info(
                f"  {name}: years {part['split_year'].min()}-{part['split_year'].max()} | "
                f"MODS+ = {part['mods_label'].sum()}/{len(part)} "
                f"({part['mods_label'].mean():.1%}) | "
                f"Mort+ = {part['mortality_28d'].sum()}/{len(part)} "
                f"({part['mortality_28d'].mean():.1%})"
            )

    return train, stopval, test


# =============================================================================
# 6.  LINEAR-GAUSSIAN DYNAMIC BAYESIAN NETWORK
# =============================================================================
class LinearGaussianDBN:
    """
    Linear-Gaussian 2-timeslice Dynamic Bayesian Network.

    Models the transition dynamics p(X_{t+1} | X_t) using Lasso-regularised
    linear regression for each physiological variable. Extracts probabilistic
    features (prediction, residual, predictive std) for downstream use.
    """

    def __init__(self, cfg: PipelineConfig, logger: logging.Logger):
        self.cfg = cfg
        self.log = logger
        self.var_names: List[str] = []
        self.models: Dict[str, Dict[str, Any]] = {}
        self.active_vars: List[int] = []
        self.fitted = False

    def fit(self, X_time: np.ndarray, var_names: List[str]) -> "LinearGaussianDBN":
        """
        Fit Lasso-regularised OLS for each variable on training data.

        Parameters
        ----------
        X_time : np.ndarray, shape (N, n_slices, n_features)
            Training time-series tensor (only physiology channels used).
        var_names : List[str]
            Names of the physiological variables.
        """
        self.var_names = var_names
        n_phys = len(var_names)

        # Extract transition pairs: (X_t, X_{t+1}) for all t
        Xt = X_time[:, :-1, :n_phys].reshape(-1, n_phys).astype(np.float64)
        Xt1 = X_time[:, 1:, :n_phys].reshape(-1, n_phys).astype(np.float64)

        self.log.info(
            f"  Fitting DBN on {n_phys} variables "
            f"({len(Xt):,} transitions, training set only)..."
        )

        for j, var in enumerate(var_names):
            y = Xt1[:, j]

            # Lasso for sparse parent selection
            lasso = LassoCV(
                cv=self.cfg.dbn_lasso_cv,
                max_iter=5000,
                n_jobs=-1,
                random_state=self.cfg.seed,
                alphas=np.logspace(-3, 1, self.cfg.dbn_lasso_alphas),
            )
            lasso.fit(Xt, y)

            # Select top-4 non-zero parents (or self-loop as fallback)
            coef_abs = np.abs(lasso.coef_)
            top4 = np.argsort(coef_abs)[::-1][:4]
            active = [i for i in top4 if coef_abs[i] > 1e-6]
            if not active:
                active = [j]  # Self-loop fallback

            # Fit OLS on selected parents
            ols = LinearRegression()
            ols.fit(Xt[:, active], y)
            residuals = y - ols.predict(Xt[:, active])

            self.models[var] = {
                "coef": ols.coef_,
                "intercept": float(ols.intercept_),
                "sigma": float(np.std(residuals)) + 1e-6,
                "parents": active,
            }

        self.fitted = True
        self.log.info(f"  DBN fitted: {len(self.models)} variable models")
        return self

    def validate(self, X_time: np.ndarray, label: str = "") -> float:
        """
        Compute normalised Mean Absolute Error (nMAE) on a dataset.

        This is a generic evaluation method. The caller is responsible for
        specifying whether the data is in-sample (training) or held-out
        (test). Only held-out nMAE supports generalisation claims.

        Parameters
        ----------
        X_time : np.ndarray
            Time-series tensor.
        label : str
            Descriptive label for logging (e.g., "train, in-sample").

        Returns
        -------
        nmae : float
            Normalised MAE averaged across all variables.
        """
        if not self.fitted:
            raise RuntimeError("DBN must be fit before validation.")

        n_phys = len(self.var_names)
        Xt = X_time[:, :-1, :n_phys].reshape(-1, n_phys).astype(np.float64)
        Xt1 = X_time[:, 1:, :n_phys].reshape(-1, n_phys).astype(np.float64)

        maes = []
        for j, var in enumerate(self.var_names):
            m = self.models[var]
            pred = Xt[:, m["parents"]] @ m["coef"] + m["intercept"]
            target_std = np.std(Xt1[:, j]) + 1e-6
            maes.append(np.mean(np.abs(pred - Xt1[:, j])) / target_std)

        nmae = float(np.mean(maes))
        tag = f" [{label}]" if label else ""
        self.log.info(f"  DBN nMAE{tag} = {nmae:.4f} (threshold={self.cfg.dbn_max_nmae})")

        if nmae > self.cfg.dbn_max_nmae:
            self.log.warning(
                f"  DBN nMAE{tag} exceeds threshold {self.cfg.dbn_max_nmae:.4f} — "
                f"interpret transition model quality with caution."
            )

        return nmae

    def select_informative_vars(
        self, X_time: np.ndarray, y_mods: np.ndarray
    ) -> List[int]:
        """
        Select variables whose DBN residuals carry information about MODS.

        Uses mutual information between mean absolute residual and MODS label,
        computed exclusively on training data.

        Returns
        -------
        active : List[int]
            Indices of variables passing the MI threshold.
        """
        threshold = self.cfg.dbn_mi_threshold
        n_phys = len(self.var_names)
        N, n_sl, _ = X_time.shape
        n_transitions = n_sl - 1
        active = []

        for j, var in enumerate(self.var_names):
            m = self.models[var]
            residuals = []
            for t in range(n_transitions):
                Xt = X_time[:, t, :n_phys]
                Xt1 = X_time[:, t + 1, :n_phys]
                pred = Xt[:, m["parents"]] @ m["coef"] + m["intercept"]
                residuals.append(np.abs(Xt1[:, j] - pred))

            mean_residual = np.stack(residuals, axis=1).mean(axis=1)

            # Discretise residuals for MI computation
            disc = KBinsDiscretizer(
                n_bins=5, encode="ordinal", strategy="quantile"
            )
            resid_bins = (
                disc.fit_transform(mean_residual.reshape(-1, 1))
                .ravel()
                .astype(int)
            )
            mi = mutual_info_score(y_mods.astype(int), resid_bins)

            if mi >= threshold:
                active.append(j)

        self.active_vars = active
        kept_names = [self.var_names[i] for i in active]
        self.log.info(
            f"  MI gate: retained {len(active)}/{n_phys} variables "
            f"(MI >= {threshold}): {kept_names}"
        )
        return active

    def extract_features(self, X_time: np.ndarray) -> np.ndarray:
        """
        Extract DBN probabilistic features for downstream modelling.

        For each transition t -> t+1 and each active variable, computes:
            - pred:   predicted value at t+1 given t
            - resid:  actual - predicted (prediction error)
            - sigma:  predictive standard deviation

        Returns
        -------
        dbn_features : np.ndarray, shape (N, n_slices-1, 3 * n_active)
        """
        if not self.fitted:
            raise RuntimeError("DBN must be fit before feature extraction.")

        n_phys = len(self.var_names)
        N, n_sl, _ = X_time.shape
        n_transitions = n_sl - 1

        vars_to_use = self.active_vars if self.active_vars else list(range(n_phys))
        n_active = len(vars_to_use)
        features = np.zeros((N, n_transitions, 3 * n_active), dtype=np.float32)

        for t in range(n_transitions):
            Xt = X_time[:, t, :n_phys]
            Xt1 = X_time[:, t + 1, :n_phys]

            for out_j, in_j in enumerate(vars_to_use):
                m = self.models[self.var_names[in_j]]
                pred = Xt[:, m["parents"]] @ m["coef"] + m["intercept"]

                features[:, t, out_j] = pred
                features[:, t, n_active + out_j] = Xt1[:, in_j] - pred
                features[:, t, 2 * n_active + out_j] = m["sigma"]

        return features


# =============================================================================
# 7.  DATASET & NEURAL NETWORK MODELS
# =============================================================================
class MODSDataset(Dataset):
    """PyTorch Dataset for the MODS prediction task."""

    def __init__(
        self,
        raw_time: np.ndarray,
        dbn_features: np.ndarray,
        static_features: np.ndarray,
        y_mods: np.ndarray,
        y_mort: np.ndarray,
    ):
        self.raw = torch.from_numpy(raw_time).float()
        self.dbn = torch.from_numpy(dbn_features).float()
        self.static = torch.from_numpy(static_features).float()
        self.y_mods = torch.from_numpy(y_mods).float()
        self.y_mort = torch.from_numpy(y_mort).float()

    def __len__(self) -> int:
        return len(self.y_mods)

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.raw[idx],
            self.dbn[idx],
            self.static[idx],
            self.y_mods[idx],
            self.y_mort[idx],
        )


class StaticMLP(nn.Module):
    """
    Multi-layer perceptron for static feature encoding.

    Uses LayerNorm + GELU activation + Dropout in each hidden layer.
    """

    def __init__(self, n_input: int, hidden_dims: List[int], dropout: float):
        super().__init__()
        layers = []
        d_in = n_input
        for h in hidden_dims:
            layers.extend([
                nn.Linear(d_in, h),
                nn.LayerNorm(h),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            d_in = h
        self.net = nn.Sequential(*layers)
        self.output_dim = d_in

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TemporalEncoder(nn.Module):
    """
    Pre-LayerNorm Transformer encoder for temporal sequences.

    Extracts both pooled representations and attention profiles for
    interpretability analysis.
    """

    def __init__(
        self,
        d_input: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        d_ff: int,
        n_positions: int,
        dropout: float,
    ):
        super().__init__()
        self.input_projection = nn.Linear(d_input, d_model)
        self.position_embedding = nn.Embedding(n_positions, d_model)
        self.encoder_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_ff,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            )
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.d_model = d_model

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Parameters
        ----------
        x : torch.Tensor, shape (B, T, d_input)
        return_attention : bool
            If True, returns the mean attention profile across layers.

        Returns
        -------
        pooled : torch.Tensor, shape (B, d_model)
            Mean-pooled representation across time.
        attention_profile : Optional[torch.Tensor], shape (B, T)
            Mean attention received by each time step (averaged across
            layers, heads, and query positions).
        """
        B, T, _ = x.shape
        positions = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.input_projection(x) + self.position_embedding(positions)

        attention_weights = []
        for layer in self.encoder_layers:
            # Manual forward pass to capture attention weights
            h_normed = layer.norm1(h)
            attn_output, attn_w = layer.self_attn(
                h_normed, h_normed, h_normed,
                need_weights=True,
                average_attn_weights=True,
            )
            h = h + layer.dropout1(attn_output)
            h = h + layer.dropout2(
                layer.linear2(
                    layer.dropout(
                        layer.activation(layer.linear1(layer.norm2(h)))
                    )
                )
            )
            attention_weights.append(attn_w)

        h = self.final_norm(h)
        pooled = h.mean(dim=1)

        if return_attention:
            # Average across layers -> (B, T) profile
            attn_profile = torch.stack(attention_weights, dim=0).mean(dim=0).mean(dim=1)
            return pooled, attn_profile

        return pooled, None


class FocalLoss(nn.Module):
    """
    Focal loss for binary classification with class imbalance.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    where p_t = p if y=1 else 1-p, and alpha_t = alpha if y=1 else 1-alpha.
    """

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        bce_loss = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )
        pt = torch.exp(-bce_loss)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal_loss = alpha_t * ((1 - pt) ** self.gamma) * bce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


class HybridModel(nn.Module):
    """
    Dual-stream DBN-Transformer with feature gating and multi-task heads.

    Architecture:
        Raw Stream:   raw_time -> TemporalEncoder -> d_model
        DBN Stream:   dbn_time -> TemporalEncoder -> d_model//2  (optional)
        Static:       static   -> StaticMLP        -> 32
        Fusion:       concat -> Feature Gate -> MODS head + Mortality head
    """

    def __init__(
        self,
        d_raw: int,
        d_dbn: int,
        n_static: int,
        cfg: PipelineConfig,
        use_dbn: bool = True,
        use_gate: bool = True,
    ):
        super().__init__()
        self.use_dbn = use_dbn
        self.use_gate = use_gate
        d_half = cfg.d_model // 2

        # Raw physiology encoder
        self.raw_encoder = TemporalEncoder(
            d_input=d_raw,
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            n_layers=cfg.n_layers,
            d_ff=cfg.d_ff,
            n_positions=cfg.n_slices,
            dropout=cfg.dropout,
        )

        # DBN feature encoder (optional)
        if use_dbn:
            self.dbn_encoder = TemporalEncoder(
                d_input=d_dbn,
                d_model=d_half,
                n_heads=max(1, cfg.n_heads // 2),
                n_layers=cfg.n_layers,
                d_ff=cfg.d_ff // 2,
                n_positions=cfg.n_slices - 1,
                dropout=cfg.dropout,
            )
        else:
            self.dbn_encoder = None

        # Static feature encoder
        self.static_encoder = StaticMLP(
            n_input=n_static,
            hidden_dims=cfg.static_hidden,
            dropout=cfg.dropout,
        )

        # Compute fused dimension
        fused_dim = cfg.d_model
        if use_dbn:
            fused_dim += d_half
        fused_dim += self.static_encoder.output_dim

        # Feature gating mechanism
        if use_gate:
            self.gate = nn.Sequential(
                nn.Linear(fused_dim, fused_dim),
                nn.Sigmoid(),
            )
        else:
            self.gate = nn.Identity()

        # Task-specific prediction heads
        self.head_mods = nn.Sequential(
            nn.Linear(fused_dim, 64),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(32, 1),
        )
        self.head_mort = nn.Sequential(
            nn.Linear(fused_dim, 32),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(32, 1),
        )

    def forward(
        self,
        raw_seq: torch.Tensor,
        dbn_seq: Optional[torch.Tensor],
        static_in: torch.Tensor,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Returns
        -------
        mods_logit : torch.Tensor, shape (B,)
        mort_logit : torch.Tensor, shape (B,)
        attention : Optional[torch.Tensor]
            Raw-stream attention profile if return_attention=True.
        """
        raw_pooled, raw_attn = self.raw_encoder(
            raw_seq, return_attention=return_attention
        )
        features = [raw_pooled]

        if self.use_dbn and dbn_seq is not None and self.dbn_encoder is not None:
            dbn_pooled, _ = self.dbn_encoder(dbn_seq, return_attention=False)
            features.append(dbn_pooled)

        static_encoded = self.static_encoder(static_in)
        features.append(static_encoded)

        fused = torch.cat(features, dim=-1)
        # Sigmoid gate only when enabled. (Previously the No_Gate variant used
        # nn.Identity() here, which turned this line into fused * fused, i.e.
        # it squared the fused features instead of removing the gate.)
        if self.use_gate:
            fused = fused * self.gate(fused)

        mods_logit = self.head_mods(fused).squeeze(-1)
        mort_logit = self.head_mort(fused).squeeze(-1)

        return mods_logit, mort_logit, raw_attn


# =============================================================================
# 8.  TRAINING UTILITIES
# =============================================================================
class EarlyStopping:
    """
    Early stopping with patience and minimum delta.

    Tracks the best score and restores the best model state when triggered.
    """

    def __init__(self, patience: int = 35, min_delta: float = 0.002):
        self.patience = patience
        self.min_delta = min_delta
        self.best_score = -np.inf
        self.counter = 0
        self.best_state: Optional[Dict[str, torch.Tensor]] = None

    def step(
        self, score: float, state_dict: Dict[str, torch.Tensor]
    ) -> bool:
        """
        Update early stopping state.

        Returns
        -------
        should_stop : bool
            True if training should terminate.
        """
        if score > self.best_score + self.min_delta:
            self.best_score = score
            self.counter = 0
            self.best_state = {
                k: v.cpu().clone() for k, v in state_dict.items()
            }
            return False

        self.counter += 1
        return self.counter >= self.patience


def train_model(
    model: HybridModel,
    train_loader: DataLoader,
    stopval_loader: DataLoader,
    cfg: PipelineConfig,
    logger: logging.Logger,
    use_multi_task: bool = True,
    quiet: bool = False,
) -> Tuple[HybridModel, List[Dict[str, float]]]:
    """
    Train the hybrid model with early stopping on the stop-val set.

    The stop-val set is used exclusively for early stopping decisions.
    The test set is never seen during this procedure.
    """
    model = model.to(cfg.device)

    # Compute class-balanced focal loss parameters
    y_mods_train = train_loader.dataset.y_mods.numpy()
    y_mort_train = train_loader.dataset.y_mort.numpy()

    loss_mods_fn = FocalLoss(
        alpha=cfg.focal_alpha_mods, gamma=cfg.focal_gamma_mods
    )
    loss_mort_fn = FocalLoss(
        alpha=cfg.focal_alpha_mort, gamma=cfg.focal_gamma_mort
    )

    # Optimiser with cosine annealing
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr_max,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=cfg.lr_max,
        epochs=cfg.max_epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.15,
        anneal_strategy="cos",
    )

    stopper = EarlyStopping(
        patience=cfg.early_stop_patience, min_delta=cfg.early_stop_delta
    )
    epoch_log: List[Dict[str, float]] = []

    if not quiet:
        logger.info(
            f"Training | device={cfg.device} | "
            f"epochs={cfg.max_epochs} | multi_task={use_multi_task} | "
            f"focal_gamma_mods={cfg.focal_gamma_mods}"
        )

    for epoch in range(cfg.max_epochs):
        # ---- Training phase ----
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for raw_batch, dbn_batch, stat_batch, ym_batch, ymo_batch in train_loader:
            raw_batch = raw_batch.to(cfg.device)
            dbn_batch = dbn_batch.to(cfg.device) if dbn_batch is not None else None
            stat_batch = stat_batch.to(cfg.device)
            ym_batch = ym_batch.to(cfg.device)
            ymo_batch = ymo_batch.to(cfg.device)

            optimizer.zero_grad()
            logits_mods, logits_mort, _ = model(
                raw_batch, dbn_batch, stat_batch, return_attention=False
            )

            loss_mods = loss_mods_fn(logits_mods, ym_batch)
            if use_multi_task:
                loss_mort = loss_mort_fn(logits_mort, ymo_batch)
                loss = loss_mods + loss_mort
            else:
                loss = loss_mods

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)

        # ---- Validation phase ----
        model.eval()
        ym_val, ymo_val, pm_val, pmo_val = [], [], [], []

        with torch.no_grad():
            for raw_batch, dbn_batch, stat_batch, ym_batch, ymo_batch in stopval_loader:
                raw_batch = raw_batch.to(cfg.device)
                dbn_batch = dbn_batch.to(cfg.device) if dbn_batch is not None else None
                stat_batch = stat_batch.to(cfg.device)

                logits_mods, logits_mort, _ = model(
                    raw_batch, dbn_batch, stat_batch, return_attention=False
                )

                ym_val.append(ym_batch.numpy())
                ymo_val.append(ymo_batch.numpy())
                pm_val.append(torch.sigmoid(logits_mods).cpu().numpy())
                pmo_val.append(torch.sigmoid(logits_mort).cpu().numpy())

        ym_val = np.concatenate(ym_val)
        pm_val = np.concatenate(pm_val)
        ymo_val = np.concatenate(ymo_val)
        pmo_val = np.concatenate(pmo_val)

        # Compute metrics on stop-val set
        auprc_mods = (
            average_precision_score(ym_val, pm_val)
            if len(np.unique(ym_val)) > 1 else 0.0
        )
        auprc_mort = (
            average_precision_score(ymo_val, pmo_val)
            if len(np.unique(ymo_val)) > 1 else 0.0
        )
        auroc_mods = (
            roc_auc_score(ym_val, pm_val)
            if len(np.unique(ym_val)) > 1 else float("nan")
        )
        auroc_mort = (
            roc_auc_score(ymo_val, pmo_val)
            if len(np.unique(ymo_val)) > 1 else float("nan")
        )

        epoch_log.append({
            "epoch": epoch,
            "loss": avg_loss,
            "auprc_mods": auprc_mods,
            "auprc_mort": auprc_mort,
            "auroc_mods": auroc_mods,
            "auroc_mort": auroc_mort,
        })

        if not quiet and (epoch % 10 == 0 or epoch < 3):
            logger.info(
                f"  Ep {epoch:03d} | loss={avg_loss:.4f} | "
                f"AUPRC_mods(stopval)={auprc_mods:.4f} | "
                f"AUROC_mods(stopval)={auroc_mods:.4f}"
            )

        if stopper.step(auprc_mods, model.state_dict()):
            if not quiet:
                logger.info(
                    f"  Early stop at epoch {epoch} | "
                    f"best AUPRC_mods(stopval)={stopper.best_score:.4f}"
                )
            break

    # Restore best weights
    if stopper.best_state is not None:
        model.load_state_dict(stopper.best_state)
    else:
        logger.warning(
            "Early stopping best state is None — using final epoch weights."
        )

    if not quiet:
        logger.info(
            f"Best weights restored | "
            f"AUPRC_MODS(stopval)={stopper.best_score:.4f}"
        )

    return model, epoch_log


def train_ensemble(
    model_kwargs: Dict[str, Any],
    train_loader: DataLoader,
    stopval_loader: DataLoader,
    cfg: PipelineConfig,
    logger: logging.Logger,
    n_members: int = 5,
    use_multi_task: bool = True,
    base_seed: int = 1000,
) -> Tuple[List[HybridModel], List[List[Dict[str, float]]]]:
    """
    Train an ensemble of independently initialised models.

    All members share the same train/stop-val data split. The only source
    of variation is the random initialisation and minibatch order (controlled
    via seed). This is a variance-reduction technique and does not involve
    any test-set access.
    """
    models: List[HybridModel] = []
    epoch_logs: List[List[Dict[str, float]]] = []

    for i in range(n_members):
        seed_i = base_seed + i
        torch.manual_seed(seed_i)
        np.random.seed(seed_i)

        logger.info(
            f"  Training ensemble member {i + 1}/{n_members} (seed={seed_i})"
        )
        model = HybridModel(**model_kwargs)
        model, ep_log = train_model(
            model, train_loader, stopval_loader,
            cfg, logger,
            use_multi_task=use_multi_task,
            quiet=True,
        )
        models.append(model)
        epoch_logs.append(ep_log)

    return models, epoch_logs


# =============================================================================
# 9.  EVALUATION & BOOTSTRAP METRICS
# =============================================================================
def bootstrap_confidence_interval(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: callable,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """
    Compute point estimate and 95% bootstrap confidence interval.

    Returns (point_estimate, lower_bound, upper_bound).
    If the metric cannot be computed (e.g., only one class present),
    returns (NaN, NaN, NaN).
    """
    if len(np.unique(y_true)) < 2:
        return float("nan"), float("nan"), float("nan")

    rng = np.random.RandomState(seed)
    scores = []
    n = len(y_true)

    for _ in range(n_bootstrap):
        idx = rng.choice(n, n, replace=True)
        if len(np.unique(y_true[idx])) >= 2:
            try:
                scores.append(metric_fn(y_true[idx], y_pred[idx]))
            except Exception:
                pass

    if not scores:
        return float("nan"), float("nan"), float("nan")

    point_estimate = metric_fn(y_true, y_pred)
    lower = float(np.percentile(scores, 2.5))
    upper = float(np.percentile(scores, 97.5))
    return point_estimate, lower, upper


def _predict_probs(
    model: HybridModel, data_loader: DataLoader, device: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract predicted probabilities from a single model."""
    model.eval()
    ym_all, ymo_all, pm_all, pmo_all = [], [], [], []

    with torch.no_grad():
        for raw_b, dbn_b, stat_b, ym_b, ymo_b in data_loader:
            raw_b = raw_b.to(device)
            dbn_b = dbn_b.to(device) if dbn_b is not None else None
            stat_b = stat_b.to(device)

            logits_m, logits_mo, _ = model(
                raw_b, dbn_b, stat_b, return_attention=False
            )
            ym_all.append(ym_b.numpy())
            ymo_all.append(ymo_b.numpy())
            pm_all.append(torch.sigmoid(logits_m).cpu().numpy())
            pmo_all.append(torch.sigmoid(logits_mo).cpu().numpy())

    return (
        np.concatenate(ym_all),
        np.concatenate(ymo_all),
        np.concatenate(pm_all),
        np.concatenate(pmo_all),
    )


def evaluate_model(
    model: HybridModel,
    data_loader: DataLoader,
    cfg: PipelineConfig,
    logger: logging.Logger,
    label: str = "Hybrid",
) -> Tuple[Dict[str, str], np.ndarray, np.ndarray]:
    """Evaluate a single model and return formatted metrics."""
    ym, ymo, pm, pmo = _predict_probs(model, data_loader, cfg.device)
    return _format_metrics(ym, ymo, pm, pmo, cfg, logger, label)


def evaluate_ensemble(
    models: List[HybridModel],
    data_loader: DataLoader,
    cfg: PipelineConfig,
    logger: logging.Logger,
    label: str = "Hybrid_Ensemble",
) -> Tuple[Dict[str, str], np.ndarray, np.ndarray]:
    """
    Average predicted probabilities across ensemble members and evaluate.

    The data_loader should contain the held-out test set. This is the only
    point at which the test set is used for scoring.
    """
    all_pm, all_pmo = [], []
    ym_ref, ymo_ref = None, None

    for model in models:
        ym, ymo, pm, pmo = _predict_probs(model, data_loader, cfg.device)
        if ym_ref is None:
            ym_ref, ymo_ref = ym, ymo
        all_pm.append(pm)
        all_pmo.append(pmo)

    pm_mean = np.mean(np.stack(all_pm, axis=0), axis=0)
    pmo_mean = np.mean(np.stack(all_pmo, axis=0), axis=0)

    return _format_metrics(ym_ref, ymo_ref, pm_mean, pmo_mean, cfg, logger, label)


def _format_metrics(
    ym: np.ndarray, ymo: np.ndarray,
    pm: np.ndarray, pmo: np.ndarray,
    cfg: PipelineConfig, logger: logging.Logger, label: str,
) -> Tuple[Dict[str, str], np.ndarray, np.ndarray]:
    """Compute and format all evaluation metrics with bootstrap CIs."""
    results: Dict[str, str] = {"model": label}

    for task_name, y_true, y_pred in [
        ("MODS", ym, pm),
        ("Mort28d", ymo, pmo),
    ]:
        for metric_name, metric_fn in [
            ("AUROC", roc_auc_score),
            ("AUPRC", average_precision_score),
            ("Brier", brier_score_loss),
        ]:
            pt, lo, hi = bootstrap_confidence_interval(
                y_true, y_pred, metric_fn, cfg.n_bootstrap, cfg.seed
            )
            results[f"{task_name}_{metric_name}"] = f"{pt:.3f} ({lo:.3f}-{hi:.3f})"
            logger.info(
                f"  [{label}] {task_name} {metric_name} = "
                f"{results[f'{task_name}_{metric_name}']}"
            )

    return results, pm, pmo


def evaluate_classical_baselines(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_mods_train: np.ndarray,
    y_mort_train: np.ndarray,
    y_mods_test: np.ndarray,
    y_mort_test: np.ndarray,
    cfg: PipelineConfig,
    logger: logging.Logger,
) -> Tuple[List[Dict[str, str]], Dict[str, Any], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Train and evaluate XGBoost and Logistic Regression baselines.

    All baselines are fit on the training set and evaluated on the
    held-out test set only.
    """
    results: List[Dict[str, str]] = []
    xgb_mods_pred, xgb_mort_pred = None, None
    lr_models: Dict[str, Any] = {}

    # --- XGBoost ---
    if HAS_XGB:
        logger.info("Training XGBoost baseline...")
        xgb_result = {"model": "XGBoost"}

        for task, y_tr, y_te in [
            ("MODS", y_mods_train, y_mods_test),
            ("Mort28d", y_mort_train, y_mort_test),
        ]:
            scale_pos_weight = float(
                (1 - y_tr.mean()) / (y_tr.mean() + 1e-6)
            )
            xgb = XGBClassifier(
                n_estimators=300,
                max_depth=4,
                learning_rate=0.05,
                scale_pos_weight=scale_pos_weight,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=cfg.seed,
                eval_metric="logloss",
                verbosity=0,
            )
            xgb.fit(X_train, y_tr)
            y_pred = xgb.predict_proba(X_test)[:, 1]

            if task == "MODS":
                xgb_mods_pred = y_pred
            else:
                xgb_mort_pred = y_pred

            for mname, fn in [
                ("AUROC", roc_auc_score),
                ("AUPRC", average_precision_score),
            ]:
                pt, lo, hi = bootstrap_confidence_interval(
                    y_te, y_pred, fn, cfg.n_bootstrap, cfg.seed
                )
                xgb_result[f"{task}_{mname}"] = f"{pt:.3f} ({lo:.3f}-{hi:.3f})"
                logger.info(
                    f"  [XGBoost] {task} {mname} = "
                    f"{xgb_result[f'{task}_{mname}']}"
                )
        results.append(xgb_result)
    else:
        logger.warning("XGBoost not installed — skipping XGBoost baseline.")

    # --- Logistic Regression ---
    logger.info("Training Logistic Regression baseline...")
    lr_result = {"model": "Logistic_Regression"}

    for task, y_tr, y_te in [
        ("MODS", y_mods_train, y_mods_test),
        ("Mort28d", y_mort_train, y_mort_test),
    ]:
        lr = LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            C=0.1,
            solver="lbfgs",
            random_state=cfg.seed,
        )
        lr.fit(X_train, y_tr)
        y_pred = lr.predict_proba(X_test)[:, 1]
        lr_models[task] = lr

        for mname, fn in [
            ("AUROC", roc_auc_score),
            ("AUPRC", average_precision_score),
        ]:
            pt, lo, hi = bootstrap_confidence_interval(
                y_te, y_pred, fn, cfg.n_bootstrap, cfg.seed
            )
            lr_result[f"{task}_{mname}"] = f"{pt:.3f} ({lo:.3f}-{hi:.3f})"
            logger.info(
                f"  [LR] {task} {mname} = {lr_result[f'{task}_{mname}']}"
            )
    results.append(lr_result)

    return results, lr_models, xgb_mods_pred, xgb_mort_pred


def evaluate_severity_baselines(
    severity_df: pd.DataFrame,
    meta_test: pd.DataFrame,
    cfg: PipelineConfig,
    logger: logging.Logger,
) -> List[Dict[str, str]]:
    """
    Evaluate baseline severity scores on the held-out test set.

    Scores are normalised to [0, 1] before computing AUROC/AUPRC.
    """
    merged = meta_test.merge(severity_df, on="stay_id", how="left").fillna(0)
    results = []

    for col, label in [
        ("sofa_24h", "SOFA_24h"),
        ("saps2_proxy", "SAPS2_proxy"),
        ("iss_proxy", "ISS_proxy"),
    ]:
        if col not in merged.columns:
            continue

        y_score = merged[col].values.astype(float)
        score_range = y_score.max() - y_score.min()
        y_score_norm = (
            (y_score - y_score.min()) / (score_range + 1e-6)
        )

        r = {"model": f"Baseline_{label}"}
        for task, y_col in [
            ("MODS", "mods_label"),
            ("Mort28d", "mortality_28d"),
        ]:
            y_true = merged[y_col].values
            for mname, fn in [
                ("AUROC", roc_auc_score),
                ("AUPRC", average_precision_score),
            ]:
                pt, lo, hi = bootstrap_confidence_interval(
                    y_true, y_score_norm, fn, cfg.n_bootstrap, cfg.seed
                )
                r[f"{task}_{mname}"] = f"{pt:.3f} ({lo:.3f}-{hi:.3f})"
                logger.info(
                    f"  [Baseline_{label}] {task} {mname} = "
                    f"{r[f'{task}_{mname}']}"
                )
        results.append(r)

    return results


def decision_curve_analysis(
    y_true: np.ndarray,
    model_predictions: Dict[str, Optional[np.ndarray]],
    thresholds: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """
    Compute decision curve analysis net benefit values.

    Parameters
    ----------
    y_true : np.ndarray
        Binary ground truth labels.
    model_predictions : Dict[str, Optional[np.ndarray]]
        Dictionary mapping model names to predicted probabilities.
    thresholds : Optional[np.ndarray]
        Probability thresholds at which to compute net benefit.

    Returns
    -------
    dca_df : pd.DataFrame
        DataFrame with columns: threshold, treat_all, and one per model.
    """
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.60, 200)

    n = len(y_true)
    rows = []

    for pt in thresholds:
        row = {"threshold": pt}
        # Treat-all net benefit
        row["treat_all"] = (
            y_true.mean() - (1 - y_true.mean()) * (pt / (1 - pt + 1e-9))
        )

        for name, y_pred in model_predictions.items():
            if y_pred is None:
                continue
            tp = np.sum((y_pred >= pt) & (y_true == 1)) / n
            fp = np.sum((y_pred >= pt) & (y_true == 0)) / n
            row[name] = tp - fp * (pt / (1 - pt + 1e-9))

        rows.append(row)

    return pd.DataFrame(rows)


# =============================================================================
# 10. VISUALISATION SUITE
# =============================================================================
def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    """Save figure in both PNG and PDF formats."""
    for ext in ("png", "pdf"):
        filepath = output_dir / f"{stem}.{ext}"
        fig.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(
    model_predictions: Dict[str, Optional[np.ndarray]],
    y_true: np.ndarray,
    output_dir: Path,
    task_name: str = "MODS",
) -> None:
    """Plot ROC curves for all models on the same axes."""
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(
        [0, 1], [0, 1], color="#CCCCCC", lw=1.5, ls="--",
        label="Random classifier (AUC = 0.500)"
    )

    for name, y_pred in model_predictions.items():
        if y_pred is None or len(np.unique(y_true)) < 2:
            continue
        try:
            fpr, tpr, _ = roc_curve(y_true, y_pred)
            auc_val = roc_auc_score(y_true, y_pred)
            # Smooth via interpolation for cleaner visual
            fpr_interp = np.linspace(0, 1, 500)
            tpr_interp = interp1d(
                fpr, tpr, kind="linear",
                fill_value=(tpr[0], tpr[-1]), bounds_error=False
            )(fpr_interp)
            ax.plot(
                fpr_interp, tpr_interp,
                color=PALETTE.get(name, "#333333"), lw=2.2,
                label=f"{LABELS.get(name, name)} (AUC = {auc_val:.3f})"
            )
        except Exception:
            pass

    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=12)
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=12)
    ax.set_title(
        f"ROC Curves — {task_name} Prediction\n(held-out test set)",
        fontsize=13, fontweight="bold"
    )
    ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_aspect("equal")
    sns.despine(ax=ax)
    save_figure(fig, output_dir, f"fig_roc_{task_name.lower()}")


def plot_pr_curves(
    model_predictions: Dict[str, Optional[np.ndarray]],
    y_true: np.ndarray,
    output_dir: Path,
    task_name: str = "MODS",
) -> None:
    """Plot Precision-Recall curves for all models."""
    fig, ax = plt.subplots(figsize=(7, 6))
    baseline_rate = y_true.mean()
    ax.axhline(
        baseline_rate, color="#CCCCCC", lw=1.5, ls="--",
        label=f"No-skill classifier (AP = {baseline_rate:.3f})"
    )

    for name, y_pred in model_predictions.items():
        if y_pred is None or len(np.unique(y_true)) < 2:
            continue
        try:
            precision, recall, _ = precision_recall_curve(y_true, y_pred)
            ap_val = average_precision_score(y_true, y_pred)

            # Smooth PR curve
            if len(recall) >= 3:
                r_sorted = np.sort(recall)
                p_interp = interp1d(
                    recall, precision, kind="linear",
                    fill_value="extrapolate", bounds_error=False
                )(r_sorted)
                ax.plot(
                    r_sorted, p_interp,
                    color=PALETTE.get(name, "#333333"), lw=2.2,
                    label=f"{LABELS.get(name, name)} (AP = {ap_val:.3f})"
                )
            else:
                ax.plot(
                    recall, precision,
                    color=PALETTE.get(name, "#333333"), lw=2.2,
                    label=f"{LABELS.get(name, name)} (AP = {ap_val:.3f})"
                )
        except Exception:
            pass

    ax.set_xlabel("Recall (Sensitivity)", fontsize=12)
    ax.set_ylabel("Precision (Positive Predictive Value)", fontsize=12)
    ax.set_title(
        f"Precision-Recall Curves — {task_name} Prediction\n(held-out test set)",
        fontsize=13, fontweight="bold"
    )
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    sns.despine(ax=ax)
    save_figure(fig, output_dir, f"fig_pr_{task_name.lower()}")


def plot_calibration_curves(
    model_predictions: Dict[str, Optional[np.ndarray]],
    y_true: np.ndarray,
    output_dir: Path,
    task_name: str = "MODS",
) -> None:
    """Plot calibration curves and predicted probability distributions."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax_cal, ax_dist = axes

    # Calibration curves
    ax_cal.plot(
        [0, 1], [0, 1], color="#CCCCCC", lw=1.5, ls="--",
        label="Perfect calibration"
    )

    for name, y_pred in model_predictions.items():
        if y_pred is None or len(np.unique(y_true)) < 2:
            continue
        try:
            n_bins = min(5, max(3, len(y_true) // 25))
            frac_pos, mean_pred = calibration_curve(
                y_true, y_pred, n_bins=n_bins, strategy="quantile"
            )
            brier = brier_score_loss(y_true, y_pred)
            color = PALETTE.get(name, "#333333")

            ax_cal.plot(
                mean_pred, frac_pos, marker="o", ms=6, color=color,
                lw=2.2, label=f"{LABELS.get(name, name)} (Brier = {brier:.3f})"
            )

            # Standard error shading
            n_per_bin = max(len(y_true) // n_bins, 1)
            se = np.sqrt(frac_pos * (1 - frac_pos) / n_per_bin + 1e-9)
            ax_cal.fill_between(
                mean_pred,
                np.clip(frac_pos - se, 0, 1),
                np.clip(frac_pos + se, 0, 1),
                color=color, alpha=0.12
            )
        except Exception:
            pass

    ax_cal.set_xlabel("Mean Predicted Probability", fontsize=12)
    ax_cal.set_ylabel("Observed Fraction of Positives", fontsize=12)
    ax_cal.set_title(
        f"Calibration — {task_name}\n(held-out test set)",
        fontweight="bold"
    )
    ax_cal.legend(fontsize=7, framealpha=0.9)
    ax_cal.set_xlim([0, 1])
    ax_cal.set_ylim([0, 1])
    sns.despine(ax=ax_cal)

    # Score distribution for the Hybrid model
    hybrid_key = "Hybrid"
    if hybrid_key in model_predictions and model_predictions[hybrid_key] is not None:
        yp = model_predictions[hybrid_key]
        for mask, label, color in [
            (y_true == 0, "True Negative", "#5B9BD5"),
            (y_true == 1, "True Positive", "#E05C5C"),
        ]:
            data = yp[mask]
            if len(data) < 2:
                continue
            bw = max(0.03, np.std(data) * len(data) ** (-0.2))
            try:
                kde = gaussian_kde(data, bw_method=bw)
                x_grid = np.linspace(0, 1, 300)
                ax_dist.plot(
                    x_grid, kde(x_grid), color=color, lw=2.5, label=label
                )
                ax_dist.fill_between(
                    x_grid, kde(x_grid), alpha=0.18, color=color
                )
            except Exception:
                ax_dist.hist(
                    data, bins=20, alpha=0.5, color=color,
                    label=label, density=True
                )

        ax_dist.set_xlabel("Predicted Probability", fontsize=12)
        ax_dist.set_ylabel("Density", fontsize=12)
        ax_dist.set_title(
            f"Score Distribution — {task_name}\n(Hybrid model, held-out test set)",
            fontweight="bold"
        )
        ax_dist.legend(fontsize=9, framealpha=0.9)
        sns.despine(ax=ax_dist)

    plt.tight_layout()
    save_figure(fig, output_dir, f"fig_calibration_{task_name.lower()}")


def plot_decision_curves(
    dca_dataframe: pd.DataFrame,
    output_dir: Path,
    task_name: str = "MODS",
) -> None:
    """Plot decision curve analysis for all models."""
    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(
        dca_dataframe["threshold"], dca_dataframe["treat_all"],
        color="#AAAAAA", lw=1.8, ls="--", label="Treat all patients"
    )
    ax.axhline(0, color="#CCCCCC", lw=1.8, ls=":", label="Treat no patients")

    for col in dca_dataframe.columns:
        if col in ("threshold", "treat_all"):
            continue
        y_vals = dca_dataframe[col].values
        # Apply mild smoothing for visual clarity
        n_pts = len(y_vals)
        wl = min(21, n_pts // 4 * 2 + 1) if n_pts >= 7 else 3
        if wl >= 5:
            try:
                y_vals = savgol_filter(y_vals, window_length=wl, polyorder=3)
            except Exception:
                pass

        ax.plot(
            dca_dataframe["threshold"], y_vals,
            color=PALETTE.get(col, "#333333"), lw=2.5,
            label=LABELS.get(col, col)
        )

    ax.set_xlabel("Threshold Probability", fontsize=12)
    ax.set_ylabel("Net Benefit", fontsize=12)
    ax.set_title(
        f"Decision Curve Analysis — {task_name}\n(held-out test set)",
        fontsize=13, fontweight="bold"
    )
    ax.set_xlim([0.0, 0.60])
    ax.set_ylim([-0.05, None])
    ax.legend(fontsize=8, framealpha=0.9, loc="upper right")
    ax.xaxis.set_major_locator(mticker.MultipleLocator(0.05))
    sns.despine(ax=ax)
    save_figure(fig, output_dir, f"fig_dca_{task_name.lower()}")


def plot_results_summary_table(
    results_dataframe: pd.DataFrame, output_dir: Path
) -> None:
    """Render a formatted results table as a figure."""
    metric_cols = [c for c in results_dataframe.columns if c != "model"]
    n_rows = len(results_dataframe)
    n_cols = len(metric_cols) + 1

    fig, ax = plt.subplots(
        figsize=(max(16, n_cols * 2.2), max(4, n_rows * 0.8 + 1.5))
    )
    ax.axis("off")

    col_labels = ["Model"] + [c.replace("_", " ") for c in metric_cols]
    cell_text = []
    for _, row in results_dataframe.iterrows():
        cell_text.append(
            [str(row["model"])] + [str(row.get(c, "—")) for c in metric_cols]
        )

    table = ax.table(
        cellText=cell_text, colLabels=col_labels,
        cellLoc="center", loc="center"
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.auto_set_column_width(col=list(range(n_cols)))

    # Style header row
    for j in range(n_cols):
        table[(0, j)].set_facecolor("#1F4E79")
        table[(0, j)].set_text_props(color="white", fontweight="bold")

    # Highlight Hybrid model rows
    for i, (_, row) in enumerate(results_dataframe.iterrows(), start=1):
        if "Hybrid" in str(row["model"]):
            for j in range(n_cols):
                table[(i, j)].set_facecolor("#D6E4F0")

    ax.set_title(
        "Model Comparison — MODS and 28-Day Mortality\n(all metrics on held-out test set)",
        fontsize=12, fontweight="bold", pad=20
    )
    save_figure(fig, output_dir, "fig_results_summary_table")
    results_dataframe.to_csv(output_dir / "results_summary.csv", index=False)


def plot_training_dynamics(
    epoch_log: List[Dict[str, float]], output_dir: Path, stem: str = "training_curve"
) -> None:
    """Plot training and validation metrics across epochs."""
    if not epoch_log:
        return

    df = pd.DataFrame(epoch_log)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # AUROC
    ax = axes[0]
    ax.plot(
        df["epoch"], df["auroc_mods"], color="#1F4E79", lw=2,
        label="MODS AUROC (stop-val)"
    )
    ax.plot(
        df["epoch"], df["auroc_mort"], color="#E05C5C", lw=2, ls="--",
        label="Mortality AUROC (stop-val)"
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("AUROC")
    ax.set_title("Stop-Validation AUROC", fontweight="bold")
    ax.legend(fontsize=8)
    sns.despine(ax=ax)

    # AUPRC
    ax = axes[1]
    ax.plot(
        df["epoch"], df["auprc_mods"], color="#1F4E79", lw=2,
        label="MODS AUPRC (stop-val)"
    )
    ax.plot(
        df["epoch"], df["auprc_mort"], color="#E05C5C", lw=2, ls="--",
        label="Mortality AUPRC (stop-val)"
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("AUPRC")
    ax.set_title("Stop-Validation AUPRC", fontweight="bold")
    ax.legend(fontsize=8)
    sns.despine(ax=ax)

    # Loss
    ax = axes[2]
    ax.plot(df["epoch"], df["loss"], color="#6DBFA7", lw=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss", fontweight="bold")
    sns.despine(ax=ax)

    plt.tight_layout()
    save_figure(fig, output_dir, stem)


# def plot_attention_heatmaps(
#     models: List[HybridModel],
#     X_dbn_test: np.ndarray,
#     X_raw_test: np.ndarray,
#     X_static_test: np.ndarray,
#     y_mods_test: np.ndarray,
#     cfg: PipelineConfig,
#     output_dir: Path,
#     logger: logging.Logger,
# ) -> None:
#     """
#     Extract and visualise attention profiles averaged across the ensemble.

#     Attention is averaged across layers, heads, and query positions within
#     each model, then averaged across ensemble members.
#     """
#     logger.info("Extracting attention profiles (ensemble-averaged)...")
#     att_dir = output_dir / "attention"
#     att_dir.mkdir(parents=True, exist_ok=True)

#     all_member_attention = []

#     for model in models:
#         model.eval()
#         member_attn = []
#         with torch.no_grad():
#             batch_size = 64
#             for i in range(0, len(X_dbn_test), batch_size):
#                 end = min(i + batch_size, len(X_dbn_test))
#                 _, _, attn = model(
#                     torch.from_numpy(X_raw_test[i:end]).float().to(cfg.device),
#                     torch.from_numpy(X_dbn_test[i:end]).float().to(cfg.device),
#                     torch.from_numpy(X_static_test[i:end]).float().to(cfg.device),
#                     return_attention=True,
#                 )
#                 if attn is not None:
#                     member_attn.append(attn.cpu().numpy())

#         if member_attn:
#             all_member_attention.append(np.concatenate(member_attn, axis=0))
def plot_attention_heatmaps(models, X_dbn_test, X_raw_test, X_static_test, y_mods_test, cfg, output_dir, logger):
    logger.info("Extracting attention profiles (ensemble-averaged)...")
    att_dir = output_dir / "attention"
    att_dir.mkdir(parents=True, exist_ok=True)
    all_member_attn = []
    for model in models:
        model.eval()
        member_attn = []
        with torch.no_grad():
            for i in range(0, len(X_dbn_test), 64):
                end = min(i+64, len(X_dbn_test))
                _, _, attn = model(
                    torch.from_numpy(X_raw_test[i:end]).float().to(cfg.device),
                    torch.from_numpy(X_dbn_test[i:end]).float().to(cfg.device),
                    torch.from_numpy(X_static_test[i:end]).float().to(cfg.device),
                    return_attn=True)   # <-- changed from return_attention
                if attn is not None:
                    member_attn.append(attn.cpu().numpy())
        if member_attn:
            all_member_attn.append(np.concatenate(member_attn, axis=0))

    if not all_member_attn:
        logger.warning("No attention weights extracted.")
        return

    # Ensemble-averaged attention: (N, T)
    all_attn = np.mean(np.stack(all_member_attn, axis=0), axis=0)

    slice_labels = [
        f"{t * cfg.slice_hours}-{(t + 1) * cfg.slice_hours}h"
        for t in range(cfg.n_slices)
    ]

    # MODS+ vs MODS- aggregate attention
    has_pos = (y_mods_test == 1).any()
    has_neg = (y_mods_test == 0).any()

    if has_pos and has_neg:
        pos_mean = all_attn[y_mods_test == 1].mean(axis=0, keepdims=True)
        neg_mean = all_attn[y_mods_test == 0].mean(axis=0, keepdims=True)

        fig, ax = plt.subplots(figsize=(14, 2.5))
        sns.heatmap(
            np.vstack([pos_mean, neg_mean]),
            ax=ax, cmap="YlOrRd",
            xticklabels=slice_labels[:all_attn.shape[1]],
            yticklabels=["MODS+ (mean)", "MODS- (mean)"],
            annot=True, fmt=".3f", annot_kws={"size": 8},
            cbar_kws={"label": "Mean Attention Weight"}
        )
        ax.set_title(
            "Aggregate Attention Profile — MODS+ vs MODS-\n"
            "(ensemble-averaged, held-out test set)",
            fontweight="bold"
        )
        plt.tight_layout()
        save_figure(fig, att_dir, "attention_mods_pos_vs_neg")

    # Save raw attention weights
    pd.DataFrame(
        all_attn,
        columns=slice_labels[:all_attn.shape[1]]
    ).assign(mods_label=y_mods_test).to_csv(
        att_dir / "attention_weights.csv", index=False
    )
    logger.info(f"  Attention profiles saved to {att_dir}")


def run_shap_analysis(
    model: HybridModel,
    X_dbn_train: np.ndarray,
    X_raw_train: np.ndarray,
    X_static_train: np.ndarray,
    X_dbn_test: np.ndarray,
    X_raw_test: np.ndarray,
    X_static_test: np.ndarray,
    cfg: PipelineConfig,
    phys_var_names: List[str],
    output_dir: Path,
    logger: logging.Logger,
) -> None:
    """
    Compute SHAP values using GradientExplainer on a representative model.

    Background samples are drawn from the training set; explained samples
    from the test set. Feature names are constructed to be interpretable.
    """
    if not HAS_SHAP:
        logger.warning("SHAP not installed — skipping SHAP analysis.")
        return

    logger.info("Running SHAP analysis (GradientExplainer)...")
    shap_dir = output_dir / "shap"
    shap_dir.mkdir(parents=True, exist_ok=True)

    model.eval()
    model = model.to("cpu")

    N_train = len(X_dbn_train)
    T_raw = X_raw_train.shape[1]
    T_dbn = X_dbn_train.shape[1]
    d_raw = X_raw_train.shape[2]
    d_dbn = X_dbn_train.shape[2]
    d_static = X_static_train.shape[1]

    d_raw_flat = T_raw * d_raw
    d_dbn_flat = T_dbn * d_dbn

    # Wrapper for SHAP (single-output MODS prediction)
    class SHAPWrapper(nn.Module):
        def __init__(self, base_model: HybridModel):
            super().__init__()
            self.base = base_model

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            r = x[:, :d_raw_flat].reshape(x.shape[0], T_raw, d_raw)
            d = x[:, d_raw_flat:d_raw_flat + d_dbn_flat].reshape(
                x.shape[0], T_dbn, d_dbn
            )
            s = x[:, d_raw_flat + d_dbn_flat:]
            logits, _, _ = self.base(r, d, s)
            return logits.unsqueeze(-1)

    # Flatten inputs
    X_train_flat = np.concatenate([
        X_raw_train.reshape(N_train, -1),
        X_dbn_train.reshape(N_train, -1),
        X_static_train,
    ], axis=1).astype(np.float32)

    X_test_flat = np.concatenate([
        X_raw_test.reshape(len(X_raw_test), -1),
        X_dbn_test.reshape(len(X_dbn_test), -1),
        X_static_test,
    ], axis=1).astype(np.float32)

    # Subsample for efficiency
    bg_idx = np.random.choice(
        len(X_train_flat),
        min(cfg.shap_background_samples, len(X_train_flat)),
        replace=False
    )
    ex_idx = np.random.choice(
        len(X_test_flat),
        min(cfg.shap_explain_samples, len(X_test_flat)),
        replace=False
    )

    background = torch.from_numpy(X_train_flat[bg_idx]).float()
    explain_samples = torch.from_numpy(X_test_flat[ex_idx]).float()

    # Build feature names
    phys = cfg.vital_names + cfg.lab_names
    interv = cfg.intervention_names
    raw_names = (
        [f"t{t+1}_val_{v}" for t in range(T_raw) for v in phys]
        + [f"t{t+1}_mis_{v}" for t in range(T_raw) for v in phys]
        + [f"t{t+1}_iv_{v}" for t in range(T_raw) for v in interv]
        + [f"t{t+1}_roc_{v}" for t in range(T_raw) for v in phys]
        + [f"t{t+1}_rmin_{v}" for t in range(T_raw) for v in phys]
        + [f"t{t+1}_rmax_{v}" for t in range(T_raw) for v in phys]
    )

    n_active_vars = d_dbn // 3
    active_names = [
        phys_var_names[i] if i < len(phys_var_names) else f"var{i}"
        for i in range(n_active_vars)
    ]
    dbn_names = (
        [f"dbn_t{t+1}_pred_{v}" for t in range(T_dbn) for v in active_names]
        + [f"dbn_t{t+1}_resid_{v}" for t in range(T_dbn) for v in active_names]
        + [f"dbn_t{t+1}_sigma_{v}" for t in range(T_dbn) for v in active_names]
    )

    static_feat_names = cfg.static_base + cfg.static_ext
    static_names = [
        static_feat_names[i] if i < len(static_feat_names) else f"stat{i}"
        for i in range(d_static)
    ]

    all_feature_names = raw_names + dbn_names + static_names
    total_dim = X_train_flat.shape[1]
    if len(all_feature_names) < total_dim:
        all_feature_names += [
            f"feat_{i}" for i in range(len(all_feature_names), total_dim)
        ]
    feature_names = all_feature_names[:total_dim]

    # Compute SHAP values
    shap_wrapper = SHAPWrapper(model)
    try:
        explainer = shap.GradientExplainer(shap_wrapper, background)
        shap_values = explainer.shap_values(explain_samples)

        if isinstance(shap_values, list):
            shap_values = np.array(shap_values[0])
        else:
            shap_values = np.array(shap_values)

        if shap_values.ndim == 3:
            shap_values = shap_values[:, :, 0]

        # Save SHAP values
        shap_df = pd.DataFrame(
            shap_values,
            columns=feature_names[:shap_values.shape[1]]
        )
        shap_df.to_csv(shap_dir / "shap_values.csv", index=False)

        # Global importance bar plot (top 25 features)
        mean_abs = shap_df.abs().mean().sort_values(ascending=False).head(25)

        fig, ax = plt.subplots(figsize=(10, 8))
        colors = []
        for name in mean_abs.index:
            if "resid" in name:
                colors.append("#E05C5C")
            elif "pred" in name:
                colors.append("#5B9BD5")
            else:
                colors.append("#6DBFA7")

        ax.barh(mean_abs.index[::-1], mean_abs.values[::-1], color=colors[::-1])
        ax.set_xlabel("Mean |SHAP value|", fontsize=12)
        ax.set_title(
            "Global Feature Importance (SHAP)\n"
            "(held-out test subset, MODS prediction)",
            fontweight="bold"
        )

        legend_patches = [
            mpatches.Patch(color="#E05C5C", label="DBN residual"),
            mpatches.Patch(color="#5B9BD5", label="DBN prediction"),
            mpatches.Patch(color="#6DBFA7", label="Raw / Static feature"),
        ]
        ax.legend(handles=legend_patches, fontsize=8, loc="lower right")
        plt.tight_layout()
        save_figure(fig, shap_dir, "shap_global_importance")

        logger.info("  SHAP analysis complete.")

    except Exception as e:
        logger.warning(f"SHAP analysis failed: {e}")
    finally:
        model = model.to(cfg.device)


def run_integrated_gradients(
    model: HybridModel,
    X_raw_test: np.ndarray,
    X_dbn_test: np.ndarray,
    X_static_test: np.ndarray,
    y_mods_test: np.ndarray,
    cfg: PipelineConfig,
    output_dir: Path,
    logger: logging.Logger,
) -> None:
    """
    Compute Integrated Gradients for temporal attribution.

    Attributes the MODS prediction to each time slice, providing insight
    into which periods of the ICU stay are most influential.
    """
    logger.info("Computing Integrated Gradients for temporal attribution...")
    ig_dir = output_dir / "integrated_grad"
    ig_dir.mkdir(parents=True, exist_ok=True)

    model.eval()
    model = model.to(cfg.device)

    # Use a subset of test samples for efficiency
    n_samples = min(100, len(X_raw_test))
    indices = np.random.choice(len(X_raw_test), n_samples, replace=False)

    X_raw_sub = torch.from_numpy(X_raw_test[indices]).float().to(cfg.device)
    X_dbn_sub = torch.from_numpy(X_dbn_test[indices]).float().to(cfg.device)
    X_static_sub = torch.from_numpy(X_static_test[indices]).float().to(cfg.device)

    # Baseline: zero input (mean of standardised data)
    baseline_raw = torch.zeros_like(X_raw_sub)
    baseline_dbn = torch.zeros_like(X_dbn_sub)
    baseline_static = torch.zeros_like(X_static_sub)

    all_attributions = []
    steps = cfg.integrated_grad_steps

    for alpha in np.linspace(0, 1, steps):
        interp_raw = baseline_raw + alpha * (X_raw_sub - baseline_raw)
        interp_dbn = baseline_dbn + alpha * (X_dbn_sub - baseline_dbn)
        interp_static = baseline_static + alpha * (X_static_sub - baseline_static)

        interp_raw.requires_grad_(True)
        interp_dbn.requires_grad_(True)

        logits_m, _, _ = model(interp_raw, interp_dbn, interp_static)
        grad_raw = torch.autograd.grad(
            logits_m.sum(), interp_raw, retain_graph=True
        )[0]

        all_attributions.append(grad_raw.detach().cpu().numpy())

    # Integrated Gradients: average gradient × (input - baseline)
    avg_grad = np.mean(np.stack(all_attributions, axis=0), axis=0)
    ig_attributions = avg_grad * (
        X_raw_sub.cpu().numpy() - baseline_raw.cpu().numpy()
    )

    # Aggregate across features to get per-time-slice importance
    time_importance = np.abs(ig_attributions).mean(axis=(0, 2))  # (T,)

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Overall temporal importance
    time_labels = [
        f"{t * cfg.slice_hours}h" for t in range(cfg.n_slices)
    ]
    axes[0].bar(
        range(len(time_importance)), time_importance,
        color="#1F4E79", edgecolor="white", linewidth=0.5
    )
    axes[0].set_xticks(range(len(time_importance)))
    axes[0].set_xticklabels(time_labels, rotation=45, ha="right")
    axes[0].set_xlabel("Time Window", fontsize=12)
    axes[0].set_ylabel("Mean |Attribution|", fontsize=12)
    axes[0].set_title(
        "Temporal Attribution (Integrated Gradients)\nAll test samples",
        fontweight="bold"
    )
    sns.despine(ax=axes[0])

    # MODS+ vs MODS- comparison
    mods_pos_mask = y_mods_test[indices] == 1
    mods_neg_mask = y_mods_test[indices] == 0

    if mods_pos_mask.any() and mods_neg_mask.any():
        pos_importance = np.abs(ig_attributions[mods_pos_mask]).mean(axis=(0, 2))
        neg_importance = np.abs(ig_attributions[mods_neg_mask]).mean(axis=(0, 2))

        x = np.arange(len(time_importance))
        width = 0.35
        axes[1].bar(
            x - width / 2, pos_importance, width,
            color="#E05C5C", label="MODS+", edgecolor="white"
        )
        axes[1].bar(
            x + width / 2, neg_importance, width,
            color="#5B9BD5", label="MODS-", edgecolor="white"
        )
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(time_labels, rotation=45, ha="right")
        axes[1].set_xlabel("Time Window", fontsize=12)
        axes[1].set_ylabel("Mean |Attribution|", fontsize=12)
        axes[1].set_title(
            "Temporal Attribution — MODS+ vs MODS-",
            fontweight="bold"
        )
        axes[1].legend(fontsize=10)
        sns.despine(ax=axes[1])

    plt.tight_layout()
    save_figure(fig, ig_dir, "integrated_gradients_temporal")

    # Save raw attributions
    pd.DataFrame(
        time_importance.reshape(1, -1),
        columns=time_labels
    ).to_csv(ig_dir / "temporal_attributions.csv", index=False)

    logger.info("  Integrated Gradients analysis complete.")


# =============================================================================
# 11. ABLATION STUDIES
# =============================================================================
# Methodology (corrected):
#   * Every variant is trained with the SAME seeds (cfg.ensemble_base_seed ..
#     + n_ensemble_main - 1) and the SAME number of members as the headline
#     model. "Full_Model" is not retrained: it IS the headline ensemble, so the
#     ablation reference and the main results table can no longer disagree.
#   * DBN x multi-task is run as a 2x2 factorial, so each component's effect
#     is measured with and without the other (interaction is visible).
#   * Contributions are paired: Delta = metric(reference) - metric(variant),
#     computed on the SAME bootstrap resamples of the SAME test patients, with
#     a 95% percentile CI and a two-sided bootstrap p-value. Separate,
#     overlapping marginal CIs are not used as evidence of (no) difference.
#   * Seed-level spread is reported (per-seed mean +/- SD and the number of
#     seeds on which the reference beats the variant), so an ensemble-level
#     difference that is within seed noise is visible as such.
#   * Variants trained without the mortality loss have an untrained mortality
#     head; their mortality metrics are reported as N/A instead of numbers.
#   * The DBN contribution is also checked model-agnostically: XGBoost and LR
#     with vs without the DBN feature block, same paired bootstrap.
# -----------------------------------------------------------------------------
ABLATION_VARIANTS: Dict[str, Dict[str, bool]] = {
    "Full_Model":          dict(use_dbn=True,  use_multi_task=True,  use_static=True,  use_gate=True),
    "No_DBN":              dict(use_dbn=False, use_multi_task=True,  use_static=True,  use_gate=True),
    "No_MultiTask":        dict(use_dbn=True,  use_multi_task=False, use_static=True,  use_gate=True),
    "No_DBN_No_MultiTask": dict(use_dbn=False, use_multi_task=False, use_static=True,  use_gate=True),
    "No_Static":           dict(use_dbn=True,  use_multi_task=True,  use_static=False, use_gate=True),
    "No_Gate":             dict(use_dbn=True,  use_multi_task=True,  use_static=True,  use_gate=False),
}

# (component, reference variant, variant without the component)
ABLATION_CONTRASTS: List[Tuple[str, str, str]] = [
    ("DBN (with multi-task)",        "Full_Model",   "No_DBN"),
    ("DBN (single-task)",            "No_MultiTask", "No_DBN_No_MultiTask"),
    ("Multi-task (with DBN)",        "Full_Model",   "No_MultiTask"),
    ("Multi-task (without DBN)",     "No_DBN",       "No_DBN_No_MultiTask"),
    ("DBN + multi-task jointly",     "Full_Model",   "No_DBN_No_MultiTask"),
    ("Static features",              "Full_Model",   "No_Static"),
    ("Feature gate",                 "Full_Model",   "No_Gate"),
]


def make_weighted_train_loader(ds: Dataset, y_mods: np.ndarray, cfg: PipelineConfig) -> DataLoader:
    """Class-balanced training loader (identical for every model/variant)."""
    n_pos = y_mods.sum()
    n_neg = len(y_mods) - n_pos
    w = np.where(y_mods == 1, 1.0 / (n_pos + 1e-6), 1.0 / (n_neg + 1e-6))
    sampler = WeightedRandomSampler(
        torch.from_numpy(w).float(), len(w), replacement=True
    )
    return DataLoader(ds, batch_size=cfg.batch_size, sampler=sampler, num_workers=0)


def paired_bootstrap_delta(
    y_true: np.ndarray,
    p_ref: np.ndarray,
    p_alt: np.ndarray,
    metric_fn: callable,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> Tuple[float, float, float, float]:
    """
    Paired bootstrap for metric(ref) - metric(alt) on the same patients.

    Returns (delta, ci_low, ci_high, two_sided_p). p is the bootstrap
    proportion of resamples on the other side of zero, doubled.
    """
    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2:
        return (float("nan"),) * 4
    rng = np.random.RandomState(seed)
    n = len(y_true)
    deltas = []
    for _ in range(n_bootstrap):
        idx = rng.choice(n, n, replace=True)
        if len(np.unique(y_true[idx])) < 2:
            continue
        deltas.append(metric_fn(y_true[idx], p_ref[idx]) - metric_fn(y_true[idx], p_alt[idx]))
    deltas = np.asarray(deltas)
    point = metric_fn(y_true, p_ref) - metric_fn(y_true, p_alt)
    p_two = min(1.0, 2.0 * min((deltas <= 0).mean(), (deltas >= 0).mean()))
    return float(point), float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5)), float(p_two)


def _fmt_delta(d: float, lo: float, hi: float, p: float) -> Dict[str, Any]:
    return {
        "Delta": round(d, 4),
        "CI95": f"{lo:+.3f} to {hi:+.3f}",
        "p_bootstrap": round(p, 4),
    }


def run_single_ablation(
    ablation_name: str,
    data: Dict[str, np.ndarray],
    cfg: PipelineConfig,
    logger: logging.Logger,
    output_dir: Path,
    precomputed_models: Optional[List[HybridModel]] = None,
) -> Dict[str, Any]:
    """
    Train (or reuse) one ablation variant with the headline seed protocol and
    return per-seed and ensemble test-set predictions.
    """
    flags = ABLATION_VARIANTS[ablation_name]
    logger.info(f"\n{'='*50}\nAblation: {ablation_name} {flags}\n{'='*50}")

    def _static(x: np.ndarray) -> np.ndarray:
        # Static stream is kept but fed zeros (= training mean after z-scoring),
        # so network capacity is identical to the full model.
        return x if flags["use_static"] else np.zeros_like(x)

    ds_train = MODSDataset(data["Xr_tr"], data["Xd_tr"], _static(data["Xs_tr"]), data["ym_tr"], data["yo_tr"])
    ds_sv = MODSDataset(data["Xr_sv"], data["Xd_sv"], _static(data["Xs_sv"]), data["ym_sv"], data["yo_sv"])
    ds_test = MODSDataset(data["Xr_te"], data["Xd_te"], _static(data["Xs_te"]), data["ym_te"], data["yo_te"])
    dl_sv = DataLoader(ds_sv, batch_size=64, shuffle=False, num_workers=0)
    dl_test = DataLoader(ds_test, batch_size=64, shuffle=False, num_workers=0)

    if precomputed_models is not None:
        logger.info("  Reusing the headline ensemble (same seeds) - not retrained.")
        models = precomputed_models
        epoch_log0 = None
    else:
        model_kwargs = dict(
            d_raw=data["Xr_tr"].shape[-1],
            d_dbn=data["Xd_tr"].shape[-1] if flags["use_dbn"] else 1,
            n_static=data["Xs_tr"].shape[-1],
            cfg=cfg, use_dbn=flags["use_dbn"], use_gate=flags["use_gate"],
        )
        dl_train = make_weighted_train_loader(ds_train, data["ym_tr"], cfg)
        models, epoch_logs = train_ensemble(
            model_kwargs, dl_train, dl_sv, cfg, logger,
            n_members=cfg.n_ensemble_main,
            use_multi_task=flags["use_multi_task"],
            base_seed=cfg.ensemble_base_seed,
        )
        epoch_log0 = epoch_logs[0]
        pd.DataFrame(epoch_log0).to_csv(output_dir / f"{ablation_name}_epoch_log_seed0.csv", index=False)
        torch.save(models[0].state_dict(), output_dir / f"{ablation_name}_model_seed0.pt")

    seed_pm, seed_pmo = [], []
    for m in models:
        _, _, pm, pmo = _predict_probs(m, dl_test, cfg.device)
        seed_pm.append(pm)
        seed_pmo.append(pmo)
    pm_ens = np.mean(seed_pm, axis=0)
    pmo_ens = np.mean(seed_pmo, axis=0)

    metrics, _, _ = _format_metrics(data["ym_te"], data["yo_te"], pm_ens, pmo_ens, cfg, logger, ablation_name)
    if not flags["use_multi_task"]:
        for k in list(metrics):
            if k.startswith("Mort28d_"):
                metrics[k] = "N/A (mortality head not trained)"

    return {
        "name": ablation_name,
        "flags": flags,
        "metrics": metrics,
        "pred_mods": pm_ens,
        "pred_mort": pmo_ens if flags["use_multi_task"] else None,
        "seed_pred_mods": seed_pm,
        "epoch_log": epoch_log0,
    }


def run_ablation_study(
    data: Dict[str, np.ndarray],
    cfg: PipelineConfig,
    logger: logging.Logger,
    output_dir: Path,
    main_models: List[HybridModel],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run all variants and the paired contrasts. Writes:
        ablation_summary.csv         per-variant test metrics (+ seed spread)
        ablation_paired_deltas.csv   paired-bootstrap component contributions
    """
    ablation_dir = output_dir / "ablations"
    ablation_dir.mkdir(parents=True, exist_ok=True)
    y = data["ym_te"]

    results: Dict[str, Dict[str, Any]] = {}
    for name in ABLATION_VARIANTS:
        results[name] = run_single_ablation(
            name, data, cfg, logger, ablation_dir,
            precomputed_models=main_models if name == "Full_Model" else None,
        )

    # ---- Per-variant summary ----
    rows = []
    for name, r in results.items():
        seed_auroc = [roc_auc_score(y, p) for p in r["seed_pred_mods"]]
        seed_auprc = [average_precision_score(y, p) for p in r["seed_pred_mods"]]
        row = {"Variant": name, **{k: int(v) for k, v in r["flags"].items()},
               "n_seeds": len(r["seed_pred_mods"])}
        for task in ["MODS", "Mort28d"]:
            for metric in ["AUROC", "AUPRC", "Brier"]:
                row[f"{task}_{metric}_ensemble"] = r["metrics"].get(f"{task}_{metric}", "N/A")
        row["MODS_AUROC_per_seed_mean_sd"] = f"{np.mean(seed_auroc):.3f} +/- {np.std(seed_auroc, ddof=1):.3f}"
        row["MODS_AUPRC_per_seed_mean_sd"] = f"{np.mean(seed_auprc):.3f} +/- {np.std(seed_auprc, ddof=1):.3f}"
        rows.append(row)
    df_summary = pd.DataFrame(rows)
    df_summary.to_csv(output_dir / "ablation_summary.csv", index=False)

    # ---- Paired contrasts ----
    delta_rows = []
    for component, ref, alt in ABLATION_CONTRASTS:
        r_ref, r_alt = results[ref], results[alt]
        for metric_name, fn in [("AUROC", roc_auc_score), ("AUPRC", average_precision_score)]:
            d, lo, hi, p = paired_bootstrap_delta(
                y, r_ref["pred_mods"], r_alt["pred_mods"], fn, 2000, cfg.seed
            )
            seed_d = [fn(y, a) - fn(y, b) for a, b in zip(r_ref["seed_pred_mods"], r_alt["seed_pred_mods"])]
            delta_rows.append({
                "Component": component, "Task": "MODS", "Metric": metric_name,
                "Reference": ref, "Without": alt,
                **_fmt_delta(d, lo, hi, p),
                "per_seed_delta_mean_sd": f"{np.mean(seed_d):+.3f} +/- {np.std(seed_d, ddof=1):.3f}",
                "seeds_reference_better": f"{int(np.sum(np.array(seed_d) > 0))}/{len(seed_d)}",
            })
        # Mortality contrasts only where both variants trained the mortality head
        if r_ref["pred_mort"] is not None and r_alt["pred_mort"] is not None:
            for metric_name, fn in [("AUROC", roc_auc_score), ("AUPRC", average_precision_score)]:
                d, lo, hi, p = paired_bootstrap_delta(
                    data["yo_te"], r_ref["pred_mort"], r_alt["pred_mort"], fn, 2000, cfg.seed
                )
                delta_rows.append({
                    "Component": component, "Task": "Mort28d", "Metric": metric_name,
                    "Reference": ref, "Without": alt, **_fmt_delta(d, lo, hi, p),
                    "per_seed_delta_mean_sd": "", "seeds_reference_better": "",
                })
    df_delta = pd.DataFrame(delta_rows)
    df_delta.to_csv(output_dir / "ablation_paired_deltas.csv", index=False)

    logger.info(f"\nAblation summary (held-out test set):\n{df_summary.to_string()}")
    logger.info(
        "\nPaired contributions (Delta = reference - without; >0 means the "
        f"component helps):\n{df_delta.to_string()}"
    )
    return df_summary, df_delta


def run_classical_dbn_ablation(
    flat_train_with: np.ndarray, flat_test_with: np.ndarray,
    flat_train_without: np.ndarray, flat_test_without: np.ndarray,
    y_mods_train: np.ndarray, y_mods_test: np.ndarray,
    cfg: PipelineConfig, logger: logging.Logger,
) -> pd.DataFrame:
    """Model-agnostic DBN check: same learner, with vs without DBN features."""
    rows = []

    def _fit_predict(kind: str, Xtr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
        if kind == "XGBoost":
            spw = float((1 - y_mods_train.mean()) / (y_mods_train.mean() + 1e-6))
            mdl = XGBClassifier(
                n_estimators=300, max_depth=4, learning_rate=0.05,
                scale_pos_weight=spw, subsample=0.8, colsample_bytree=0.8,
                random_state=cfg.seed, eval_metric="logloss", verbosity=0,
            )
        else:
            mdl = LogisticRegression(class_weight="balanced", max_iter=2000, C=0.1,
                                     solver="lbfgs", random_state=cfg.seed)
        mdl.fit(Xtr, y_mods_train)
        return mdl.predict_proba(Xte)[:, 1]

    learners = (["XGBoost"] if HAS_XGB else []) + ["Logistic_Regression"]
    for kind in learners:
        p_with = _fit_predict(kind, flat_train_with, flat_test_with)
        p_without = _fit_predict(kind, flat_train_without, flat_test_without)
        for metric_name, fn in [("AUROC", roc_auc_score), ("AUPRC", average_precision_score)]:
            d, lo, hi, p = paired_bootstrap_delta(y_mods_test, p_with, p_without, fn, 2000, cfg.seed)
            rows.append({
                "Learner": kind, "Task": "MODS", "Metric": metric_name,
                "with_DBN": round(fn(y_mods_test, p_with), 4),
                "without_DBN": round(fn(y_mods_test, p_without), 4),
                **_fmt_delta(d, lo, hi, p),
            })
    df = pd.DataFrame(rows)
    logger.info(f"\nModel-agnostic DBN ablation (MODS, test set):\n{df.to_string()}")
    return df


# =============================================================================
# 12. MAIN PIPELINE ORCHESTRATOR
# =============================================================================
def parse_args(argv: Optional[List[str]] = None):
    import argparse
    ap = argparse.ArgumentParser(description="Hybrid DBN-Transformer MODS pipeline")
    ap.add_argument("--obs-hours", type=int, default=24, choices=[24, 48],
                    help="Predictor window length. Outcome = ICU days after it, up to day 7. "
                         "24 -> outcome days 2-7 (primary); 48 -> outcome days 3-7 (sensitivity).")
    ap.add_argument("--output-dir", default=None,
                    help="Default: outputs/pipeline_obs<obs-hours>h")
    ap.add_argument("--download", action="store_true",
                    help="Download any missing MIMIC-IV tables from BigQuery into the cache first "
                         "(needs GCP_PROJECT or --gcp-project and PhysioNet-linked credentials).")
    ap.add_argument("--gcp-project", default=None)
    ap.add_argument("--cache-dir", default=None,
                    help="Parquet cache directory (default: <repo>/data/cache)")
    ap.add_argument("--skip-interpretability", action="store_true",
                    help="Skip SHAP / integrated gradients / attention (slow on CPU).")
    ap.add_argument("--skip-ablation", action="store_true")
    return ap.parse_args(argv)


def main(argv: Optional[List[str]] = None):
    """Execute the full hybrid DBN-Transformer pipeline."""
    args = parse_args(argv)
    cfg = PipelineConfig(obs_hours=args.obs_hours)
    cache_dir = args.cache_dir or os.getenv("MIMIC_CACHE_DIR")
    if cache_dir:
        cfg.cache_dir = cache_dir
        os.environ["MIMIC_CACHE_DIR"] = cache_dir  # data/loader.py writes here

    if args.download:
        root = str(Path(__file__).resolve().parent.parent)
        if root not in sys.path:
            sys.path.insert(0, root)
        from data.loader import load_mimic_tables
        load_mimic_tables(args.gcp_project)

    # ---- Initialisation ----
    output_root = Path(args.output_dir or f"outputs/pipeline_obs{cfg.obs_hours}h")
    output_root.mkdir(parents=True, exist_ok=True)

    # Create subdirectories
    for subdir in [
        "figures", "logs", "models", "shap", "attention",
        "integrated_grad", "ablations",
    ]:
        (output_root / subdir).mkdir(parents=True, exist_ok=True)

    logger = setup_logging(output_root)
    logger.info("=" * 70)
    logger.info("  Hybrid DBN-Transformer Pipeline")
    logger.info("  MODS & 28-Day Mortality Prediction in Trauma Patients")
    logger.info("=" * 70)

    logger.info(f"Configuration: {cfg}")
    first_day, last_day = cfg.outcome_days
    logger.info(
        f"Prediction design: predictors [0, {cfg.obs_hours}h) | "
        f"outcome ICU days {first_day}-{last_day} "
        f"[{cfg.obs_hours}h, {cfg.outcome_end_hours}h) | no overlap"
    )

    # Set random seeds for reproducibility
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    # ---- 1. Data Loading ----
    loader = MIMICDataLoader(cfg, logger)
    tables = loader.load_all()
    cohort = loader.build_cohort(tables)

    # ---- 2. Feature Engineering ----
    fe = FeatureEngineer(cfg, logger)
    # Predictor events: [0, obs_hours) only. These are the ONLY events that
    # reach features, static summaries, severity baselines and the DBN.
    events = fe.build_events(tables, cohort)
    assert events["hours_in"].max() < cfg.obs_hours
    # Label events: [0, outcome_end_hours). Used ONLY to define the outcome.
    label_events = fe.build_events(tables, cohort, max_hours=cfg.outcome_end_hours)
    cohort = fe.compute_mods(label_events, cohort)
    del label_events
    interventions = fe.build_interventions(tables, cohort)
    static_ext = fe.build_extended_static(tables, cohort, events=events)
    severity_df = fe.compute_severity_baselines(events, cohort)

    # ---- 3. Three-Way Split by De-Identified Admission Year ----
    c_train, c_sv, c_test = split_cohort_three_way(
        cohort, cfg.train_frac, cfg.stopval_frac, logger=logger
    )

    def filter_by_stay_ids(df: pd.DataFrame, valid_ids: set) -> pd.DataFrame:
        return df[df["stay_id"].isin(valid_ids)].reset_index(drop=True)

    sids_train = set(c_train["stay_id"].astype(int))
    sids_sv = set(c_sv["stay_id"].astype(int))
    sids_test = set(c_test["stay_id"].astype(int))

    # ---- 4. Build Tensors (statistics fit on TRAIN ONLY) ----
    Xt_train, Xs_train, meta_train = fe.build_tensor(
        c_train,
        filter_by_stay_ids(events, sids_train),
        filter_by_stay_ids(interventions, sids_train),
        filter_by_stay_ids(static_ext, sids_train),
        fit=True,
    )
    Xt_sv, Xs_sv, meta_sv = fe.build_tensor(
        c_sv,
        filter_by_stay_ids(events, sids_sv),
        filter_by_stay_ids(interventions, sids_sv),
        filter_by_stay_ids(static_ext, sids_sv),
        fit=False,
    )
    Xt_test, Xs_test, meta_test = fe.build_tensor(
        c_test,
        filter_by_stay_ids(events, sids_test),
        filter_by_stay_ids(interventions, sids_test),
        filter_by_stay_ids(static_ext, sids_test),
        fit=False,
    )

    y_mods_train = meta_train["mods_label"].values.astype(np.float32)
    y_mort_train = meta_train["mortality_28d"].values.astype(np.float32)
    y_mods_sv = meta_sv["mods_label"].values.astype(np.float32)
    y_mort_sv = meta_sv["mortality_28d"].values.astype(np.float32)
    y_mods_test = meta_test["mods_label"].values.astype(np.float32)
    y_mort_test = meta_test["mortality_28d"].values.astype(np.float32)

    # ---- 5. Dynamic Bayesian Network ----
    phys_vars = cfg.phys_names
    dbn = LinearGaussianDBN(cfg, logger)
    dbn.fit(Xt_train, phys_vars)

    # Report nMAE on both train (in-sample) and test (held-out)
    nmae_train = dbn.validate(Xt_train, label="train, in-sample")
    nmae_test = dbn.validate(Xt_test, label="test, held-out")

    # MI-based variable selection (uses training labels only)
    dbn.select_informative_vars(Xt_train, y_mods_train)

    # Extract DBN features
    X_dbn_train = dbn.extract_features(Xt_train)
    X_dbn_sv = dbn.extract_features(Xt_sv)
    X_dbn_test = dbn.extract_features(Xt_test)
    logger.info(
        f"DBN features: {X_dbn_train.shape} | Raw features: {Xt_train.shape}"
    )

    # ---- 6. Classical Baselines ----
    # Flatten for sklearn-compatible models
    flat_train = np.concatenate([
        Xt_train.reshape(len(Xt_train), -1),
        X_dbn_train.reshape(len(X_dbn_train), -1),
        Xs_train,
    ], axis=1)
    flat_test = np.concatenate([
        Xt_test.reshape(len(Xt_test), -1),
        X_dbn_test.reshape(len(X_dbn_test), -1),
        Xs_test,
    ], axis=1)

    baseline_results, lr_models, xgb_mods_pred, xgb_mort_pred = evaluate_classical_baselines(
        flat_train, flat_test,
        y_mods_train, y_mort_train,
        y_mods_test, y_mort_test,
        cfg, logger,
    )

    severity_results = evaluate_severity_baselines(
        severity_df[severity_df["stay_id"].isin(sids_test)],
        meta_test, cfg, logger,
    )

    # Standalone DBN risk score
    n_active = len(dbn.active_vars) if dbn.active_vars else len(phys_vars)
    dbn_residuals = X_dbn_test[:, :, n_active:2 * n_active]
    dbn_risk_score = np.abs(dbn_residuals).mean(axis=(1, 2))
    risk_range = dbn_risk_score.max() - dbn_risk_score.min()
    dbn_risk_score = (dbn_risk_score - dbn_risk_score.min()) / (risk_range + 1e-6)

    # ---- 7. Hybrid Model Training (Ensemble) ----
    d_raw, d_dbn, n_static = Xt_train.shape[-1], X_dbn_train.shape[-1], Xs_train.shape[-1]
    model_kwargs = dict(
        d_raw=d_raw, d_dbn=d_dbn, n_static=n_static,
        cfg=cfg, use_dbn=True, use_gate=True,
    )

    # Build data loaders
    ds_train = MODSDataset(Xt_train, X_dbn_train, Xs_train, y_mods_train, y_mort_train)
    ds_sv = MODSDataset(Xt_sv, X_dbn_sv, Xs_sv, y_mods_sv, y_mort_sv)
    ds_test = MODSDataset(Xt_test, X_dbn_test, Xs_test, y_mods_test, y_mort_test)

    dl_train = make_weighted_train_loader(ds_train, y_mods_train, cfg)
    dl_sv = DataLoader(ds_sv, batch_size=64, shuffle=False, num_workers=0)
    dl_test = DataLoader(ds_test, batch_size=64, shuffle=False, num_workers=0)

    logger.info(f"Training Hybrid model ensemble (n_members={cfg.n_ensemble_main})...")
    ensemble_models, ensemble_epoch_logs = train_ensemble(
        model_kwargs, dl_train, dl_sv, cfg, logger,
        n_members=cfg.n_ensemble_main,
        use_multi_task=True,
        base_seed=cfg.ensemble_base_seed,
    )

    # ---- 8. Final Evaluation on Held-Out Test Set ----
    logger.info("\n" + "=" * 50)
    logger.info("FINAL EVALUATION ON HELD-OUT TEST SET")
    logger.info("=" * 50)

    # Ensemble evaluation
    hybrid_results, p_hyb_mods, p_hyb_mort = evaluate_ensemble(
        ensemble_models, dl_test, cfg, logger, label="Hybrid"
    )

    # Single-seed evaluation (for transparency)
    single_results, _, _ = evaluate_model(
        ensemble_models[0], dl_test, cfg, logger, label="Hybrid_SingleSeed"
    )

    # Paired comparison Hybrid vs XGBoost on the same test patients
    model_cmp_rows = []
    for task, y_te, p_h, p_x in [
        ("MODS", y_mods_test, p_hyb_mods, xgb_mods_pred),
        ("Mort28d", y_mort_test, p_hyb_mort, xgb_mort_pred),
    ]:
        if p_x is None:
            continue
        for metric_name, fn in [("AUROC", roc_auc_score), ("AUPRC", average_precision_score)]:
            d, lo, hi, p = paired_bootstrap_delta(y_te, p_h, p_x, fn, 2000, cfg.seed)
            model_cmp_rows.append({
                "Comparison": "Hybrid - XGBoost", "Task": task, "Metric": metric_name,
                **_fmt_delta(d, lo, hi, p),
            })
    df_model_cmp = pd.DataFrame(model_cmp_rows)
    df_model_cmp.to_csv(output_root / "paired_hybrid_vs_xgboost.csv", index=False)
    logger.info(f"\nPaired Hybrid vs XGBoost (test set):\n{df_model_cmp.to_string()}")

    # ---- 9. Decision Curve Analysis ----
    p_lr_mods = lr_models["MODS"].predict_proba(flat_test)[:, 1]
    p_lr_mort = lr_models["Mort28d"].predict_proba(flat_test)[:, 1]

    dca_mods = decision_curve_analysis(y_mods_test, {
        "Hybrid": p_hyb_mods,
        "XGBoost": xgb_mods_pred,
        "Logistic_Regression": p_lr_mods,
        "Standalone_DBN_risk": dbn_risk_score,
    })
    dca_mort = decision_curve_analysis(y_mort_test, {
        "Hybrid": p_hyb_mort,
        "XGBoost": xgb_mort_pred,
        "Logistic_Regression": p_lr_mort,
    })

    # ---- 10. Generate All Figures ----
    logger.info("\nGenerating figures...")
    fig_dir = output_root / "figures"

    # Training curves
    plot_training_dynamics(ensemble_epoch_logs[0], fig_dir, "training_curve_seed0")

    # Prediction distributions
    mods_predictions = {
        "Hybrid": p_hyb_mods,
        "XGBoost": xgb_mods_pred,
        "Logistic_Regression": p_lr_mods,
        "Standalone_DBN_risk": dbn_risk_score,
    }
    mort_predictions = {
        "Hybrid": p_hyb_mort,
        "XGBoost": xgb_mort_pred,
        "Logistic_Regression": p_lr_mort,
    }

    # ROC, PR, Calibration, DCA
    for task, preds, y_true in [
        ("MODS", mods_predictions, y_mods_test),
        ("Mortality", mort_predictions, y_mort_test),
    ]:
        plot_roc_curves(preds, y_true, fig_dir, task)
        plot_pr_curves(preds, y_true, fig_dir, task)
        plot_calibration_curves(preds, y_true, fig_dir, task)

    plot_decision_curves(dca_mods, fig_dir, "MODS")
    plot_decision_curves(dca_mort, fig_dir, "Mortality")

    if not args.skip_interpretability:
        # Attention heatmaps
        plot_attention_heatmaps(
            ensemble_models, X_dbn_test, Xt_test, Xs_test,
            y_mods_test, cfg, output_root, logger,
        )

        # SHAP analysis (on first ensemble member)
        run_shap_analysis(
            ensemble_models[0],
            X_dbn_train, Xt_train, Xs_train,
            X_dbn_test, Xt_test, Xs_test,
            cfg, phys_vars, output_root, logger,
        )

        # Integrated Gradients
        run_integrated_gradients(
            ensemble_models[0],
            Xt_test, X_dbn_test, Xs_test,
            y_mods_test, cfg, output_root, logger,
        )

    # ---- 11. Main results (saved before the ablation so they survive it) ----
    all_results_df = pd.DataFrame(
        [hybrid_results, single_results] + baseline_results + severity_results
    )
    all_results_df.to_csv(output_root / "final_results.csv", index=False)
    plot_results_summary_table(all_results_df, fig_dir)

    # ---- 12. Ablation Study ----
    if not args.skip_ablation:
        logger.info("\nRunning ablation study...")
        ablation_data = dict(
            Xr_tr=Xt_train, Xd_tr=X_dbn_train, Xs_tr=Xs_train,
            Xr_sv=Xt_sv, Xd_sv=X_dbn_sv, Xs_sv=Xs_sv,
            Xr_te=Xt_test, Xd_te=X_dbn_test, Xs_te=Xs_test,
            ym_tr=y_mods_train, yo_tr=y_mort_train,
            ym_sv=y_mods_sv, yo_sv=y_mort_sv,
            ym_te=y_mods_test, yo_te=y_mort_test,
        )
        run_ablation_study(ablation_data, cfg, logger, output_root, ensemble_models)

        flat_train_nodbn = np.concatenate([Xt_train.reshape(len(Xt_train), -1), Xs_train], axis=1)
        flat_test_nodbn = np.concatenate([Xt_test.reshape(len(Xt_test), -1), Xs_test], axis=1)
        run_classical_dbn_ablation(
            flat_train, flat_test, flat_train_nodbn, flat_test_nodbn,
            y_mods_train, y_mods_test, cfg, logger,
        ).to_csv(output_root / "ablation_classical_dbn.csv", index=False)

    # Save DCA data
    dca_mods.to_csv(output_root / "dca_mods.csv", index=False)
    dca_mort.to_csv(output_root / "dca_mortality.csv", index=False)

    # Save test predictions
    meta_test.to_csv(output_root / "test_metadata.csv", index=False)
    pd.DataFrame({
        "stay_id": meta_test["stay_id"].values,
        "mods_label": y_mods_test,
        "mods_pred_ensemble": p_hyb_mods,
        "mortality_label": y_mort_test,
        "mortality_pred_ensemble": p_hyb_mort,
    }).to_csv(output_root / "test_predictions.csv", index=False)

    # Save model checkpoints
    models_dir = output_root / "models"
    for i, model in enumerate(ensemble_models):
        torch.save(
            model.state_dict(),
            models_dir / f"hybrid_model_ensemble_seed{i}.pt"
        )

    # Save summary statistics
    with open(output_root / "dbn_nmae_summary.json", "w") as f:
        json.dump({
            "nmae_train_in_sample": nmae_train,
            "nmae_test_held_out": nmae_test,
        }, f, indent=2)

    with open(output_root / "cohort_summary.json", "w") as f:
        json.dump({
            "predictor_window_hours": [0, cfg.obs_hours],
            "outcome_icu_days": list(cfg.outcome_days),
            "outcome_window_hours": [cfg.obs_hours, cfg.outcome_end_hours],
            "min_icu_los_hours": cfg.min_icu_hours,
            "mods_definition": ">=2 organ failures on the same ICU day (24-h block)",
            "n_seeds_main_and_ablation": cfg.n_ensemble_main,
            "n_total_after_all_filters": int(len(cohort)),
            "n_mods_test": int(c_test["mods_label"].sum()),
            "n_deaths_test": int(c_test["mortality_28d"].sum()),
            "n_train": int(len(c_train)),
            "n_stopval": int(len(c_sv)),
            "n_test": int(len(c_test)),
            "mods_prevalence_train": float(c_train["mods_label"].mean()),
            "mods_prevalence_test": float(c_test["mods_label"].mean()),
            "mortality_prevalence_train": float(c_train["mortality_28d"].mean()),
            "mortality_prevalence_test": float(c_test["mortality_28d"].mean()),
        }, f, indent=2)

    logger.info("\n" + "=" * 70)
    logger.info("  PIPELINE COMPLETED SUCCESSFULLY")
    logger.info(f"  All outputs saved to: {output_root.resolve()}")
    logger.info("  >>> Copy cohort_summary.json and dbn_nmae_summary.json values")
    logger.info("      directly into the manuscript. <<<")
    logger.info("=" * 70)

    return ensemble_models, dbn, fe


if __name__ == "__main__":
    main()