"""
data/loader.py
==============
Handles remote queries targeting the PhysioNet MIMIC-IV v2.2 relational schemas
hosted on Google BigQuery (Section B).

Caching:  All downloaded tables are saved as Parquet files under data/cache/.
          Subsequent runs load from cache instead of re-querying BigQuery,
          cutting startup time from ~60–90 min down to ~10–30 seconds.
          Cache survives --fresh (which only clears model checkpoints).
          To force a full re-download: delete data/cache/ manually.
"""

# ========== MUST BE FIRST (after docstring) ==========
from __future__ import annotations
# ====================================================

# Add project root to sys.path so that 'configs' and 'utils' are found
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import os
from typing import Dict, Optional
import pandas as pd
from utils.logging_utils import get_logger

logger = get_logger(__name__)

CHARTEVENTS_ITEMIDS = {
    "heart_rate": 220045, "sbp": 220179, "dbp": 220180, "map": 220052,
    "resp_rate": 220210, "spo2": 220277, "temperature": 223761,
    "gcs_total": 223900, "fio2": 223835, "glucose": 220621,
}

LABEVENTS_ITEMIDS = {
    "pao2": 50821, "paco2": 50818, "ph": 50820, "lactate": 50813,
    "creatinine": 50912, "bilirubin": 50885, "platelet": 51265,
    "wbc": 51301, "hemoglobin": 51222, "urine_out": 51108,
}

# Persistent cache directory — survives --fresh runs.
# Set MIMIC_CACHE_DIR (or pass --cache-dir to the pipeline) to keep the data
# outside synced folders such as OneDrive.
_CACHE_DIR = os.getenv(
    "MIMIC_CACHE_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache"),
)


def _cache_path(name: str) -> str:
    return os.path.join(_CACHE_DIR, f"{name}.parquet")


def _load_cached(name: str) -> pd.DataFrame | None:
    path = _cache_path(name)
    if os.path.exists(path):
        logger.info(f"  [cache HIT] {name} ← {path}")
        return pd.read_parquet(path)
    return None


def _save_cache(name: str, df: pd.DataFrame) -> None:
    os.makedirs(_CACHE_DIR, exist_ok=True)
    df.to_parquet(_cache_path(name), index=False)
    logger.info(f"  [cache SAVE] {name} → {_cache_path(name)} ({len(df):,} rows)")


def _query(client, name: str, sql: str) -> pd.DataFrame:
    """Run a BigQuery query and cache the result to Parquet."""
    cached = _load_cached(name)
    if cached is not None:
        return cached
    logger.info(f"Downloading {name} from BigQuery …")
    job = client.query(sql)
    try:
        # Fast path (Storage Read API); may require billing to be enabled.
        df = job.to_dataframe(create_bqstorage_client=True)
    except Exception as exc:
        # BigQuery sandbox / no billing: fall back to the free REST download.
        logger.info(f"  Storage API unavailable ({type(exc).__name__}); using standard download.")
        df = job.to_dataframe(create_bqstorage_client=False)
    _save_cache(name, df)
    return df


def load_mimic_tables(gcp_project: Optional[str] = None) -> Dict[str, pd.DataFrame]:
    """
    Extracts high-dimensional multimodal source tables from BigQuery.
    Tables are cached to data/cache/*.parquet after the first download.
    Subsequent runs load instantly from cache (~10–30 s vs ~60–90 min).

    To force a fresh download, delete the data/cache/ directory.
    """
    from google.cloud import bigquery

    project = gcp_project or os.getenv("GCP_PROJECT", "your-gcp-project-id")
    client = bigquery.Client(project=project)
    logger.info(f"BigQuery client ready — project: {project}")
    logger.info(f"Cache directory: {_CACHE_DIR}")

    tables: Dict[str, pd.DataFrame] = {}

    tables["admissions"] = _query(client, "admissions", """
        SELECT hadm_id, subject_id, admittime, dischtime, deathtime, hospital_expire_flag
        FROM `physionet-data.mimiciv_2_2_hosp.admissions`
    """)

    tables["patients"] = _query(client, "patients", """
        SELECT subject_id, gender, anchor_age, anchor_year, dod
        FROM `physionet-data.mimiciv_2_2_hosp.patients`
    """)

    tables["icustays"] = _query(client, "icustays", """
        SELECT stay_id, subject_id, hadm_id, intime, outtime, first_careunit
        FROM `physionet-data.mimiciv_2_2_icu.icustays`
    """)

    tables["diagnoses"] = _query(client, "diagnoses", """
        SELECT hadm_id, icd_code, icd_version
        FROM `physionet-data.mimiciv_2_2_hosp.diagnoses_icd`
    """)

    ce_ids = ", ".join(str(v) for v in CHARTEVENTS_ITEMIDS.values())
    tables["chartevents"] = _query(client, "chartevents", f"""
        SELECT stay_id, charttime, itemid, valuenum
        FROM `physionet-data.mimiciv_2_2_icu.chartevents`
        WHERE itemid IN ({ce_ids}) AND valuenum IS NOT NULL
    """)

    le_ids = ", ".join(str(v) for v in LABEVENTS_ITEMIDS.values())
    tables["labevents"] = _query(client, "labevents_raw", f"""
        SELECT hadm_id, charttime, itemid, valuenum
        FROM `physionet-data.mimiciv_2_2_hosp.labevents`
        WHERE itemid IN ({le_ids}) AND valuenum IS NOT NULL
    """)

    # Re-map lab entries to ICU stay IDs (do this even when loading from cache
    # since the merged result depends on the icustays table)
    labevents_merged_path = _cache_path("labevents")
    if os.path.exists(labevents_merged_path):
        tables["labevents"] = pd.read_parquet(labevents_merged_path)
        logger.info(f"  [cache HIT] labevents (merged) ← {labevents_merged_path}")
    else:
        icu_map = tables["icustays"][["stay_id", "hadm_id"]].drop_duplicates()
        tables["labevents"] = (
            tables["labevents"]
            .merge(icu_map, on="hadm_id", how="left")
            .dropna(subset=["stay_id"])
            .assign(stay_id=lambda df: df["stay_id"].astype(int))
        )
        _save_cache("labevents", tables["labevents"])

    tables["procedureevents"] = _query(client, "procedureevents", """
        SELECT stay_id, starttime, itemid, value
        FROM `physionet-data.mimiciv_2_2_icu.procedureevents`
        WHERE itemid IN (
            225792,
            225794,
            225441,
            229268,
            225158
        )
    """)

    # ======== ADD INPUTEVENTS FOR VASOPRESSORS ========
    tables["inputevents"] = _query(client, "inputevents", """
        SELECT stay_id, starttime, endtime, itemid, amount
        FROM `physionet-data.mimiciv_2_2_icu.inputevents`
        WHERE itemid IN (221906, 221749, 221662, 222315, 221986, 229617)
    """)
    # ===================================================

    logger.info("=== All MIMIC-IV tables loaded successfully ===")
    return tables


if __name__ == "__main__":
    # Quick test: load all tables
    load_mimic_tables()