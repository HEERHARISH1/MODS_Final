# Revised Results: Temporal-Overlap Fix and Corrected Ablation

MIMIC-IV v2.2 · trauma ICU cohort · held-out temporal test set · 5-seed ensembles · 95% bootstrap CIs (1,000 resamples; paired comparisons 2,000)

This document reports the re-run requested in the reviewer comments:

1. **Resolve the 24–48 h temporal overlap** between predictors and the MODS outcome, and repeat the principal experiment.
2. **Correct the ablation methodology** and establish the actual contribution of multi-task learning and the DBN features.

All numbers below come from the aggregate summary files in [`results/obs24h/`](results/obs24h/) (primary) and [`results/obs48h/`](results/obs48h/) (sensitivity): `final_results.csv`, `ablation_*.csv`, `paired_hybrid_vs_xgboost.csv`, `cohort_summary.json` and `dbn_nmae_summary.json`. The ROC, PR, calibration and decision-curve figures for the primary analysis are in [`figures/`](figures/) (`fig_roc_mods`, `fig_pr_mods`, `fig_roc_mortality`, `fig_pr_mortality`, `fig_calibration_*`, `fig_dca_*`; .png and .pdf). No patient-level data or predictions are included.

> The runs were repeated after the No Gate fix (§1.3) and reproduced the earlier runs exactly for every result except the No Gate variant. All numbers below are from the repeated runs.

---

## 1. What was wrong and what changed

### 1.1 Temporal leakage (more severe than the reviewer described)

The previous pipeline used 0–48 h data as predictors and labelled MODS on ICU days 2–7. However, the MODS label was computed from the **same event table as the predictors**, which had already been truncated to 0–48 h. In practice, the "days 2–7" label was therefore computed only from **day-2 (24–48 h) data**, and every measurement that defined the outcome was also a model input. This is direct outcome leakage, not only a window overlap.

| | Previous design | Revised design (primary) | Sensitivity analysis |
|---|---|---|---|
| Predictor window | 0–48 h | **0–24 h** | 0–48 h |
| Outcome window | "days 2–7", effectively 24–48 h only | **ICU days 2–7 (24–168 h)** | ICU days 3–7 (48–168 h) |
| Data used for the label | Predictor events (truncated) | Separate events extracted to 168 h | Separate events extracted to 168 h |
| Overlap | Complete | **None** | None |
| Prevalent-MODS exclusion | Day 1 | Day 1 | Days 1–2 |
| Minimum ICU stay | 24 h | 24 h (in ICU at prediction time) | 48 h |

The primary design follows the reviewer's suggestion ("use information available only during the first 24 hours"). The pipeline now refuses to compute labels from events that end inside the predictor window.

### 1.2 Other fixes in the same run

- **ICU length of stay removed from static features.** `icu_los_h = min(LOS, 48 h)` encoded whether the patient had left the ICU before the window closed, which is not known at prediction time. Static features are now: age, sex, ISS proxy, chest injury, weight, SAPS-II proxy, first-24 h vasopressor / ventilation / invasive line, first-24 h minimum platelets (10 features).
- **MODS definition made explicit:** ≥2 organ failures on the **same** ICU day (24-h block from ICU admission), on any day in the outcome window. Failures are not accumulated across days.

### 1.3 Ablation methodology

| Problem in the previous ablation | Correction |
|---|---|
| Ablations used 3 seeds (base seed 2000); the main model used 5 seeds (base seed 100). The ablation "Full_Model" was therefore a different model from the headline result. | All variants use the same 5 seeds as the main model. Full_Model **is** the headline ensemble and is reused, not retrained. |
| Variants were compared by looking at separate, overlapping CIs. | Paired bootstrap on the same test patients: Δ = metric(with component) − metric(without), with 95% CI and two-sided p-value. |
| No_MultiTask reported mortality metrics from an untrained mortality head. | Reported as N/A. |
| DBN and multi-task were each removed only once, so an interaction could not be seen. | 2×2 factorial: DBN on/off × multi-task on/off. |
| No information on seed-to-seed variability. | Per-seed mean ± SD, and the number of seeds (out of 5) on which the component helped. |
| The DBN contribution was measured only inside the hybrid network. | Also tested model-agnostically: XGBoost and LR trained with vs without the DBN feature block. |
| **No Gate bug:** with the gate disabled, the gate became an identity function, so `fused * gate(fused)` became `fused * fused`. "No Gate" therefore squared the fused features instead of removing the gate. | Fixed: the gate multiplication is applied only when the gate is enabled. Both analyses were re-run after the fix. |

---

## 2. Cohort (primary analysis, 0–24 h predictors)

| | Total | Train | Early-stop validation | Test |
|---|---|---|---|---|
| Patients | **614** | 430 | 92 | 92 |
| MODS, n (%) | | 102 (23.7%) | | **27 (29.3%)** |
| 28-day deaths, n (%) | | 26 (6.0%) | | **6 (6.5%)** |

Split by de-identified admission year (earliest → train, latest → test). This 614 / 430 / 92 / 92 cohort is the one reported throughout the paper.

DBN one-step reconstruction error (nMAE): 0.558 train (in-sample), 0.646 test.

**MI gate (K):** retained **2 of 20** variables (MI ≥ 0.02): diastolic blood pressure and GCS total, giving 6 DBN features per time step (prediction, residual and σ for each of the 2 variables, over 5 transitions). In the 48 h sensitivity run it retained 7 of 20: SpO₂, GCS total, FiO₂, glucose, pH, lactate, bilirubin.

---

## 3. Principal experiment, leakage-free (0–24 h predictors → MODS days 2–7)

### 3.1 Held-out test set (n = 92)

| Model | MODS AUROC | MODS AUPRC | MODS Brier | 28-d mortality AUROC | 28-d mortality AUPRC | Mortality Brier |
|---|---|---|---|---|---|---|
| **Hybrid (5-seed ensemble)** | **0.766** (0.648–0.880) | **0.643** (0.450–0.810) | 0.256 (0.238–0.273) | 0.686 (0.502–0.841) | 0.117 (0.048–0.278) | 0.157 (0.143–0.173) |
| Hybrid (single seed) | 0.755 (0.641–0.869) | 0.606 (0.415–0.777) | 0.272 | 0.694 (0.502–0.858) | 0.119 (0.046–0.298) | 0.154 |
| XGBoost | 0.753 (0.629–0.861) | 0.611 (0.435–0.779) | not computed | 0.653 (0.418–0.870) | 0.133 (0.041–0.374) | not computed |
| Logistic regression | 0.609 (0.481–0.740) | 0.417 (0.283–0.616) | not computed | 0.583 (0.292–0.854) | 0.105 (0.037–0.275) | not computed |
| ISS proxy | 0.544 (0.426–0.668) | 0.369 (0.241–0.513) | | 0.386 (0.236–0.559) | 0.059 (0.022–0.117) | |
| "SOFA-24h" | 0.500 (invalid, see §6) | 0.293 | | 0.500 | 0.065 | |

No-skill reference (predicting prevalence): MODS AUPRC 0.293, Brier 0.207; mortality AUPRC 0.065, Brier 0.061.

### 3.2 Paired comparison, Hybrid vs XGBoost (same 92 patients)

| Task | Metric | Δ (Hybrid − XGBoost) | 95% CI | p |
|---|---|---|---|---|
| MODS | AUROC | +0.014 | −0.040 to +0.070 | 0.63 |
| MODS | AUPRC | +0.032 | −0.071 to +0.142 | 0.52 |
| Mortality | AUROC | +0.033 | −0.165 to +0.271 | 0.85 |
| Mortality | AUPRC | −0.016 | −0.179 to +0.074 | 0.68 |

### 3.3 Before vs after the fix

| | Previous (leaky) | Revised (0–24 h) |
|---|---|---|
| Hybrid MODS AUROC | 0.854 | **0.766** |
| Hybrid MODS AUPRC | 0.588 | **0.643** |
| XGBoost MODS AUROC | 0.894 | **0.753** |
| Logistic regression MODS AUROC | 0.789 | **0.609** |
| Hybrid mortality AUROC | 0.750 | 0.686 |

AUPRC is not directly comparable across rows because the outcome definition (and therefore prevalence) changed.

**Reading.** Removing the leakage lowered discrimination for every model, most for XGBoost (−0.141 AUROC) and logistic regression (−0.180), which had been exploiting the overlapping day-2 measurements most directly. On leakage-free data the hybrid and XGBoost are statistically indistinguishable (Δ AUROC +0.014, p = 0.63). The earlier ranking (XGBoost > Hybrid) no longer holds, but neither does a hybrid advantage.

---

## 4. Corrected ablation (primary analysis)

### 4.1 Variant performance (5 seeds each, same seeds for all variants)

| Variant | DBN | Multi-task | Static | Gate | MODS AUROC (ensemble) | MODS AUPRC (ensemble) | MODS AUROC per seed, mean ± SD | Mortality AUROC |
|---|---|---|---|---|---|---|---|---|
| **Full model** | ✓ | ✓ | ✓ | ✓ | 0.766 (0.648–0.880) | 0.643 (0.450–0.810) | 0.734 ± 0.060 | 0.686 |
| No DBN | – | ✓ | ✓ | ✓ | **0.794** (0.688–0.893) | **0.665** (0.480–0.831) | **0.783 ± 0.021** | 0.655 |
| No multi-task | ✓ | – | ✓ | ✓ | 0.766 (0.644–0.879) | 0.624 (0.434–0.809) | 0.735 ± 0.067 | N/A |
| No DBN, no multi-task | – | – | ✓ | ✓ | 0.786 (0.677–0.890) | 0.646 (0.451–0.823) | 0.767 ± 0.027 | N/A |
| No static | ✓ | ✓ | – | ✓ | 0.754 (0.620–0.872) | 0.598 (0.424–0.783) | 0.750 ± 0.017 | 0.576 |
| No gate | ✓ | ✓ | ✓ | – | 0.786 (0.677–0.894) | 0.664 (0.485–0.832) | 0.778 ± 0.004 | 0.684 |

### 4.2 Paired contribution of each component (MODS)

Δ = (with component) − (without component). Positive means the component helps.

| Component | Δ AUROC (95% CI) | p | Δ AUPRC (95% CI) | p | Seeds where it helped (AUROC) |
|---|---|---|---|---|---|
| **DBN**, with multi-task | **−0.028** (−0.058 to +0.000) | 0.051 | −0.023 (−0.069 to +0.027) | 0.34 | **0 / 5** |
| **DBN**, single-task | −0.020 (−0.045 to +0.003) | 0.088 | −0.022 (−0.054 to +0.012) | 0.27 | 2 / 5 |
| **Multi-task**, with DBN | 0.000 (−0.017 to +0.017) | 1.00 | +0.018 (−0.027 to +0.061) | 0.66 | 3 / 5 |
| **Multi-task**, without DBN | +0.008 (−0.012 to +0.028) | 0.41 | +0.019 (−0.030 to +0.069) | 0.49 | **5 / 5** |
| DBN + multi-task together | −0.020 (−0.045 to +0.003) | 0.11 | −0.003 (−0.044 to +0.033) | 0.78 | 2 / 5 |
| Static features | +0.013 (−0.030 to +0.056) | 0.54 | +0.045 (−0.035 to +0.128) | 0.28 | 2 / 5 |
| Feature gate | −0.019 (−0.049 to +0.010) | 0.18 | −0.021 (−0.069 to +0.029) | 0.36 | 0 / 5 |

For mortality, the only contrast near significance was static features: Δ AUROC +0.111 (−0.004 to +0.239), p = 0.063, based on 6 test deaths.

### 4.3 Model-agnostic DBN check (MODS, test set)

| Learner | AUROC with DBN | AUROC without DBN | Δ (95% CI) | p | AUPRC with | AUPRC without | Δ (95% CI) | p |
|---|---|---|---|---|---|---|---|---|
| XGBoost | 0.753 | 0.770 | −0.018 (−0.071 to +0.034) | 0.46 | 0.611 | 0.620 | −0.009 (−0.077 to +0.057) | 0.77 |
| Logistic regression | 0.609 | 0.607 | +0.002 (−0.000 to +0.007) | 0.46 | 0.417 | 0.416 | +0.001 (−0.000 to +0.003) | 0.48 |

### 4.4 What the ablation establishes

- **DBN features do not improve MODS prediction.** In every comparison (inside the hybrid with or without multi-task, and in XGBoost and LR), removing the DBN gives equal or slightly better discrimination. Inside the full model, removing the DBN raised AUROC by 0.028 (p = 0.051), with the full model worse on all 5 seeds. Removing the DBN also made training more stable: the per-seed SD fell from 0.060 to 0.021. Combined with the modest DBN reconstruction accuracy (test nMAE 0.646), the data support presenting the DBN as an interpretable physiological-dynamics component, **not** as a source of predictive gain.
- **Multi-task learning has no measurable effect on MODS discrimination.** With the DBN, Δ AUROC is exactly 0.000. Without the DBN, multi-task learning helped on all 5 seeds, but by only +0.008 AUROC (CI −0.012 to +0.028, p = 0.41). At most this is a small, consistent regularising effect that this test set (27 MODS events) cannot confirm.
- **The previous conclusion that "multi-task learning and static features contribute more than the DBN" is not supported** once comparisons are paired and seed-matched. No component's contribution is statistically distinguishable from zero.
- **The feature gate does not improve MODS prediction.** Removing it raised AUROC slightly (Δ −0.019, p = 0.18), and the gated model was worse on all 5 seeds. Without the gate, training was also more stable across seeds (SD 0.004 vs 0.060).
- The best variant on the test set was "No DBN" (AUROC 0.794). It was chosen by looking at the test set, so it **must not** be reported as the new headline model without validation on independent data. Report it as an ablation finding.

---

## 5. Sensitivity analysis: 0–48 h predictors → MODS days 3–7

Requiring 48 h in the ICU and excluding MODS on days 1–2 leaves **282** patients (train 197 / validation 42 / test 43), with **11 MODS** and **2 deaths** in the test set. Estimates are therefore very imprecise.

| Model | MODS AUROC | MODS AUPRC | Mortality AUROC |
|---|---|---|---|
| Hybrid (5-seed) | 0.733 (0.554–0.892) | 0.424 (0.235–0.758) | 0.439 (0.214–0.650) |
| XGBoost | 0.636 (0.463–0.798) | 0.338 (0.178–0.617) | 0.780 (0.519–1.000) |
| Logistic regression | 0.665 (0.444–0.852) | 0.391 (0.205–0.673) | 0.610 (0.262–0.926) |
| ISS proxy | 0.609 (0.427–0.794) | 0.346 (0.164–0.597) | 0.634 (0.488–0.768) |

- Hybrid − XGBoost, MODS: Δ AUROC +0.097 (−0.039 to +0.239), p = 0.18. Not significant.
- DBN (with multi-task): Δ AUROC +0.014 (−0.047 to +0.077), p = 0.63. Multi-task (with DBN): Δ AUROC +0.037 (−0.078 to +0.138), p = 0.46. Neither is significant, which is consistent with the primary analysis.
- DBN features hurt XGBoost here as well (Δ AUROC −0.034, p = 0.46).
- Feature gate: Δ AUROC +0.048 (−0.016 to +0.124), p = 0.18, gate better on 4 of 5 seeds. Not significant, and the opposite direction from the primary analysis, so there is no consistent evidence for the gate.
- Mortality comparisons (2 deaths) are **not interpretable**. Some show bootstrap p < 0.001, but with two events this reflects the resampling of two patients, not a real effect, and should not be reported as significant.

The sensitivity analysis confirms the direction of the primary findings, but it is underpowered and should be presented as supplementary.

---

## 6. Limitations to state in the revision

1. **"SOFA-24h" baseline is invalid.** It is not a SOFA score. It counts how many of 6 organs met a failure threshold on day 1 (range 0–6). It took the same value for every test patient (AUROC exactly 0.500 with a zero-width CI), and it gave the same result in the previous version. It should be fixed (e.g. a proper 0–24 SOFA from the MIMIC-IV derived tables) or removed from the comparison table before submission.
2. **Calibration.** The hybrid's Brier scores (MODS 0.256, mortality 0.157) are **worse than the no-skill reference** (0.207 and 0.061). The class-balanced sampler and focal loss inflate predicted probabilities. Recalibration (e.g. Platt or isotonic on the early-stopping validation set) is needed before any decision-curve or clinical-utility claim. Brier scores for XGBoost and LR are not computed by the pipeline yet.
3. **Mortality is exploratory.** There are 6 test deaths in the primary analysis and 2 in the sensitivity analysis. No performance claims should be made for the mortality task.
4. **Single temporal split, small test set** (92 patients, 27 MODS events). Differences of about 0.03 AUROC cannot be detected reliably. Repeated temporal or nested cross-validation would strengthen the ablation conclusions.
5. **DBN mutual-information selection** still uses in-sample training residuals (reviewer comment not addressed in this run).

---

## 7. Suggested wording for the manuscript

> To prevent temporal leakage, predictors were restricted to the first 24 h after ICU admission and MODS was assessed on ICU days 2–7, defined as ≥2 concurrent organ failures on the same ICU day. Patients with MODS on day 1 were excluded. ICU length of stay was removed from the predictors. On the held-out temporal test set (n = 92; 27 MODS events), the hybrid ensemble achieved an AUROC of 0.766 (95% CI 0.648–0.880) and an AUPRC of 0.643 (0.450–0.810), comparable to XGBoost (AUROC 0.753; paired Δ +0.014, 95% CI −0.040 to +0.070, p = 0.63). In seed-matched, paired ablations, neither the DBN features (Δ AUROC −0.028, p = 0.051) nor multi-task learning (Δ AUROC 0.000, p = 1.00) improved MODS discrimination. The DBN component should therefore be viewed as providing interpretable physiological dynamics rather than predictive gain. A sensitivity analysis using 0–48 h predictors and a day 3–7 outcome gave consistent conclusions (n = 282; hybrid AUROC 0.733).

---

## 8. Reproducing these results

```powershell
$env:GCP_PROJECT = "<gcp-project-id>"
$env:MIMIC_CACHE_DIR = "C:\mimic-cache"          # keep MIMIC data outside OneDrive/git
python run_pipeline.py --download --obs-hours 24 --skip-interpretability --output-dir C:\mimic-outputs\obs24h
python run_pipeline.py --obs-hours 48 --skip-interpretability --output-dir C:\mimic-outputs\obs48h
```

Code changes (by Heer) are in `models/pipeline.py` (outcome window, label events, static features, ablation, paired tests, No Gate fix, CLI) and `data/loader.py` (cache location, BigQuery sandbox fallback).
