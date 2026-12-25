# RESULTS_SUMMARY.md — V17 experiments

**Status (2026-12-25 02:30).** Step 0, A, B1, B2, C and D are complete (sections 1.1–1.8). B3 (SAM 3) was not run: it
needs the authors' Hugging Face login and is optional; E is dropped. Every number below is copied from
the file named next to it. Plan and deviation log: `results_v17/ANALYSIS_PLAN.md`.

Verdict column: **supports**, **contradicts**, or **changes** (the conclusion stays, a printed number or label changes).

---

## 1. Results available now

### 1.1 Step 0: re-run of PaperV16 Tables 5 and 10

| # | Check | Result | Source file | Verdict |
|---|---|---|---|---|
| S0.1 | Table 5: 33 cells (AUROC, escape@30), LOCO re-trained from the feature table, AUROC with sklearn | 33/33 match after rounding; max abs. AUROC difference 0.0005; max escape difference 0.05 pp | `results_v17/step0/table5_rerun.json`, `table5_rerun.csv` | supports |
| S0.2 | Table 10: means of all arms and the four Holm p-values of Section 4.8, from the stored per-seed CSV | 4/4 p-values match (0.0036, 0.033, 0.0094, 0.138); 29/30 means match; the remaining one is a rounding error (F0.3) | `results_v17/step0/table10_rerun.json`, `table10_means_rerun.csv` | supports (with F0.3) |
| S0.3 | Table 10: four HQ-SAM arms re-trained on the GPU with seed 0 | 4/4 arms identical to the stored seed-0 values (mAP50, mAP50-95, number of training images) | `results_v17/step0/table10_retrain_seed0.csv`, `table10_retrain.log` | supports |

### 1.2 Findings: numbers reproduce, but the text, code or labels disagree

| # | Finding | Values | Source file | Verdict |
|---|---|---|---|---|
| F0.1 | Section 3.1 says that stability is set to 0 for an empty mask. The code that produced Tables 5–7 drops those rows instead. HQ-SAM only: MVTec AD 5, VisA 26, Magnetic Tile 27, KSDD2 7 rows; every one of them is an erroneous mask with area 0. SAM 2.1-S has no such rows. | HQ-SAM stability, printed (rows dropped) → rule of the text (NaN = 0): MVTec AD AUROC 0.791 → 0.791, escape 31.3 → 31.3 %; VisA 0.745 → 0.747, 38.7 → 38.7 %; Magnetic Tile **0.870 → 0.875**, 23.2 → 23.6 %; KSDD2 0.850 → 0.852, 16.8 → 17.0 % | `results_v17/step0/stability_nan_check.json`, `stability_nan_check_ksdd2.json`, `stability_nan_escape.json` | **changes** a claim (see 2.1) |
| F0.2 | Table 9 labels the joint-risk column "Joint risk (LR)". The Table 10 arm "Joint risk, Eq. (4)" uses the GBDT version. | — | `scripts/v11_setting_b_dual.py`, lines 340 and 407 | changes a label |
| F0.3 | Table 10, SAM 2.1-S random review, mAP50-95: the exact mean is 0.1775 (1.775 / 10), printed as 0.177 | should be 0.178 | `results_v17/step0/table10_means_rerun.csv` | changes a number |

On Magnetic Tile with HQ-SAM after F0.1, stability is ahead of T1-L on AUROC (0.875 vs 0.868), but T1-L has the lower
escape@30 (23.1 % vs 23.6 %). T1-L values are from Table 5, reproduced in `results_v17/step0/table5_rerun.csv`.

### 1.3 Experiment A: detector training on five new splits (5 splits × 3 seeds × 8 arms × 2 models = 240 runs)

Primary metric mask mAP50 on all test images; effect = T1-L minus arm, averaged over the 3 seeds within a split, mean
over the 5 splits; CI = two-level bootstrap (10,000, seed 2026); p = paired t over splits (df = 4), Holm over the five
confirmatory baselines (H-A1–H-A5) per model × metric. Sources: `results_v17/A/analysis/downstream_contrasts.json`
(all values), `arm_means_pooled.csv`, `arm_means_by_split.csv`; collected for the paper in `results_v17/paper_numbers_AC.json`.

| # | Model | Contrast (mAP50) | Effect [95% CI] | Splits T1-L better | p (split) | p_Holm | MDE80 | Verdict vs V16 |
|---|---|---|---|---|---|---|---|---|
| A.1 | HQ-SAM | T1-L − random (H-A1) | +0.026 [0.007, 0.049] | 5/5 | 0.047 | 0.188 | 0.035 | **contradicts** "significantly better than random review" (V16 p_Holm 0.0036 on one split) |
| A.2 | HQ-SAM | T1-L − native (H-A2) | +0.023 [−0.000, 0.048] | 5/5 | 0.084 | 0.225 | 0.037 | supports "not significant" |
| A.3 | HQ-SAM | T1-L − stability (H-A3) | +0.018 [−0.003, 0.038] | 4/5 (**split 101: −0.014**) | 0.147 | 0.225 | 0.037 | supports "not significant" |
| A.4 | HQ-SAM | T1-L − detector conf. (H-A4) | +0.023 [0.005, 0.041] | 5/5 | 0.007 | **0.035** | 0.017 | changes: now significant (V16: not significant) |
| A.5 | HQ-SAM | T1-L − joint risk GBDT (H-A5) | +0.012 [−0.008, 0.034] | 5/5 | 0.075 | 0.225 | 0.019 | supports "not significant" |
| A.6 | HQ-SAM | T1-L − no review (H-A6, uncorrected) | +0.105 [0.088, 0.124] | 5/5 | 0.0001 | – | 0.022 | supports |
| A.7 | HQ-SAM | T1-L − GT for all detected | **−0.069** [−0.086, −0.049] | **0/5** | 0.0002 | – | 0.020 | supports (gap remains) |
| A.8 | SAM 2.1-S | T1-L − random (H-A1) | +0.045 [0.014, 0.074] | 4/5 | 0.037 | 0.186 | 0.054 | supports "not significant on mAP50" |
| A.9 | SAM 2.1-S | T1-L − native (H-A2) | +0.017 [−0.017, 0.044] | 4/5 | 0.368 | 0.994 | 0.061 | **contradicts** "the native score has the highest mAP50" (V16, one split) |
| A.10 | SAM 2.1-S | T1-L − stability (H-A3) | +0.013 [−0.015, 0.040] | 4/5 | 0.331 | 0.994 | 0.045 | **contradicts** "T1-L significantly better than stability" (V16 p_Holm < 0.05) |
| A.11 | SAM 2.1-S | T1-L − detector conf. (H-A4) | +0.050 [0.017, 0.080] | 4/5 | 0.039 | 0.186 | 0.062 | supports "not significant on mAP50" |
| A.12 | SAM 2.1-S | T1-L − joint risk GBDT (H-A5) | +0.014 [−0.014, 0.048] | **3/5** | 0.362 | 0.994 | 0.050 | supports "not significant" |
| A.13 | SAM 2.1-S | T1-L − GT for all detected | **−0.102** [−0.126, −0.076] | **0/5** | 0.001 | – | 0.046 | supports (gap remains) |

Secondary metric mAP50-95 (same file): T1-L − random +0.011 [−0.000, 0.020], 4/5, p_Holm 0.158 (HQ-SAM; **contradicts**
V16 p_Holm 0.033); +0.026 [0.015, 0.036], 5/5, p_Holm **0.025** (SAM 2.1-S; supports V16). T1-L − stability, mAP50-95:
HQ +0.001 [−0.015, 0.015], **2/5**; SAM +0.004 [−0.013, 0.018], 4/5. HQ-SAM on Magnetic Tile only, mAP50: T1-L −
random +0.017, **3/5**; T1-L − joint +0.008, **2/5**. Every per-split value is in the JSON (`per_split`).

Pooled means (mAP50, 15 runs; `arm_means_pooled.csv`): HQ-SAM no review 0.349, random 0.428, native 0.431, stability
0.436, detector 0.431, joint 0.441, T1-L 0.454, GT 0.522 (gap closed: T1-L 60 %, random 45 %); SAM 2.1-S 0.293, 0.378,
0.407, 0.410, 0.373, 0.409, 0.423, 0.525 (56 %, 37 %). Mixed model (secondary; several fits reached the boundary,
convergence warnings in `results_v17/A/analyze_run.log`): p 0.003 (HQ, random) and < 0.001 (SAM, random), smaller than the
split-level test, as expected from the plan; the paper reports the split-level test.

**Consequence:** the abstract, conclusion, highlight 5, cover letter (iii) and Table 12 no longer say "significantly
better than random review". The V16 single-split results stay in Table 11 (now labelled "reference split").

### 1.4 Experiment C: detector boxes on the five new splits

Sources: `results_v17/C/pool_routing_summary.csv` (means over splits, difference to T1-L with 95 % CI and number of
splits above T1-L), `combiner_choice.csv`, `when_to_use_summary.json`, `table12_draft.csv`.

| # | Finding (0 % defect-free unless stated) | Values | Verdict vs V16 |
|---|---|---|---|
| C.1 | HQ-SAM, all boxes, AUROC | T1-L 0.751, stability 0.732 (above T1-L in 1/5), detector 0.720 (1/5), native 0.684 (0/5); stab − T1-L −0.019 [−0.045, 0.007], det − T1-L −0.031 [−0.091, 0.029] | **contradicts** V16 "detector confidence (0.767) and stability (0.732) are both better than T1-L" (one split); CIs include 0 |
| C.2 | SAM 2.1-S, all boxes, AUROC | **native 0.772 > T1-L 0.747** (4/5, [−0.010, 0.061]); stability 0.691 (0/5); detector 0.546 (0/5) | T1-L loses to the native score; reported |
| C.3 | Hit boxes, AUROC | HQ T1-L 0.800 (V16 0.825); SAM T1-L 0.802, **native 0.808** | supports "router can judge masks on real defects" |
| C.4 | Combiner chosen on cross-fitted seed boxes | HQ: c2 (Eq. 4, LR) 4×, c1 1×; SAM: c1 (Eq. 4, GBDT) 5× | new |
| C.5 | Eq. (4) vs T1-L, AUROC all | HQ c1 +0.062 [0.040, 0.084] 5/5, c2 +0.077 [0.054, 0.101] 5/5; SAM c1 +0.020 [0.008, 0.031] 5/5 | **T1-L loses** to the joint risk on ranking all boxes |
| C.6 | Chosen combiner vs T1-L, recall of erroneous masks at 30 % | HQ +0.017 (4/5 better, 1 tie); SAM +0.001 (2/5) | small gain |
| C.7 | Detector confidence alone, recall at 30 % | HQ 0.429 vs T1-L 0.484 (0/5 above); SAM 0.341 vs 0.437 (0/5); on hit boxes HQ 0.365 vs 0.547 | supports V16 "detector conf. misses wrong masks on real defects" |
| C.8 | 77.4 % defect-free, HQ | **detector AUROC 0.736 > T1-L 0.662** (4/5; [−0.020, 0.169]); c2 0.789; false boxes caught at 30 %: det 39.9 % vs T1-L 31.0 %; wrong masks on real defects: det 29.4 % vs T1-L 53.0 % | supports V16 |
| C.9 | 77.4 % defect-free, stability | HQ stability − T1-L recall −0.018 [−0.032, −0.005] (0/5); SAM −0.033 [−0.046, −0.020] (0/5) | T1-L better |
| C.10 | Exploratory "when to use which signal" (20 cells) | HQ MVTec AD (48 % false seed boxes): 5 different best signals; HQ Magnetic Tile (12 %): a T1-L + detector combination best in 4/5; SAM: T1-L best 3/5 (MVTec AD), 2/5 (Magnetic Tile). T1-L minus best alternative is negative on average in all 4 groups (−0.036, −0.026, −0.014, −0.009; best alternative chosen per cell after the fact) | exploratory; false-box level coincides with the dataset, so no rule can be derived (deviation log 2026-12-24) |

### 1.5 Experiment B1: learned quality network (ResNet-18, crop + mask → IoU) vs T1-L on the same folds

Source: `results_v17/B/b1_qnet/summary.json` (per setting), `cost.json`, `folds.csv`; counts by
`scripts/v17_paper_numbers_BD.py` → `results_v17/paper_numbers_BD.json`. Hyperparameters fixed before any output
(lr 0.0003, batch 128, 12 epochs, seed 0); 80 training folds, the fallback lr was never used (`folds.csv`). Difference = T1-L (GBDT) − quality network (QN), AUROC,
cluster-bootstrap 95 % CI (category; KSDD2: image), 10,000 reps, seed 2026. Bold = the CI excludes 0 in favour of QN.

| Setting | n | T1-L AUROC | QN AUROC | T1-L − QN [95 % CI] | escape@30 T1-L / QN | ECE T1-L / QN | Brier T1-L / QN | stability / native AUROC |
|---|---|---|---|---|---|---|---|---|
| LOCO SAM 2.1-S, MVTec AD | 6372 | 0.878 | 0.874 | +0.004 [−0.030, +0.037] | 0.422 / 0.413 | 0.032 / 0.071 | 0.140 / 0.149 | 0.741 / 0.675 |
| LOCO SAM 2.1-S, VisA | 6848 | 0.865 | 0.849 | +0.016 [−0.011, +0.055] | 0.616 / 0.627 | 0.023 / 0.107 | 0.124 / 0.142 | 0.720 / 0.740 |
| LOCO SAM 2.1-S, Magnetic Tile | 1728 | 0.780 | 0.602 | +0.178 [−0.018, +0.402] | 0.293 / 0.435 | 0.151 / 0.157 | 0.215 / 0.269 | 0.733 / 0.778 |
| transfer SAM 2.1-S, MVTec AD + Magnetic Tile → VisA | 6848 | 0.862 | 0.813 | +0.048 [+0.027, +0.073] | 0.612 / 0.631 | 0.141 / 0.209 | 0.158 / 0.198 | 0.720 / 0.740 |
| transfer SAM 2.1-S, MVTec AD → VisA | 6848 | 0.843 | 0.741 | +0.101 [+0.055, +0.150] | 0.617 / 0.643 | 0.167 / 0.234 | 0.180 / 0.231 | 0.720 / 0.740 |
| transfer SAM 2.1-S, MVTec AD + VisA → Magnetic Tile | 1728 | 0.831 | 0.630 | +0.201 [+0.033, +0.316] | 0.280 / 0.400 | 0.172 / 0.199 | 0.199 / 0.269 | 0.733 / 0.778 |
| transfer SAM 2.1-S, MVTec AD + VisA + Magnetic Tile → KSDD2 | 1536 | 0.855 | 0.748 | +0.107 [+0.076, +0.138] | 0.208 / 0.271 | 0.158 / 0.149 | 0.176 / 0.213 | 0.739 / 0.660 |
| LOCO HQ-SAM, MVTec AD | 6372 | 0.859 | 0.803 | +0.055 [+0.020, +0.095] | 0.286 / 0.303 | 0.043 / 0.060 | 0.154 / 0.182 | 0.791 / 0.665 |
| LOCO HQ-SAM, VisA | 6848 | 0.874 | 0.869 | +0.005 [−0.018, +0.029] | 0.345 / 0.359 | 0.027 / 0.090 | 0.145 / 0.156 | 0.745 / 0.721 |
| LOCO HQ-SAM, Magnetic Tile | 1728 | 0.868 | 0.873 | −0.005 [−0.092, +0.151] | 0.231 / 0.244 | 0.091 / 0.130 | 0.150 / 0.166 | 0.870 / 0.726 |
| transfer HQ-SAM, MVTec AD + Magnetic Tile → VisA | 6848 | 0.864 | 0.768 | +0.096 [+0.047, +0.152] | 0.351 / 0.399 | 0.130 / 0.074 | 0.172 / 0.202 | 0.745 / 0.721 |
| transfer HQ-SAM, MVTec AD → VisA | 6848 | 0.862 | 0.765 | +0.097 [+0.052, +0.140] | 0.348 / 0.391 | 0.136 / 0.077 | 0.175 / 0.204 | 0.745 / 0.721 |
| transfer HQ-SAM, MVTec AD + VisA → Magnetic Tile | 1728 | 0.900 | 0.847 | +0.052 [−0.015, +0.164] | 0.216 / 0.236 | 0.044 / 0.190 | 0.125 / 0.191 | 0.870 / 0.726 |
| transfer HQ-SAM, MVTec AD + VisA + Magnetic Tile → KSDD2 | 1536 | 0.857 | 0.892 | **−0.035 [−0.065, −0.006]** | 0.167 / 0.148 | 0.044 / 0.272 | 0.131 / 0.206 | 0.850 / 0.800 |
| cross-model SAM 2.1-S → SAM 2.1-L, MVTec AD | 6372 | 0.847 | 0.794 | +0.052 [−0.009, +0.124] | 0.362 / 0.387 | 0.081 / 0.075 | 0.168 / 0.192 | 0.740 / 0.684 |
| cross-model SAM 2.1-S → SAM 2.1-L, VisA | 6848 | 0.869 | 0.798 | +0.070 [+0.045, +0.096] | 0.560 / 0.586 | 0.141 / 0.189 | 0.162 / 0.204 | 0.721 / 0.754 |
| cross-model SAM 2.1-S → SAM 2.1-L, Magnetic Tile | 1728 | 0.806 | 0.641 | +0.165 [+0.043, +0.246] | 0.226 / 0.318 | 0.153 / 0.250 | 0.198 / 0.280 | 0.742 / 0.767 |
| cross-model SAM 2.1-S → SAM 2.1-L, KSDD2 | 1536 | 0.857 | 0.743 | +0.114 [+0.083, +0.146] | 0.153 / 0.214 | 0.161 / 0.146 | 0.170 / 0.207 | 0.747 / 0.726 |
| cross-model HQ-SAM → SAM 1, MVTec AD | 6372 | 0.849 | 0.821 | +0.028 [−0.008, +0.074] | 0.334 / 0.332 | 0.124 / 0.065 | 0.178 / 0.175 | 0.789 / 0.703 |
| cross-model HQ-SAM → SAM 1, VisA | 6848 | 0.856 | 0.752 | +0.104 [+0.061, +0.148] | 0.369 / 0.417 | 0.099 / 0.071 | 0.167 / 0.208 | 0.747 / 0.771 |
| cross-model HQ-SAM → SAM 1, Magnetic Tile | 1728 | 0.794 | 0.782 | +0.012 [−0.068, +0.133] | 0.181 / 0.182 | 0.156 / 0.258 | 0.207 / 0.234 | 0.815 / 0.754 |
| cross-model HQ-SAM → SAM 1, KSDD2 | 1536 | 0.807 | 0.661 | +0.146 [+0.085, +0.210] | 0.126 / 0.181 | 0.091 / 0.291 | 0.148 / 0.261 | 0.813 / 0.735 |

| # | Finding | Values | Verdict |
|---|---|---|---|
| B1.1 | T1-L vs QN over 22 settings (AUROC) | T1-L better with CI excluding 0 in 12; CI includes 0 in 9; **QN better with CI excluding 0 in 1** (HQ-SAM, All 3 → KSDD2: −0.035 [−0.065, −0.006]); QN point estimate higher in 2 (also HQ-SAM LOCO Magnetic Tile −0.005) | H-B1: T1-L at least as good in 21/22; **T1-L loses once**, reported |
| B1.2 | Within-dataset LOCO only | T1-L better (CI) 1/6, CI includes 0 5/6 (differences −0.005 to +0.178) | the learned network is about as good as T1-L when trained on the same dataset |
| B1.3 | Transfer and cross-model settings | T1-L better (CI) 11/16, QN better 1/16 | supports V16 "T1-L transfers across datasets and models" against a learned image-based baseline |
| B1.4 | Escape at 30 %, ECE, Brier | QN lower escape@30 in 3/22, lower ECE in 7/22, lower Brier in 1/22 | QN better calibrated in 7 settings; T1-L better on Brier in 21 |
| B1.5 | QN vs single-model signals | QN AUROC above stability in 15/22, above native score in 17/22 | descriptive |
| B1.6 | Cost | QN 11,180,161 parameters, 2.324 ms per mask (GPU, batch 1, excluding cropping); T1-L GBDT 200 trees / 5800 nodes, 3.864 ms per mask (CPU, batch 1, excluding feature extraction) | QN needs a GPU and training on masks; T1-L does not |

### 1.6 Check found during B1: the T1-L GBDT depends on the row order when it is trained on more than 10,000 masks

Source: `results_v17/B/t1l_row_order.json` (`scripts/v17_t1l_row_order.py`). The V16 router is sklearn
`HistGradientBoostingClassifier` with the default `early_stopping="auto"`: above 10,000 training rows it holds out a
random 10 % validation split, which depends on the row order. B1 trains T1-L on the same rows as Table 6 but in a
different order, which is why its T1-L AUROC differs in four transfer settings. T1-L re-trained in 20 random row orders
(seeds 0–19); nothing is selected from these runs and Table 6 keeps the stored values.

| Setting | Training rows | Table 6 (stored order) | 20 row orders: min–max (mean) | Orders with T1-L < stability |
|---|---|---|---|---|
| SAM 2.1-S, MVTec AD + Magnetic Tile → VisA | 8,100 | 0.862 | 0.862–0.862 (0.862) | 0 of 20 |
| SAM 2.1-S, MVTec AD → VisA | 6,372 | 0.843 | 0.843–0.843 (0.843) | 0 of 20 |
| SAM 2.1-S, MVTec AD + VisA → Magnetic Tile | 13,220 | 0.839 | 0.824–0.838 (0.831) | 0 of 20 |
| SAM 2.1-S, MVTec AD + VisA + Magnetic Tile → KSDD2 | 14,948 | 0.859 | 0.851–0.859 (0.854) | 0 of 20 |
| HQ-SAM, MVTec AD + Magnetic Tile → VisA | 8,100 | 0.864 | 0.864–0.864 (0.864) | 0 of 20 |
| HQ-SAM, MVTec AD → VisA | 6,372 | 0.862 | 0.862–0.862 (0.862) | 0 of 20 |
| HQ-SAM, MVTec AD + VisA → Magnetic Tile | 13,220 | 0.901 | 0.894–0.904 (0.900) | 0 of 20 |
| HQ-SAM, MVTec AD + VisA + Magnetic Tile → KSDD2 | 14,948 | 0.858 | 0.848–0.864 (0.856) | 3 of 20 |

Consequences: (i) settings with ≤ 8,100 training rows (all LOCO folds, MVTec AD (+ MT) → VisA) are not affected;
(ii) in the four affected settings the stored order lies in the upper part of the range (SAM 2.1-S → MT 0.839 vs mean 0.831);
(iii) T1-L stays above the native score in every order (smallest margin +0.046), so the 14/14 transfer claim holds;
(iv) **HQ-SAM → KSDD2: the logit stability (0.852) is above T1-L in 3 of 20 orders**, so "almost as good as T1-L"
becomes "as good as T1-L"; (v) B1 compares QN with T1-L trained in B1's own order (paired, same rows), so the B1
differences are unaffected; (vi) the routers of Sections 4.7–4.8 and the D lock are single fixed models (order fixed in
the code) and are not re-trained.

### 1.7 Experiment B2: EvanySeg without re-training (ViT-B primary, ResNet-101 secondary)

Source: `results_v17/B/b2_evanyseg/summary.json` (runtime: `runtime_sam.json`, `runtime_hq.json`; check: `selftest.json`).
Published weights (SHA-256 in summary.json), source commit f917be28; no re-training, no calibration; risk = 1 − predicted
Dice. Networks run on the CPU (24 threads) after three machine resets with them on the GPU (deviation log 2026-12-24).
Every regenerated mask was checked against the stored IoU (tolerance 1e-4; the script stops on a mismatch; it ended with
exit code 0). T1-L reference = same rows as Table 5 (LOCO) and Table 6 (All 3 → KSDD2, original row order). CI: cluster
bootstrap (category; image for KSDD2). Descriptive only (EvanySeg was trained on medical images).

| Setting | n masks | T1-L AUROC | EvanySeg ViT-B | EvanySeg ResNet-101 | T1-L − ViT-B [95 % CI] | T1-L − ResNet-101 [95 % CI] | ECE T1-L / ViT-B | Brier T1-L / ViT-B | Spearman (pred. Dice, IoU), ViT-B |
|---|---|---|---|---|---|---|---|---|---|
| SAM 2.1-S, MVTec AD | 6372 | 0.878 | 0.486 | 0.484 | +0.392 [+0.295, +0.487] | +0.394 [+0.269, +0.513] | 0.032 / 0.229 | 0.140 / 0.314 | +0.107 |
| SAM 2.1-S, VisA | 6848 | 0.865 | 0.513 | 0.469 | +0.352 [+0.286, +0.418] | +0.396 [+0.312, +0.476] | 0.023 / 0.396 | 0.124 / 0.382 | +0.122 |
| SAM 2.1-S, Magnetic Tile | 1728 | 0.780 | 0.453 | 0.428 | +0.326 [+0.170, +0.540] | +0.351 [+0.210, +0.558] | 0.151 / 0.199 | 0.215 / 0.291 | −0.024 |
| SAM 2.1-S, KSDD2 | 1536 | 0.859 | 0.367 | 0.283 | +0.492 [+0.444, +0.538] | +0.576 [+0.525, +0.625] | 0.159 / 0.177 | 0.175 / 0.286 | −0.188 |
| HQ-SAM, MVTec AD | 6372 | 0.859 | 0.563 | 0.571 | +0.296 [+0.183, +0.411] | +0.288 [+0.166, +0.415] | 0.043 / 0.202 | 0.154 / 0.283 | +0.179 |
| HQ-SAM, VisA | 6848 | 0.874 | 0.498 | 0.496 | +0.375 [+0.302, +0.450] | +0.377 [+0.300, +0.464] | 0.027 / 0.204 | 0.145 / 0.291 | +0.068 |
| HQ-SAM, Magnetic Tile | 1728 | 0.868 | 0.783 | 0.721 | +0.085 [−0.039, +0.287] | +0.147 [+0.015, +0.341] | 0.091 / 0.202 | 0.150 / 0.218 | +0.591 |
| **HQ-SAM, KSDD2** | 1536 | 0.858 | **0.882** | **0.901** | **−0.024 [−0.056, +0.006]** | **−0.043 [−0.076, −0.013]** | 0.043 / 0.200 | 0.131 / 0.169 | +0.648 |

Findings:
- B2.1 ViT-B: T1-L better with a CI that excludes 0 in 6 of 8; CI includes 0 in 2 (HQ-SAM Magnetic Tile, HQ-SAM KSDD2).
  ViT-B is never better with a CI that excludes 0, but its point estimate is higher on HQ-SAM KSDD2 (0.882 vs 0.858).
- B2.2 **T1-L loses to ResNet-101 EvanySeg on HQ-SAM KSDD2** (0.901 vs 0.858; −0.043 [−0.076, −0.013]). T1-L is better
  in the other 7 with a CI that excludes 0. Reported in Section 4.4 of V17.
- B2.3 With SAM 2.1-S masks, EvanySeg ViT-B is at or below chance (0.367–0.513); on KSDD2 it is inverted (0.367,
  Spearman −0.188): it predicts a higher Dice for wrong masks.
- B2.4 T1-L has the lower ECE and Brier score in all 8 settings (ViT-B).
- B2.5 CPU time per mask (batched, median): ViT-B 78.5 / 79.5 ms, ResNet-101 42.1 / 43.3 ms (SAM 2.1-S / HQ-SAM runs).
  Not comparable with the T1-L time (3.9 ms at batch 1, B1 cost.json).

### 1.8 Experiment D: locked routers on MPDD and MVTec AD 2 (one-shot, confirmatory)

Source: `results_v17/D/results.json` (evaluated 2026-12-24T18:50:52Z; `lock_sha256` 92e0d261… = SHA-256 of
`results_v17/D_lock/LOCK.json`, created 2026-12-22 15:45 UTC before either dataset was downloaded). Routers trained on
14,948 main-dataset masks (training error rate SAM 2.1-S 62.3 %, HQ-SAM 47.6 %). 4 box conditions per GT region
(MPDD 403 regions, MVTec AD 2 test_public 1,197 regions). CI: image-cluster bootstrap, 10,000 resamples. Hypothesis
supported only if both CIs exclude 0.

| Data, model | masks (images) | erroneous | T1-L | T1-L no area | native | stability | noArea − native | noArea − stability | T1-L − native | T1-L − stability | H-D1 / H-D2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MPDD, SAM 2.1-S | 1612 (282) | 53.8 % | 0.917 | 0.912 | 0.746 | 0.784 | +0.166 [+0.130, +0.204] | +0.129 [+0.101, +0.158] | +0.171 [+0.137, +0.207] | +0.133 [+0.105, +0.162] | supported / supported |
| MPDD, HQ-SAM | 1612 (282) | 43.0 % | 0.847 | 0.863 | 0.707 | 0.750 | +0.156 [+0.118, +0.198] | +0.112 [+0.083, +0.143] | +0.141 [+0.101, +0.183] | +0.097 [+0.066, +0.129] | supported / supported |
| MVTec AD 2, SAM 2.1-S | 4788 (705) | 67.3 % | 0.880 | 0.878 | 0.798 | 0.669 | +0.080 [+0.064, +0.095] | +0.209 [+0.187, +0.231] | +0.082 [+0.066, +0.098] | +0.211 [+0.188, +0.234] | supported / supported |
| MVTec AD 2, HQ-SAM | 4788 (705) | 53.7 % | 0.901 | 0.899 | 0.782 | 0.699 | +0.117 [+0.098, +0.137] | +0.200 [+0.177, +0.222] | +0.119 [+0.098, +0.140] | +0.202 [+0.178, +0.225] | supported / supported |

Recalibration (Platt on n local masks, 200 draws; mean [2.5 %, 97.5 %] over draws; T1-L):

| Data, model | ECE locked | ECE Platt n=10 | n=20 | n=50 | Brier locked | Brier Platt n=10 / 20 / 50 | single-class draws |
|---|---|---|---|---|---|---|---|
| MPDD, SAM 2.1-S | 0.022 | 0.112 [0.024, 0.303] | 0.082 [0.022, 0.183] | 0.055 [0.021, 0.113] | 0.115 | 0.142 / 0.127 / 0.120 | 0 |
| MPDD, HQ-SAM | 0.060 | 0.133 [0.032, 0.336] | 0.095 [0.031, 0.211] | 0.066 [0.029, 0.129] | 0.160 | 0.189 / 0.171 / 0.163 | 1 |
| MVTec AD 2, SAM 2.1-S | 0.032 | 0.113 [0.027, 0.299] | 0.087 [0.027, 0.197] | 0.061 [0.025, 0.130] | 0.131 | 0.157 / 0.146 / 0.137 | 4 |
| MVTec AD 2, HQ-SAM | 0.041 | 0.127 [0.041, 0.308] | 0.093 [0.041, 0.208] | 0.066 [0.041, 0.119] | 0.129 | 0.159 / 0.144 / 0.135 | 0 |

Findings:
- D.1 **H-D1 and H-D2 supported in all 4 cells** (all 16 CIs exclude 0).
- D.2 T1-L beats both baselines in every box condition; its margin over native is smallest with pad10 (+0.023 to +0.033).
- D.3 Without area vs with area: higher only for MPDD/HQ-SAM (0.863 vs 0.847); lower by 0.002–0.004 in the other three
  (no CI was planned for this contrast; descriptive). The V16 "variant without area" idea is not confirmed as better.
- D.4 **Platt recalibration with 10–50 local masks made calibration worse on average in every cell** (ECE and Brier, also
  for T1-L without area). The locked ECE was 0.022–0.060. The error rates (43–67 %) were close to the training data, so
  D does not test a large shift in error rate. Stability NaN = 0 (primary); 58 HQ-SAM masks on MVTec AD 2 have NaN,
  dropping them gives stability AUROC 0.692 instead of 0.699.

---

## 2. V16 claims to change or remove (so far)

| # | Where in PaperV16 | Current text / value | Change | Evidence |
|---|---|---|---|---|
| 2.1 | Section 4.3 and Table 5 (HQ-SAM, Magnetic Tile) | stability 0.870, "as good as" T1-L 0.868 | stability 0.875 is slightly higher than T1-L in AUROC; T1-L is better in escape@30 (23.1 vs 23.6 %) | F0.1 |
| 2.2 | Table 5 (HQ-SAM, VisA) | stability 0.745 | 0.747 | F0.1 |
| 2.3 | Table 6 and Section 4.4 (KSDD2, HQ-SAM) | stability 0.850 | 0.852; the sentence "as good as T1-L (0.858)" still holds | F0.1 |
| 2.4 | Section 3.1 vs the code | "set to 0" | keep "set to 0" for the stability baseline and add one clause: in Sections 4.3–4.5 the router replaces the missing value by the training median (the code; unchanged numbers), in Sections 4.7–4.8 it is set to 0 (`v11_setting_b_dual.py:60`). V17 (A, C, D) follows the same split. Calibration (Table 7) and Sections 4.7–4.8 already used 0 and do not change | F0.1; `results_v17/step0/stability_nan0_rest.json` |
| 2.5 | Table 9 / Table 10 | "Joint risk (LR)" | name the variant used in each table (GBDT in Table 10) | F0.2 |
| 2.6 | Table 10 | 0.177 | 0.178 | F0.3 |
| 2.7 | Table 8, HQ-SAM, "Stability, click-first" | b = 39 %; 19.0 / 22.0 / 24.9 / 31.6 s (3.5 / 44.3 / 57.9 / 69.6 %) | b = 38 %; 18.8 / 21.7 / 24.6 / 31.3 s (4.4 / 44.8 / 58.3 / 69.9 %). The click-first cost sorted the 58 empty masks as lowest risk. Text in 4.6: "the logit stability is as fast as T1-L although it requires more inspections (39% instead of 33%)" → stability is slightly faster than T1-L for t_poly ≥ 30 s with 38 % instead of 33 % inspections | `results_v17/step0/stability_nan0_rest.json` cost/pooled/interactive |
| 2.8 | Contribution 2 (Section 1) | "In all 14 transfer tests it ranks wrong masks better than the confidence" | true for the 14 point estimates; the CI excludes zero in 12 (SAM 2.1-S → MT +0.060 [−0.034, 0.216] and SAM 2.1-S → L on MT +0.030 [−0.105, 0.231] include zero). Say so | `R` transfer; Table 6 |
| 2.9 | Checked and unchanged under NaN = 0 | escape curves (Fig. 4), safest-10 % (26.0 %, area 0.038 %), routing gain (67 % / 46 % / 79 %), redraw costs, Table 7, Tables 9–10, unseen-box claims (4.3, S9: MT stability mean 0.868 → 0.873, still above T1-L 0.841), IoU-threshold claim for MVTec AD and VisA | no change in the text | `results_v17/step0/stability_nan0_rest.json` |
| 2.10 | Section 1 and Section 3.4: "drawing a bounding box takes about 7 s (Papadopoulos et al., 2017)", t_box = 7 s | Source check: 7 s is the time of extreme clicking; the paper uses 34.5 s for drawing a box the traditional way | Say "marking a box by extreme clicking takes about 7 s" and state that t_box assumes extreme clicking or detector boxes. New sensitivity: with t_box = 34.5 s (and t_click = 3 s) routing is faster than manual polygons only at t_poly = 79.2 s: HQ-SAM T1-L redraw 79.1 s (+23.9 %), click-first 69.9 s (+32.8 %); SAM 2.1-S redraw 96.1 s (+7.6 %), click-first 81.6 s (+21.5 %); at t_poly ≤ 45 s every routed workflow is slower than manual | `results_v17/step0/time_model_params.json`; Papadopoulos et al. 2017 abstract and Sec. 2 |
| 2.11 | Section 3.4: t_click = 2 s (Benenson et al., 2019) | Source check: Benenson Sec. 5.2.2, "it takes about 3s per additional click"; no 2 s value | Use 3 s. Redraw results unchanged. Click-first (Table 8, HQ-SAM, T1-L): 18.7 / 22.0 / 25.3 / 32.9 s → 19.6 / 22.9 / 26.2 / 33.8 s (savings 5.1 / 44.1 / 57.2 / 68.4 % → 0.4 / 41.8 / 55.6 / 67.5 %); stability click-first → 19.7 / 22.6 / 25.5 / 32.1 s; "3 clicks, no review" 25.4 → 27.0 s (HQ), 26.4 → 28.5 s (SAM); tight boxes "18.7 % after 24.6 s" → 18.7 % after 25.7 s. SAM 2.1-S click-first: 23.2 / 28.1 / 33.0 / 44.1 → 24.6 / 29.5 / 34.4 / 45.5 s | `results_v17/step0/time_model_params.json` |
| 2.12 | Section 1: "a wrong mask can still receive a high confidence score (Mumuni and Mumuni, 2024)" | Source check (abstract and full text): no statement about the confidence of SAM masks; the confidence remark concerns Grounding DINO boxes | Replace the citation by Alobaedy (2026) ("the predicted IoU of SAM 2.1 was reliable only on easy data") and by this paper's own result (native score AUROC 0.665–0.778, Table 5). Keep Mumuni only where Grounding-DINO false positives are discussed | OpenAlex abstract of 10.20944/preprints202611.2287.v1; arXiv 2406.19057 |
| 2.13 | Section 2.2: de Celis et al. (2027) "evaluated such a workflow [open-set detector + promptable model]" | Abstract: automatic annotation with foundation models for 6D pose estimation in disassembly with mixed reality; analysis of how annotation errors propagate | Reword to what the abstract states; the detector + SAM pipeline is not confirmed from the abstract (full text behind paywall) | OpenAlex abstract of 10.1016/j.compind.2026.104564 |
| 2.14 | Section 2.2 / 2.3: "The question of which masks need human input has received little attention" | CHIPS (Wu et al., 2026) estimates uncertainty and "routes challenging cases to human experts" | Soften and position against CHIPS: CHIPS needs few-shot training on the target product and routes by its own uncertainty; T1-L needs no masks of the new product and is evaluated across datasets and models. Add CHIPS to Table 1 | OpenAlex abstract of 10.1007/s00170-026-17765-8 |
| 2.15 | Section 4.6, Rec. (2): "the logit stability is as fast as T1-L" (click-first) | with t_click = 3 s and NaN = 0, T1-L is **not** the fastest signal in click-first mode: stability is faster with HQ-SAM at t_poly 30 / 45 / 79.2 s (22.6 vs 22.9, 25.5 vs 26.2, 32.1 vs 33.8 s) and with SAM 2.1-S at 45 / 79.2 s (33.8 vs 34.4, 43.7 vs 45.5 s), while reviewing more masks (HQ 38 % vs 33 %). Reported in V17 text and Rec. (2) | `results_v17/step0/r_patch_v17.json` cost_v10/pooled/{hq,sam}/interactive_cases (need() in paper17_body.js) |

| 2.16 | Abstract, conclusion, highlight 5, cover letter (iii), Section 4.8, Table 12 | "significantly better than random review" (HQ-SAM, one split, p_Holm 0.0036) | Five new splits: +0.026 [0.007, 0.049], 5/5 splits, p_Holm 0.188 → "better in all five splits, not significant after Holm correction". Single-split result kept as "reference split" | A.1 |
| 2.17 | Section 4.8, SAM 2.1-S | "T1-L is significantly better than the logit stability on both metrics"; "the native score … slightly higher mAP50 … simple alternative" | Five splits: vs stability +0.013, p_Holm 0.994; native below T1-L (0.407 vs 0.423, 4/5). Text now restricted to "on this split" and the five-split result added | A.9, A.10 |
| 2.18 | Section 4.7, HQ-SAM | "the detector confidence and the logit stability are both better than T1-L" | holds on the reference split only; on five splits T1-L has the higher mean (4/5 each), CIs include 0. Both reported | C.1 |
| 2.19 | Rec. (3) and Table 12 row "Many defect-free parts" | "two-stage routing or joint risk" (fixed rule) | choose the combination on cross-fitted seed images; Eq. (4) ranks better (AUROC), recall at 30 % gains ≤ 1.7 points | C.4–C.6 |
| 2.20 | Limitation "trained on one split of one pool" | — | five splits; MDE80 0.02–0.06 mAP50; Magnetic Tile 72–77 % of images with a box | A |
| 2.21 | Table 1, last column | "Yes, 10 seeds" | "Yes, 5 splits × 3 seeds" | A |
| 2.22 | Table 11 (V16 Table 10) | "Joint risk, Eq. (4)"; 0.177 | "Joint risk, Eq. (4), GBDT"; 0.178 (F0.2, F0.3; done) | Step 0 |
| 2.23 | Section 3.2 / 4.1 (implementation), Section 4.4 and Table 6 (HQ-SAM, KSDD2) | GBDT settings listed without early stopping; "stability (0.852) … almost as good as T1-L (0.858)" | state that the library's default early stopping (10 % internal validation split) is active above 10,000 training masks and that the transfer AUROC then varies by up to 0.017 with the row order (Supplementary); KSDD2/HQ-SAM: "as good as T1-L" (stability higher in 3 of 20 orders) | 1.6 |
| 2.24 | Limitation "Fifthly" (no comparison with a separate quality network such as EvanySeg) | not compared | compared now: B1 (ResNet-18 trained on the same masks: close within a dataset, T1-L better in 11 of 16 transfer/cross-model settings, QN better in 1) and B2 (EvanySeg zero-shot: T1-L better in 6 of 8 (ViT-B) and 7 of 8 (ResNet-101); **ResNet-101 EvanySeg better on HQ-SAM KSDD2**). New Section 4.4 paragraphs and Table 7; limitation rewritten | 1.5, 1.7 |
| 2.25 | Section 5.1 (variant without image-area fraction) and conclusion future work "confirm the variant without the image-area feature on new data" | open | D: the variant is better in 1 of 4 cells only (MPDD/HQ-SAM); T1-L with all seven features stays the proposed router. Conclusion states the D result instead of the future-work item | 1.8 D.3 |
| 2.26 | Section 4.5 ("ECE ≥ 0.1 → recalibrate with a few local samples"), limitation on recalibration, conclusion future work "recalibrate the risk with local samples" | recalibration recommended | D: locked ECE 0.022–0.060; Platt on 10–50 local masks made ECE and Brier worse on average in every cell. Text now says this; the 0.1 rule is kept but qualified; open question = larger error-rate shift | 1.8 D.4 |
| 2.27 | Abstract, conclusion, cover letter (ii) | transfer shown on KSDD2 only | add D: locked routers on MPDD and MVTec AD 2 reach AUROC 0.847–0.917 and beat native and stability in all 4 cells (CIs exclude 0). New Section 4.9 and Table 14 | 1.8 D.1 |

Rows are added here when A–E produce results that contradict or qualify a V16 claim. Results against T1-L are kept,
not dropped.

---

## 3. Status of experiments A–E (E dropped for this submission; B3 not run)

| Exp. | What | State on 2026-12-22 | Output folder |
|---|---|---|---|
| A | Sections 4.7–4.8 on 5 new splits × 3 training seeds, both models | **done** 2026-12-24 07:57 (240/240 runs + cross-fit; stopped 2026-12-23 11:44 at split 105 run 30 and resumed 2026-12-24 05:59 without re-running finished runs); results in 1.3 | `results_v17/A/` (logs `run_all.log`, `run_resume.log`) |
| B1 | Quality network (crop + mask → IoU), same folds as T1-L | **done** 2026-12-24 20:04 (export 09:18; stopped by the authors 10:08 and resumed 19:58, finished settings skipped); results in 1.5 | `results_v17/B/b1_masks/`, `b1_qnet/` |
| B2 | EvanySeg zero-shot (ViT-B; ResNet-101 secondary) | **done** 2026-12-25 01:17 (EvanySeg networks on the CPU after three machine resets with them on the GPU; deviation log 2026-12-24); results in 1.7 | `results_v17/B/b2_evanyseg/` |
| B3 | SAM 3 box prompt + routers transferred to SAM 3 | script ready, selftest passed (SAM 2.1-S through the B3 code reproduces the stored rows, diff 0); queued after D; **needs the authors' Hugging Face login** for the gated `sam3.pt`. Optional for this submission | `results_v17/B/b3_sam3/` |
| C | Detector boxes: combiner chosen from cross-fitted seed boxes; all / hit / false boxes; Table 12 | **done** 2026-12-24; results in 1.4 | `results_v17/C/` |
| D | MPDD + MVTec AD 2, locked routers, one-shot test, recalibration n = 10/20/50 | **done** 2026-12-25 01:52, run once with the lock (MPDD 282, MVTec AD 2 test_public 705 defect images, 0 missing masks); results in 1.8 | `results_v17/D_lock/`, `results_v17/D/` |
| E | Inspector study | **dropped from this submission (authors' decision, 2026-12-23).** Tool, protocol, KMITL ethics drafts and analysis script are kept for a later study; no participant data exists | `results_v17/E_human_study/` |

### 3.1 Pipeline checks done before the runs (these are code checks, not results)

| Check | Result | File |
|---|---|---|
| A: split function and inference reproduce V16 | seed-42 split identical; 20 pool images × 2 models, all feature differences 0.0 | `results_v17/A/selftest/selftest.json` |
| D: lock | 4 routers (T1-L and without area × SAM 2.1-S and HQ-SAM), trained on 14,948 rows of tiers_main, locked before the new data was on this computer; LOCK.json SHA-256 92e0d261… | `results_v17/D_lock/LOCK.json` |
| D: feature code | the D code reproduces 28 rows of tiers_main exactly (all differences 0.0) | `results_v17/D/selftest.json` |
| B2: EvanySeg ViT | pure-PyTorch ViT vs transformers 5.27.1: max difference 2.4e-7 on 16 real inputs | `results_v17/B/b2_evanyseg/selftest.json` |
| B1, C, E | smoke tests in the scratchpad only (outputs not kept); E analysis run on an empty template only | — |

---

## 4. Where the results went into the manuscript

All sections of 1 are written into PaperV17 by `_build_scripts_backup/make_v17.py` (stages 1–3; every number is read from
`results_v17/paper_numbers_AC.json`, `paper_numbers_BD.json`, `B/t1l_row_order.json` or `step0/`, and the statements are
guarded by need() checks that stop the build if a result changes). B1/B2: Section 4.4 and Table 7; D: Section 4.9 and
Table 14; Step 0: see 2.1–2.15. E: not in this submission, so the review-cost model stays an assumption, labelled as
such, with the sensitivity analysis of 2.10 and a limitation; no time saving is stated as measured.
