# ANALYSIS_PLAN.md — V17 experiments (status: APPROVED 2026-12-22)

Decisions recorded at approval (2026-12-22, before any V17 experiment result was seen):
- Plan approved as written.
- Experiment A: 5 splits (split seeds 101–105), stratified by category.
- Experiment D: MPDD and MVTec AD 2 (`test_public`).
- Defaults kept, because the plan states them and no change was requested: primary metric mask mAP50; EvanySeg evaluated only, without redistribution.
- Still waiting on the authors: SAM 3 weights (`sam3.pt`), and the downloads of MPDD and MVTec AD 2, which need manual registration.
  (Update 2026-12-23: MPDD and MVTec AD 2 `test_public` are downloaded; neither needed registration. SAM 3 still needs the authors' Hugging Face login.)

Date: 2026-12-22. Applies to the experiments requested after PaperV16 (Computers in Industry submission).
Working repository: `bananafinisforjernal/` (holds the GPU code, datasets and all earlier results).
New outputs only go to `bananafinisforjernal/results_v17/`. Every run writes its seed, config and package
versions next to its results. Nothing in `results_v6` … `results_v16` is modified. The public repo
`sam-defect-quality-routing/` (still at V13) is updated only after the results are final.

Rules that apply to every experiment:
- R1 No number is reported unless it comes from a results file under `results_v17/`; every table names its file.
- R2 No feature, threshold, hyperparameter, combiner or recalibration choice is made with test data.
  Hyperparameters of T1-L are those of V16 (GBDT: 200 trees, lr 0.05, 15 leaves, min 20 per leaf, L2 1.0; LR: C = 0.5).
- R3 All comparisons where T1-L loses or ties are reported in the main tables, not only in the supplement.
- R4 Anything not listed here as confirmatory is labelled exploratory in the paper.

---

## 0. Step 0: re-run of Tables 5 and 10 (done; GPU part still finishing)

| Check | Script | Output | Result |
|---|---|---|---|
| Table 5: all 33 cells (6 model × dataset rows; T1-L, T1-L without area, T1-F, MetaSeg, native score, stability; AUROC and escape at 30%). LOCO models re-trained from the per-region feature table, AUROC from `sklearn.roc_auc_score` | `scripts/v17_step0_table5.py` | `results_v17/step0/table5_rerun.{csv,json}` | 33/33 match after rounding; max abs. AUROC difference 0.0005, max escape difference 0.05 pp; 48 s on CPU |
| Table 10: means of all 15 arms of the 10-seed blocks, and the four Holm p-values quoted in Section 4.8, recomputed from the per-seed CSV | `scripts/v17_step0_table10.py` | `results_v17/step0/table10_rerun.json`, `table10_means_rerun.csv` | 4/4 p-values match (0.0036, 0.033, 0.0094, 0.138). 29/30 means match. SAM 2.1-S random mAP50-95 is exactly 0.1775 (sum 1.775 / 10) and is printed as 0.177; should be 0.178 with round-half-up. Rounding only |
| Table 10: four HQ-SAM arms re-trained on the GPU with seed 0 (no review, random 30%, T1-L 30%, GT for all detected) | same, `--train` | `results_v17/step0/table10_retrain_seed0.csv` | 4/4 arms identical to the stored seed-0 values (mAP50, mAP50-95 and number of training images). Training took 278–307 s per run, compared with 184–248 s for the stored runs |
| Earlier bridge check (V16) for SAM 2.1-S seed 0 | `scripts/v16_bridge_check.py` | `results_v16/bridge/hitl_bridge.csv` | identical to stored values |

Findings to report, although the printed numbers reproduce:
- F0.1 Code does not match the text. Section 3.1 says the stability is set to 0 when the denominator is empty.
  In the LOCO/transfer analysis (`results_v10/tiers/tiers_main.csv`), HQ-SAM stability is NaN for 58 empty masks
  (MVTec AD 5, VisA 26, Magnetic Tile 27; all 58 are erroneous), and these rows are dropped from the stability
  baseline only. Scoring them as the text says gives HQ-SAM stability AUROC 0.791 / 0.747 / 0.875 instead of
  0.791 / 0.745 / 0.870. On Magnetic Tile, stability (0.875) is then above T1-L (0.868).
  The pool analysis (Sections 4.7 and 4.8) already sets NaN to 0, so only Tables 5–7 and the text that quotes them are affected.
  In V17 all baselines use NaN → 0, as the text states. Source: `scripts/v17_step0_stability_nan.py` →
  `results_v17/step0/stability_nan_check.json`. The KSDD2 rows (Tables 6 and 7) have not been checked yet; this check is part of A.0.
- F0.2 Table 9 labels the joint-risk column "Joint risk (LR)", but the detector arm "Joint risk, Eq. (4)" in Table 10
  uses the GBDT version (`scripts/v11_setting_b_dual.py`, lines 340 and 407). The labels must name the variant.
- F0.3 The rounding mentioned above (0.177 → 0.178).

Step 0 found no number that differs from the paper by more than rounding. Therefore no stop is needed, but F0.1 changes one claim (Section 4.3: "stability alone (0.870) is as good as T1-L (0.868)" becomes "slightly better").

---

## Experiment A — multiple splits for Sections 4.7–4.8 (confirmatory)

**Question.** Does review in T1-L order improve the inline detector more than random review, and more than the
simpler signals, when the split and the seed detector change?

**Design.**
- Splits: K = 5 new image splits (split seeds 101–105), built with the V16 function `split_seed_pool_test`
  (per category: 20% test, 20% seed of which 20% validation, rest pool). "Split by category" is read as
  stratified by category, so that every category is present in seed, pool and test (as in V16). *Please
  confirm; a category-disjoint split cannot be used here, because the detector must have seen the category.*
  Datasets: MVTec AD + Magnetic Tile, as in V16. The V16 split (seed 42) is kept as a sixth, reference split
  and is not part of the confirmatory analysis.
- For each split: a new seed detector (YOLO11n-seg, 60 epochs, seed 0, selected on seed-validation only),
  detector boxes on the pool, masks from HQ-SAM and SAM 2.1-S, T1-L trained on VisA only (as in V16; fixed).
- Arms per model (b = 30% of the images with at least one non-empty mask): no review; random (new draw per
  training seed); native score; stability; detector confidence; joint risk (Eq. 4, GBDT, as in V16); T1-L; GT for
  all detected images. Ranking of an image = max region risk, as in V16.
- Training seeds: 3 per split (0, 1, 2): 8 arms × 2 models × 3 seeds = 48 YOLO runs per split, 240 in total.
- Test: the split's own test images. Each trained detector is evaluated on three test sets: all, MVTec AD only,
  Magnetic Tile only (extra validation passes, no extra training).
- Defect-free images (Section 4.7): the same 1,419 OK images, added at 0%, 50%, 66.7% and 77.4% to each split's pool;
  only routing metrics (no YOLO training), as in V16.

**Primary metric.** Mask mAP50 on all test images. Secondary: mask mAP50-95; MVTec AD and Magnetic Tile
separately; routing AUROC/AUPRC and precision/recall at 30% (Section 4.7 metrics).

**Hypotheses (confirmatory), per model, each one-sided only in the reporting of direction, tested two-sided.**
- H-A1 T1-L > random. H-A2 T1-L vs native score. H-A3 T1-L vs stability. H-A4 T1-L vs detector confidence.
  H-A5 T1-L vs joint risk. H-A6 T1-L vs no review (sanity check).
- Holm correction over H-A1–H-A5 within each model × metric (same family as V16). H-A6 is reported without correction.

**Statistics.** The split is the unit of variance.
- Effect = mean over the 3 seeds of (mAP_T1-L − mAP_other) per split; report the mean over splits,
  each split's value, and the 95% CI from a two-level bootstrap (resample splits, then seeds within splits;
  10,000 replicates; percentile).
- Mixed model as a check: `mAP ~ arm + (1 | split) + (1 | split:seed)` fitted with `statsmodels` MixedLM (REML);
  report the arm contrast, its 95% CI and the variance components (split vs seed). p-values from the
  mixed model are secondary; the paper reports effect sizes and CIs first.
- With only 5 splits the bootstrap CI is coarse and the split-level t-test has 4 degrees of freedom. I will report
  the minimum effect detectable with 80% power, computed from the observed split SD, so that a non-significant result is
  not read as "no effect". Option: 8 splits instead of 5 (+~8.5 h GPU) — your choice.
- Report also "number of splits in which T1-L is better" (sign count).

---

## Experiment B — missing baselines (confirmatory for the quality network, descriptive for the rest)

**B1. Quality network (learned IoU regressor).**
- Input: crop around the prompt box (box enlarged by 20%, resized to 128 × 128): RGB + binary mask = 4 channels.
- Model: ResNet-18 (ImageNet weights, first convolution widened to 4 channels, ~11.2 M parameters); output = predicted IoU
  (sigmoid, MSE loss); risk = 1 − predicted IoU.
- Fixed in advance: AdamW, lr 3e-4, weight decay 1e-4, batch 128, 12 epochs, flips + 90° rotations, seed 0. No tuning.
  If training diverges, a single fallback (lr 1e-4) is allowed and is decided on the training folds only.
- Exactly the same evaluation splits as T1-L: LOCO within each dataset (32 folds per model) and the transfer settings of
  Table 6 (including KSDD2 and SAM 2.1-S → SAM 2.1-L, HQ-SAM → SAM 1).
- Requires a mask-export pass: the per-region masks of V10 were not saved (only features). Same boxes, same models.
  Before use, the re-generated masks are checked against the stored per-region IoU (tolerance 1e-4); if they differ,
  I stop and report.
- H-B1: T1-L vs quality network, AUROC difference with category-cluster bootstrap CI (as in V16). Reported whichever wins.

**B2. EvanySeg (zero-shot, no re-training).** Code and three checkpoints are public (GitHub ahjolsenbics/EvanySeg,
weights on Google Drive; README: "only part of the models have been open-sourced"). **No licence file is present.**
Plan: use the ViT-B_Bbox_Dice checkpoint as published, evaluate only, do not redistribute weights. Descriptive only,
because it was trained on medical images. If the weights cannot be downloaded or run, I report that and skip B2.

**B3. SAM 3 with box prompts.** Ultralytics 8.4.182 (installed) supports SAM 3, but the weights are gated on Hugging Face
(facebook/sam3, SAM License). **You must request access and download `sam3.pt`**; access requests are sometimes rejected.
Plan: SAM 3 with the same boxes in all 4 conditions on MVTec AD, VisA, Magnetic Tile and KSDD2; mask IoU and error rate
as in Table 3/4; then apply, without re-training, the routers trained on SAM 2.1-S and on HQ-SAM to the SAM 3 masks.
If SAM 3 returns no predicted-IoU score or no logits, the missing features are imputed with the training median (the same rule as V16)
and this is stated; the T1-L-geometry-only variant is reported as well.

**Metrics for B.** AUROC, AUPRC, escape at 30%, ECE (10 bins), Brier, runtime per mask (median of timed jobs, same GPU),
number of parameters.

---

## Experiment C — detector boxes as the main setting (uses the outputs of A)

- Every routing result on detector boxes is reported for three subsets: all boxes; boxes that hit a defect
  (`box_has_gt = 1`; label = IoU < 0.5 with the matched GT region); false boxes (`box_has_gt = 0`; all erroneous by
  definition, so AUROC is undefined: report the share of false boxes caught at 30% and the AUROC for separating false boxes from hit boxes).
- Choice of the combination of detector confidence and T1-L from training data only. Candidates fixed in advance:
  (c1) Eq. (4) with GBDT; (c2) Eq. (4) with LR; (c3) logistic stacking of [P_T1-L, p_det]; (c4) two-stage 15%/15%.
  Training data: detector boxes on the split's own seed images, obtained by 3-fold cross-fitting (3 detectors per
  split, each trained on 2/3 of the seed images and predicting on the remaining 1/3), so every box has a label and no pool or
  test image is used. Selection criterion fixed in advance: highest recall of erroneous masks at b = 30% (all boxes);
  ties within 0.01 → simplest candidate (c1 < c2 < c4 < c3). The selected combiner is then evaluated once on the pool.
- "When to use which signal" (exploratory): per split × model × dataset cell, record which signal has the best
  recall at 30%, and relate the T1-L minus best-alternative difference to properties that are known before review
  (false-box share estimated on the cross-fitted seed boxes, model, dataset, mean native score). Result becomes the
  revised Table 12; labelled exploratory.

---

## Experiment D — confirmation on new data (one-shot)

**Candidate datasets (pixel masks, not used so far). Please choose 2–3.**

| Dataset | Content | Masks | Licence | Notes |
|---|---|---|---|---|
| MPDD (Jezek et al., ICUMT 2021) | 6 types of metal parts, varied pose and lighting, ~1,300 images | pixel-precise | CC BY-NC-SA 4.0 (per anomalib docs; check the original download page) | Closest to an industrial line; recommended |
| MVTec AD 2 (Heckler-Kram et al., IJCV 2026) | 8 objects, harder lighting, transparent and overlapping parts | pixel-precise for `test_public` only | CC BY-NC-SA 4.0 | Same producer as MVTec AD, new objects; only the public test split can be used |
| VISION Datasets (Bai et al., 2023) | 14 industrial sets (castings, PCB, cables, screws, …) | polygons drawn from box labels | annotations CC BY-NC 4.0; images under each source's Roboflow licence | Largest and most varied; licence must be checked per source; polygons are coarser |

Recommendation: MPDD + MVTec AD 2 (`test_public`). All three are non-commercial, which is acceptable for research.

**Lock before looking.** Before any mask of the new data is generated: train T1-L and T1-L without area on all
three main datasets (GBDT, V16 hyperparameters; one model per segmentation model), save the model files, write their
SHA-256 hashes, the feature list and this section into `results_v17/D_lock/LOCK.json`, and copy the hashes into
RESULTS_SUMMARY.md. The test is run once; a later change to the model is reported as a deviation.

**Primary hypothesis.** H-D1: T1-L without area has AUROC > native score and > stability on the new data
(image-cluster bootstrap CI of the difference). H-D2: same for T1-L. Both reported whatever the outcome.

**Recalibration.** n = 10, 20, 50 locally labelled masks drawn at random (200 repetitions per n, seeds 0–199); Platt
scaling of the T1-L logit fitted on these masks only; ECE and Brier on the remaining masks; mean and 95% interval over
the 200 draws. AUROC is unchanged by a monotone recalibration and is reported for completeness. Fixed in advance:
Platt only (isotonic is not used for n ≤ 50).

---

## Experiment E — study with real inspectors (preparation only; no participant data is simulated)

Deliverables (written, not run): `results_v17/E_human_study/`
- `tool/`: local web page (Python standard-library server + HTML/JS, runs offline) showing image, box and mask; buttons
  accept / reject / edit (brush and eraser). Logs automatically per mask: time to decision, time spent editing, final mask.
  Neither the order method nor any risk value is visible to the participant.
- `PROTOCOL.md`, `CONSENT_FORM.md` (Thai + English), `PARTICIPANT_FORM.md` (ID only, role, years of inspection/annotation
  experience; no name stored in the data files), `analysis/analyze_human_study.py` (tested only on an empty template, never on invented data).

Design to approve:
- 3–5 participants, each 160 masks (2 blocks of 80) from HQ-SAM, drawn from the V17 data with GT.
- Two mask sets A and B matched on dataset, defect size class and true error rate (stratified draw, error rate ±2 pp).
- Conditions: random order vs T1-L order (highest risk first). Counterbalanced: set × condition × block order (Latin
  square over 4 sequences). Participants are not told which order is used.
- 20 extra masks seen by every participant (randomly placed) for inter-rater agreement.
- Measures: time per decision, editing time, miss rate (erroneous mask accepted), false rejection rate, IoU after
  editing (vs GT), errors found within the first 30% of the block, Fleiss' κ on the shared masks.
- Analysis: per-participant differences and a mixed model with participant as random effect; with 3–5 people this is a
  pilot study and will be reported as such. The measured edit and inspection times replace t_edit = 10 s in Section 3.4;
  the old values remain as a sensitivity analysis.
- **Ethics: check KMITL's human-research ethics requirements (exemption or review) before collecting any data.**
  The tool and forms are prepared so that they can be attached to the application.

---

## Deliverables after the runs
1. Tables and figures for the paper (`results_v17/paper_tables/`, `results_v17/figures/`).
2. `results_v17/RESULTS_SUMMARY.md`: result of each item, source file, supports / contradicts V16.
3. List of V16 claims to change or remove (starts with F0.1–F0.3 above).

---

## Estimated run time (RTX 4080 Laptop, measured unit times)

Unit times: one YOLO11n-seg downstream run = 194 s training (mean of 215 stored runs) + ~15 s evaluation ≈ 3.5 min;
segmentation 61 ms (SAM 2.1-S) and 161 ms (HQ-SAM) per image (Table 11).

| Item | Work | GPU wall-clock |
|---|---|---|
| A | 5 splits × (seed detector ~5 min + pool and OK-image inference ~10 min + 48 YOLO runs × 3.5 min) | ~15.5 h |
| A option | 8 splits instead of 5 | ~25 h |
| C | 3 cross-fitted detectors per split (~4 min each) + CPU analysis | ~1 h |
| B1 | mask export SAM 2.1-S + HQ-SAM, 4 conditions (~1 h) + quality network, ~80 training folds × ~2 min | ~3.5–4 h |
| B2 | EvanySeg inference on ~33,000 masks | ~0.5 h |
| B3 | SAM 3 (~850 M parameters), 4 conditions on 3,558 images; latency not yet measured on this GPU, estimate 0.3–0.5 s per box | ~1.5–2.5 h |
| D | 2 new datasets, 2 models, 4 box conditions + recalibration (CPU) | ~1 h |
| E | tool and documents (no GPU) | — |
| **Total** | | **~23–25 h GPU (5 splits)**, run over 2–3 nights; analyses and writing on CPU in between |

The longest item (A) can start first; B and D need your decisions below.

---

## Decisions needed from you before I start
1. Approve this plan (or change it).
2. Splits for A: stratified by category (as in V16) — confirm; 5 splits or 8.
3. Datasets for D: MPDD and MVTec AD 2 `test_public` (recommended), or another choice.
4. SAM 3: request access to facebook/sam3 on Hugging Face and put `sam3.pt` in `bananafinisforjernal/models/`.
5. EvanySeg: accept use of the weights without a licence file for evaluation only (no redistribution)?
6. Primary metric for A: mask mAP50 (as in V16) — or switch to mAP50-95, which was the significant one for SAM 2.1-S
   (deciding now, before the results, keeps the choice independent of the outcome).

---

## Deviation log (changes after approval; each made before any V17 result was seen)

| Date | Item | Change | Reason |
|---|---|---|---|
| 2026-12-22 | A, mixed model | `mAP ~ arm + (1 \| split) + (1 \| split:seed)` becomes `mAP ~ arm + (1 \| split) + (1 \| split:seed) + (1 \| split:arm)` (statsmodels MixedLM, REML) | Without the split × arm term, the model treats split-to-split variation of the arm effect as seed noise, and its p-values come out too small. Found while testing the code on V16 data rearranged into two pseudo-splits in the scratchpad (not a V17 result). The split-level paired t-test and the two-level bootstrap stay the primary inference, as planned. |
| 2026-12-22 | A, native-score arm for HQ-SAM | Included (V16 had it for SAM 2.1-S only) | The plan lists the same 8 arms for both models. The HQ-SAM native score is the IoU of the SAM token (Section 3.1); this is stated with the result. |
| 2026-12-22 | A, random draw | Draw seed = split seed × 100 + training seed | Fixed in the code before the run (`scripts/v17_expA_multisplit.py`). |
| 2026-12-22 | B1, crop | Crop = prompt box **united with the mask's bounding box**, grown by 20 % (10 % per side, at least 8 px) | With the box alone, mask leakage outside the box would be invisible to the network, while T1-L sees it through inside_frac; the union makes the baseline stronger, not weaker. Decided while writing `scripts/v17_expB1_export.py`, before any B1 output existed. A 2-epoch smoke test (scratchpad, Magnetic Tile only) was run afterwards to check the code; it changed no setting. |
| 2026-12-22 | B1, details the plan left open | Constant lr (no schedule); ImageNet normalisation for RGB, (x − 0.5)/0.5 for the mask channel; mask-channel weights of the first convolution = mean of the RGB weights; per-sample flip and 90° rotation; the fallback (lr 1e-4) is triggered when a training loss is not finite or the last-epoch loss is not below the first. ECE/Brier of the quality network use risk = 1 − predicted IoU as the error probability (as for the native score). Also evaluated: HQ-SAM → SAM 1 for All 3 → KSDD2, besides the three leave-one-dataset-out plans. | Filled in before any B1 output; written in the header of `scripts/v17_expB1_qnet.py`. |
| 2026-12-22 | D, details fixed in the lock | Box conditions pad10/pad30/pad50/jitter as in the main benchmark; stability baseline with NaN (empty mask) = 0 as in Section 3.1 (primary), dropping NaN rows as sensitivity; Platt = LogisticRegression(C = 1.0) on the logit of the locked probability; a draw with a single class keeps the raw probability and is counted; H-D1/H-D2 counted as supported only if both 95 % CIs exclude 0. Locked in `results_v17/D_lock/LOCK.json` (SHA-256 92e0d261…) before MPDD or MVTec AD 2 was on this computer. | The plan left these open. Code check: `--selftest` reproduces 28 tiers_main rows exactly; the evaluation code was run on KSDD2 (already in Table 6) only to test it. |
| 2026-12-22 | C, details | Selection criterion = recall of all erroneous boxes (false boxes count as erroneous) at 30 % of all boxes; c3 evaluated out of fold over the three cross-fit folds for the choice, refitted on all cross-fit boxes for the pool; the choice is made per split × model; Table 12 draft groups cells by the seed-box false-box share (above / at or below the median over cells). | The plan left these open; fixed in `scripts/v17_expC_analyze.py` before any cross-fit output existed. Code tested on V16 data in the scratchpad. |
| 2026-12-22 | B2, EvanySeg | ViT-B_Bbox_Dice evaluated as planned. ResNet101_Bbox_Dice is added as a secondary row: also public, and costs nothing extra. The input is the one in the EvanySeg code (prompt-box crop, red channel = 0.5 R + 0.5 mask, 224 px, ImageNet normalisation), risk = 1 − predicted Dice. Boxes narrower than 16 px are kept: EvanySeg's own preprocessing skips them, so AUROC on boxes ≥ 16 px is reported as well. The checkpoint uses transformers-4.x key names. It is run with a pure-PyTorch ViT-B/16, which agrees with transformers 5.27.1 (keys renamed) to within 2.4e-7 on 16 real inputs. That is why transformers 5.27.1 was installed in .venv. Weights live outside the project (`../external_untrusted/EvanySeg_weights/`, SHA-256 in the script header) and are not redistributed. | Fixed in `scripts/v17_expB2_evanyseg.py` before any EvanySeg result on our data. The smoke test (4 images) only checked the code. |
| 2026-12-22 | E, review unit | One image with its proposed pseudo-label (union of the HQ-SAM masks of all detector boxes), taken from the Experiment A pool; error = image IoU < 0.5; T1-L order uses the image risk (max region risk) | This is the unit reviewed in Section 4.7, so the measured times enter the cost model directly. Size classes (GT area < 0.5 %, 0.5–2 %, ≥ 2 % of the image), 6 practice units and the Latin-square sequences are fixed in `scripts/v17_expE_build_study.py`. |
| 2026-12-23 | B3, details fixed before any SAM 3 output exists | Mask call = vt.sam2_one through Ultralytics SAM3Predictor (BGR image, single-mask output, conf 0.01), the call that produced the stored SAM 2.1-S rows; boxes and features as in B1/D. Routers: GBDT (primary) and LR trained on stored SAM 2.1-S or HQ-SAM rows of the other suites (KSDD2 ← all three); feature sets T1L and T1L_geom; training-median imputation. Baselines: −conf and −stability with NaN = 0 (D-lock rule). Cluster bootstrap 10,000 reps, seed 2026 (category; image for KSDD2). Runtime = median per-box and per-image encoder time. Code check: with SAM 2.1-S weights the script reproduces the stored tier rows exactly (results_v17/B/b3_sam3/selftest.json) | The plan text left these open; they follow the existing B1/D conventions |
| 2026-12-23 | E dropped from this submission (authors' decision) | The submission uses Step 0 and A–D. E's materials stay in results_v17/E_human_study/ for a later study; no ethics submission and no data collection now. The manuscript keeps the review-cost model as an explicit assumption with a sensitivity analysis and a limitation | Ethics approval must come before data collection, and KRIS advises submitting at least 3 months ahead, so E cannot finish before submission. Decided before any A–D result was seen |
| 2026-12-23 | `scripts/v17_expA_analyze.py`: added a guard that stops with a message when fewer than two splits have results (it used to crash). The statistics are unchanged. Code test on a perturbed scratch copy of split 101 only; those numbers were deleted and are not reported | none |
| 2026-12-24 | C, use of the "when to use which signal" draft | The plan said the exploratory result "becomes the revised Table 12". In the result, the false-box level (above / at or below the median) coincides with the dataset in every cell (MVTec AD above, Magnetic Tile below), so the draft cannot separate the two and supports no rule. It is reported as one exploratory paragraph in Section 4.7 (with that caveat) and in RESULTS_SUMMARY C.10; Table 12 keeps its recommendation format, with the rows on detected boxes and defect-free images updated from A and C | Decided after seeing `results_v17/C/table12_draft.csv`; recorded here because it changes how a planned output is used, not any number |
| 2026-12-24 | B1 / Table 6, added check | While comparing B1 with Table 6, T1-L (same rows) differed in the four transfer settings with > 10,000 training rows. Cause: sklearn HistGradientBoosting early stopping (`early_stopping="auto"`, 10 % validation split that depends on the row order). Added `scripts/v17_t1l_row_order.py`: T1-L re-trained in 20 random row orders, reported as a range | Descriptive robustness check found after the B1 results; no model, feature or threshold is chosen from it; Table 6 keeps the stored values and the range is reported (RESULTS_SUMMARY 1.6) |
| 2026-12-24 | B2, execution | The computer reset three times while B2 ran with the EvanySeg networks on the GPU (20:15, 21:11, 21:20; Kernel-Power 41, NVIDIA driver event 153 before the third). HQ-SAM stays on the GPU (as in the B1 export, which ran without problems); the two EvanySeg networks now run on the CPU (`--net-device cpu`), and rows are checkpointed every 100 images. Check on 100 images × 4 conditions (592 masks): CPU vs GPU predicted Dice differs by at most 3.5e-6 (ViT-B, primary) and 1.6e-3 (ResNet-101, secondary); re-generated IoU identical | Execution change only; no setting, model or threshold changed. The planned runtime "same GPU" cannot be reported for EvanySeg: its runtime is the CPU time and is labelled as such |
| 2026-12-25 | D, execution and reporting | None in the analysis: the run used the lock (SHA-256 92e0d261… recorded in `D/results.json`), ran once (01:17–01:52) and wrote `RUN_DONE`. Reporting additions that are descriptive only (no CI was planned for them): T1-L vs T1-L without area, per-box-condition AUROC, and the stability with NaN rows dropped. The manuscript uses them as such | none |
