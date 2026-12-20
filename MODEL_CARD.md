# Model Card: Deepfake Face-Video Detector (v1 and v3)

**Author:** Ahmed Mhamdi · **Date:** December 2026 · **Status:** research project, work in progress
**Weights:** private (trained on DFDC data, which is licensed for research only). They are not published.

---

## 1. Summary

This project contains two systems built with the **same training recipe**. They differ in how the training and test data were split.

| | **v1** (split by source video) | **v3** (familiarity-reduced split) |
|---|---|---|
| Measures | deepfakes of **familiar-looking** faces (96.6% of test faces have a very similar face in training) | deepfakes of **less familiar** faces (median nearest-training similarity 0.729, vs 0.875 for v1) |
| Models | 6 × EfficientNet (B3 ×3 seeds + B4 ×3 seeds) | 2 × EfficientNet (B3 + B4, seed 42) |
| Frame-level test AUC | **0.991** [0.989, 0.993] | **0.923** [0.909, 0.934]; **0.947** [0.939, 0.954] without one atypical cluster (37% of the test) |
| Use it to | report the in-distribution ceiling | **estimate real-world behaviour on new people** |

> **Summary:** strong on faces similar to the training data (AUC 0.99). Clearly weaker on less familiar faces (AUC ≈ 0.92–0.95). The false-positive rate depends strongly on the operating threshold and on recording conditions.

---

## 2. Model details

- **Architecture:** EfficientNet-B3 and EfficientNet-B4 (timm), ImageNet-pretrained, with a single-logit output head. Input is a 224×224 RGB face crop with ImageNet normalisation.
- **Training recipe** (chosen in Steps G–J on validation data):
  - class-weighted BCE loss
  - cosine schedule with warm-up, peak LR 8e-4, weight decay 1e-4
  - batch 64, mixed precision
  - **10 epochs**
  - "strong" augmentation: colour, quality (downscale / JPEG / blur), noise, cutout
- **Ensembling:** the mean of the model logits.
- **Calibration:** temperature scaling, fitted on half of the validation set and checked on the other half. v1: T = 1.545. v3: T = 2.096. Both models were **over-confident** before calibration.
- **Inference precision:** float32, with a non-finite guard. One model produced NaN under heavy corruption in float16.
- **v1 weight fingerprints (sha256, first 12 hex):** B3 `f8331865eca0`, `4a39de259428`, `6d1605281952`; B4 `690088287d31`, `ea6ec5c32e6b`, `4c5379e7ec80`.

### Video pipeline
1. Read 16 evenly spaced frames.
2. Detect faces with MTCNN (confidence ≥ 0.90) using a **3-stage cascade**: half resolution → full resolution → full resolution with CLAHE contrast enhancement.
3. Track every person across frames (nearest centre within 0.5 face-widths; keep tracks with ≥ 4 frames).
4. Make `box_stretched` crops at 224×224.
5. Score each person = mean frame logit. The **video score = the most suspicious person** (max over persons).
6. If no stable face is found, the system returns an **explicit abstention** ("cannot analyse"). It never silently returns "real".
- **Speed:** about 2.1–2.4 s per video on one T4 GPU, dominated by video decoding and face detection.

---

## 3. Intended use

- **Intended:** research and education on deepfake detection; a **triage aid** that flags videos for **human review**.
- **Out of scope:**
  - automated decisions about individuals
  - legal or forensic evidence
  - moderation without human review
  - use on other datasets or newer generators without re-validation
  - any use that conflicts with the DFDC research-only licence

---

## 4. Evaluation data

- **Frame level:** face crops from DFDC (one crop per video, from the `dagnelies/deepfake-faces` Kaggle dataset). See `DATA_CARD.md`.
- **Video level:** the DFDC sample videos (`train_sample_videos`), split by source group. 79 "final" videos (64 fake / 15 real) were locked until the final test. The 400 unlabeled competition test videos were used **only** to measure face-detection coverage.
- **All test sets were opened once**, with the system frozen in advance (`final_system.json`, `final_system_v3.json`), and the test code was dry-run on validation first.

---

## 5. Results

### 5.1 v1: frame level (test: 4,834 images, 2,489 source groups, balanced)
| Metric | Value |
|---|---|
| AUC (95% group-bootstrap CI) | **0.9912** [0.9885, 0.9934] |
| Single models (test) | 0.9851–0.9886: all below the ensemble |
| Optimism gap (val − test) | +0.0020 |
| ECE raw → calibrated | 0.0226 → 0.0129 |
| Threshold p > 0.5 | recall 0.965, false positives 117/2,417 (4.84%) |
| **Policy threshold** p > 0.9896 (5% fakes, a false positive costs 5× a miss) | recall **0.745** [0.727, 0.762], false positives **1/2,417** (0.04%, 95% CI ≤ 0.23%) |
| Precision if 5% of inputs are fake | threshold 0.5: **0.51**; policy: **0.99** (worst case 0.94) |

### 5.2 v1: video level (79 locked videos, 64 fake / 15 real; the official result)
| Metric | Value |
|---|---|
| Video AUC | **0.983** [0.956, 1.000] |
| Threshold 0.5 | fakes caught **51/64** (0.80 [0.68, 0.89]); false alarms **0/15** (95% CI ≤ 21.8%) |
| Errors | 13 = **9 "no face found"** (one dark scene, 3 source videos) + 4 genuine misses |

**Post-hoc** (after the improved detector; *not* an independent test): coverage 78/79, fakes caught 59/64, false alarms 0/15. On 400 unlabeled videos, the new detector raised coverage from **97.0% to 98.2%** (5 videos fixed, 0 broken) at the same speed.

### 5.3 v3: frame level (familiarity-reduced test: 7,803 images, 6,355 fake / 1,448 real)
| Metric | Value |
|---|---|
| AUC | **0.9227** [0.9092, 0.9336] |
| AUC without the largest look-alike cluster (37% of the test) | **0.9467** [0.9392, 0.9535]; validation: 0.9491 |
| Per-cluster AUC (21 measurable clusters) | median 0.967, worst 0.903 |
| ECE raw → calibrated | 0.0855 → 0.0530 |
| Operating point: 5% false alarms on validation (p > 0.916) | recall **0.691**, false alarms **4.8%**, precision at 5% fakes **0.43** |
| Policy threshold (p > 0.9971) | recall **0.19**, false alarms **0/1,448** (≤ 0.25%) |

### 5.4 Robustness
- **Corruption benchmark** (v1 validation; 5 corruptions × 3 levels + clean): mean AUC 0.979–0.982, worst condition 0.940–0.961. More robust than the B0 baseline (0.976 / 0.940).
- **Dark + small faces** (controlled stress test, real faces darkened ×0.28 and reduced to 55 px):
  - v1: real faces called fake rose from **1.7% to 25%**
  - v3: false alarms rose from 4.8% to 13.3% (AUC 0.923 → 0.826)

---

## 6. Factors and known limitations

1. **Face familiarity (the most important one).** v1's false-alarm rate on real faces rises from **1.3%** for faces very similar to training to **36%** for unfamiliar ones. Fake recall also drops (98.5% → 89%). The v1 split was by source video, but DFDC actors appear in many videos. v3 removes this shortcut: its false-alarm rate is roughly flat across familiarity. But overall accuracy is lower (AUC ≈ 0.92–0.95).
2. **Recording conditions.** Dark scenes and small faces push real faces toward "fake", and the effects add up. In dark, small-face scenes at 5% prevalence, most alarms would be false. Training with low-light / tiny-face augmentation was **tested and rejected**: it reduced stress-test false alarms but cost 0.027 clean AUC.
3. **Dataset selection bias.** The face-crop dataset omits videos whose faces were hard to extract. All failures of face detection in the final test came from such videos. Benchmarks built on this dataset are optimistic for hard recording conditions.
4. **Calibration differs between groups of people.** One threshold yields different trade-offs on different clusters (e.g. false alarms 1.4% / recall 59% on the largest cluster, vs 5.8% / 76% elsewhere).
5. **Fairness not measured.** No demographic labels were available, so error rates by skin tone, age or gender are **unknown**.
6. **Old generators.** DFDC fakes (2019–2020) only. Newer generation methods are untested and likely harder.
7. **Training data:** one frame per video. Temporal cues are not learned.
8. **Video-level calibration:** temperatures and thresholds were fitted on frames and applied to videos. Video-level operating points (e.g. policy recall) are therefore approximate.
9. **Small video test sets:** 15 real videos (v1) and 9 (v3 clean subset). False-alarm rates at video level have wide intervals (e.g. 0/15 → up to 22%).
10. **Multi-person scenes:** "max over persons" adds false-alarm opportunities as the number of people grows (1 − (1 − f)^K). No false alarms were seen on 8 multi-person real videos, but that sample is small.

---

## 7. Ethical considerations

- **False accusations are the main harm.** Precision depends on the base rate: at threshold 0.5, half of v1's alarms would be false in a 5%-fake world. Any deployment must choose its threshold from explicit costs and must keep a human in the loop.
- Do not use it to make claims about specific real people without independent verification.
- The DFDC videos feature paid, consenting actors. The data licence is research-only, so the trained weights must not be redistributed.

---

## 8. Recommendations

- Report results at a **stated operating point** and base rate, not only AUC.
- Before any new use: re-validate on data from the target conditions (lighting, resolution, generators, demographics), and recalibrate.
- Treat abstentions and low-light / small-face inputs as "needs human review".
- **Future work:** a cross-dataset evaluation (Celeb-DF, FaceForensics++); identity-labelled splits; video-level calibration on a larger labelled video set; multi-frame / temporal training; a demographic fairness audit.
