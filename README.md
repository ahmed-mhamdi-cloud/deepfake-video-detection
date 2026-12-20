# Deepfake Video Detection

A face-based deepfake video detector trained on DFDC. The headline in-distribution AUC is 0.99, but most of this project is about measuring where that number holds and where it does not. That covers face familiarity, recording conditions, thresholds under realistic base rates, and cross-dataset generalization.

> **Status:** work in progress. Code, figures and the final cross-dataset results will be added as the remaining experiments finish. Model weights and data are not distributed (see [Data and licensing](#data-and-licensing)).

## Pipeline

```mermaid
flowchart LR
    A[Video] --> B[16 frames<br/>evenly spaced]
    B --> C[MTCNN face detection<br/>½-res → full-res → CLAHE]
    C --> D[Per-person tracking]
    D --> E[224×224 crops]
    E --> F[EfficientNet-B3/B4<br/>ensemble]
    F --> G[Person score:<br/>mean logit over frames]
    G --> H[Video score:<br/>max over persons]
    H --> I[Temperature scaling<br/>+ cost-based threshold]
    C -. no stable face .-> J[Abstain]
```

- **Models:** EfficientNet-B3 and B4 (ImageNet-pretrained, timm), 3 seeds each. The logits are averaged.
- **Training:**
  - class-weighted BCE
  - weight decay 1e-4
  - cosine schedule with warm-up, peak LR 8e-4
  - 10 epochs, mixed precision
  - augmentation: colour, compression/downscale/blur, noise, cutout
- **Inference:**
  - float32 with a non-finite guard (one model produced NaNs under heavy corruption in fp16)
  - explicit abstention when no stable face is found

## Results so far

### In-distribution (DFDC, split by source video)

| | Value |
|---|---|
| Frame-level test AUC (4,834 images, 2,489 source groups) | **0.991** [0.989, 0.993] |
| Calibration (ECE, before → after temperature scaling) | 0.023 → 0.013 |
| Threshold 0.5: recall / false-positive rate | 0.965 / 4.8% |
| Cost-based threshold (5% prevalence, FP cost 5× FN): recall / FPR | 0.745 / 0.04% (95% CI ≤ 0.23%) |
| Video-level test AUC (79 held-out videos) | 0.983 [0.956, 1.000] |

The intervals are group bootstrap (by source video) for AUC, and Clopper–Pearson for rates. The test set was evaluated once, after the system had been frozen and the evaluation code dry-run on validation data.

At a 5% fake prevalence, the 0.5 threshold gives a precision of about 0.51, so half the alarms are false. The cost-based threshold brings precision to about 0.99. The operating point matters more than the AUC for any practical use.

### What the headline number hides

**1. Face familiarity.** 96.6% of test faces have a near-duplicate-looking face in the training set (FaceNet embedding similarity ≥ 0.7), because DFDC actors appear in many source videos. The real-face false-positive rate rises steadily as faces become less familiar:

| Similarity to nearest training face | ≥ 0.90 | 0.85–0.90 | 0.80–0.85 | 0.70–0.80 | < 0.70 |
|---|---|---|---|---|---|
| False-positive rate (real faces) | 1.3% | 4.7% | 7.8% | 14.4% | 36.1% |

Retraining the same recipe on a **familiarity-reduced split**, with test identities clustered and near-duplicates buffered out of training, gives:

| | Value |
|---|---|
| Test AUC | **0.923** [0.909, 0.934] |
| Excluding one large look-alike cluster (37% of the test set) | 0.947 [0.939, 0.954] |
| FPR across familiarity bins | flat (3.6–7.6%) |
| At 5% validation FPR | recall 0.69 |

AUC ≈ 0.92–0.95 is the more realistic estimate for faces the model has not effectively seen.

**2. Recording conditions.** In a controlled test, darkening real faces and shrinking them to about 55 px raised the share of real faces called fake from 1.7% to 25%. Both effects add up in logit space. The worst-case robustness over a 16-condition corruption benchmark is 0.94–0.96 AUC.

**3. Dataset selection bias.** All face-detection failures in the final video test came from source videos absent from the face-crop dataset used for training. Those are disproportionately dark scenes and multi-person videos (47% multi-person, vs 15–25% elsewhere). A three-stage detector cascade raised detection coverage from 97.0% to 98.2% on 400 unlabelled videos, with no videos lost.

**4. Negative results kept on record:**

| Experiment | Outcome |
|---|---|
| Low-light / tiny-face augmentation (p = 0.3) | −0.027 test AUC [−0.034, −0.021]. Rejected under a pre-declared non-regression rule |
| Multi-frame training on third-party, heavily compressed face videos (equal compute) | −0.009 / −0.012 on original-quality validation crops, but +0.018 video AUC on the compressed domain. The gain is domain-specific, not general |

## Evaluation protocol

- Splits are grouped by source video. A real video and all fakes derived from it never cross splits.
- Decisions are made on validation data only, with decision rules written down before each experiment.
- Test sets are opened once, with the system frozen in a manifest (models, crop rule, tracking, temperature, thresholds).
- Every reported rate comes with an interval. Results are also reported by slice: familiarity, number of people, lighting, look-alike cluster.

## In progress

- [ ] Multi-frame training data extracted from original-quality DFDC videos with the same pipeline (to remove the compression mismatch)
- [ ] Temporal model: a small transformer over per-frame features
- [ ] Video-level calibration and tracking improvements, validated on ~2,900 validation videos
- [ ] Grad-CAM evaluated against manipulation masks (fake vs. source frame differences)
- [ ] End-to-end test on ~4,900 held-out raw videos (594 real)
- [ ] Cross-dataset evaluation (test only, no training): Celeb-DF v2, FaceForensics++ (per manipulation method), Deepfake-Eval-2024
- [ ] Code release, demo, report

## Documentation

- [Model card](MODEL_CARD.md): intended use, results, limitations, ethical considerations
- [Data card](DATA_CARD.md): sources, splits, known biases

## Data and licensing

DFDC is released by Meta for research use only. This repository does **not** contain videos, frames, face crops or trained weights. The same applies to any cross-dataset benchmark: only aggregate metrics are reported, as required by each dataset's terms.

## References

- B. Dolhansky et al., *The DeepFake Detection Challenge (DFDC) Dataset*, arXiv:2006.07397, 2020.
- Y. Li, X. Yang, P. Sun, H. Qi, S. Lyu, *Celeb-DF: A Large-scale Challenging Dataset for DeepFake Forensics*, CVPR 2020.
- A. Rössler et al., *FaceForensics++: Learning to Detect Manipulated Facial Images*, ICCV 2019.
- N. A. Chandra et al., *Deepfake-Eval-2024: A Multi-Modal In-the-Wild Benchmark of Deepfakes Circulated in 2024*, arXiv:2503.02857, 2025.
- M. Tan, Q. Le, *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*, ICML 2019.
- M. Mitchell et al., *Model Cards for Model Reporting*, FAT* 2019.

## Author

Ahmed Mhamdi, École Polytechnique de Tunisie
