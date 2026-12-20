# Data Card: DFDC face crops and sample videos, as used in this project

**Author:** Ahmed Mhamdi · **Date:** December 2026

## 1. Sources
| Source | What | Use in this project |
|---|---|---|
| Kaggle `dagnelies/deepfake-faces` | 95,634 face crops from DFDC videos (**one crop per video**). Columns: videoname, original_width, original_height, label, original, path | Training, validation, frame-level testing |
| Kaggle competition *Deepfake Detection Challenge*, `train_sample_videos` | 400 labelled videos (323 fake / 77 real) with `metadata.json` (label, original) | Video-level development and final test |
| Same competition, `test_videos` | 400 **unlabelled** videos | Face-detection coverage only (no labels used) |

**Licence:** DFDC data is for **research use only**. The data and the derived model weights are kept private.

**People:** DFDC videos show paid actors who consented to recording. Each actor appears in many videos. Demographic attributes are **not** available in our metadata.

## 2. Splits

### v1 split: grouped by source video
A real video and all fakes made from it (one "source group") always stay in the same split.

| Split | Images | Fake / real |
|---|---|---|
| train_full | 66,778 | 55,350 / 11,428 (82.9% fake → class-weighted loss) |
| val | 4,896 | 2,448 / 2,448 (balanced) |
| test | 4,834 | 2,417 / 2,417 (balanced; 2,489 groups) |

**Known issue:** 96.6% of test faces have a very similar face (cosine ≥ 0.7, FaceNet-VGGFace2 embeddings) in training, because actors repeat across source videos. Results on this split measure performance on **familiar-looking** faces.

### v3 split: familiarity-reduced (buffered)
1. Each source group gets the identity vector of its real face (FaceNet-VGGFace2, normalised mean).
2. Groups are linked if cosine ≥ τ, and connected components form "identity clusters".
   - Pre-declared rule: the smallest τ with largest cluster < 2% of groups. It fell back to **τ = 0.80** (largest 5.4%) because of chaining.
3. Whole clusters are assigned at random (seed 42): 10% of images to test, 10% to val, the rest to train.
4. **Buffer:** training groups with cosine ≥ **0.70** to any val/test group are removed.
   - Pre-declared rule: the strictest buffer keeping ≥ 70% of training images. It kept 78.8%.

| Split | Images | Fake / real |
|---|---|---|
| train_id | 48,088 | 37,451 / 10,637 |
| val_id | 7,657 | 78.3% fake |
| test_id | 7,803 | 6,355 / 1,448 (1,520 groups) |

**Achieved separation** (median nearest-training similarity of test faces): 0.875 (v1) → 0.753 (clusters only) → **0.729** (buffered). Share ≥ 0.7: 96.6% → 78.6% → **66.1%**.

**Limitation:** this is **not** a guaranteed identity-disjoint split. On these compressed, tightly cropped faces, different people often score ≥ 0.7. **One look-alike cluster makes up 37% of test_id**; results are reported with and without it.

### Video sets (from the 400 labelled sample videos, by source group)
| Set | Videos | Fake / real | Use |
|---|---|---|---|
| train-group | 276 | 220 / 56 | never used for evaluation; controlled stress tests only |
| dev | 45 | 39 / 6 | pipeline design (crop rule, aggregation, tracking) |
| final | 79 | 64 / 15 | locked; opened once (v1 official test) |

Of the 79 final videos: 53 come from test-split groups, and 26 from groups present in **no** split ("new" videos, absent from the face-crop dataset).

## 3. Known biases and caveats
- **Selection bias:** videos whose faces the dataset author could not extract appear to be missing from the crop dataset. All 9 face-detection failures in the final test were such "new" videos (one dark scene). Crop-based benchmarks are optimistic for difficult recording conditions.
- **Repeated actors:** see the splits above.
- **Generators:** DFDC (2019–2020) manipulation methods only.
- **Recording conditions:** mostly indoor, frontal, single person. Multi-person scenes are rarer in development data (3/45) than in the final set (20/79).
- **One frame per video** in the crop dataset: no temporal information for training.
- **Demographics:** unknown, so fairness cannot be audited with this data.

## 4. Data handling notes
- Rebuilt files must be checked against known counts. A first rebuild using the wrong training file would have leaked 14 training-source videos into the final test, and the count check caught it.
- Files exist only after they are published to the project dataset. Two files were lost when a session ended before publishing; they were recomputed deterministically with identical results.
