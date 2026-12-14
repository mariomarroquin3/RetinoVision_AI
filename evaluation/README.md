# External validation

The checkpoint was trained and tuned on EyePACS only (QWK 0.7806 on one validation fold). To see how it behaves
on images it never saw, we scored two public datasets from other sources, **without re-tuning anything**: the
thresholds stored in the checkpoint are used as they are.

| Dataset | Images | Notes |
|---|---|---|
| [IDRiD](https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid) (grading set) | 455 | Indian clinic, expert-graded, natural class mix |
| [APTOS 2019](https://www.kaggle.com/c/aptos2019-blindness-detection) (train set) | 500 | Aravind Eye Hospital; **balanced sample**, 100 images per grade |

Single forward pass, same preprocessing as the app. 95 % confidence intervals are bootstrap (1000 resamples).
"Referable" = grade ≥ 2 (moderate or worse).

## Results

| Dataset | QWK (95 % CI) | Referable sensitivity | Referable specificity | Referable AUC | Within ±1 grade |
|---|---|---|---|---|---|
| IDRiD | **0.862** (0.833–0.886) | 0.928 | 0.914 | 0.982 | 0.956 |
| APTOS 2019 (balanced) | **0.803** (0.765–0.834) | 0.977 | 0.625 | 0.934 | 0.906 |

- On APTOS the 0.625 specificity is a consequence of the balanced sample (half of it is grades 1–4 while
  the real population is mostly grade 0). Re-weighting the per-grade results to APTOS' natural class
  frequencies gives about **0.953 sensitivity / 0.872 specificity**.
- 4-view test-time augmentation (flips) changes little (IDRiD QWK 0.871, APTOS 0.800) and is **not** used by the app.
- Loading the same weights into the plain `efficientnet_b3` architecture is worse on IDRiD
  (QWK 0.769, referable sensitivity 0.783) and about equal on APTOS (QWK 0.778). Intervals overlap on APTOS;
  the app keeps `tf_efficientnet_b3.ns_jft_in1k`.

### Per-grade recall (single pass)

| Grade | IDRiD | APTOS |
|---|---|---|
| 0 No DR | 0.92 | 1.00 |
| 1 Mild | **0.18** | **0.18** |
| 2 Moderate | **0.39** | **0.20** |
| 3 Severe | 0.81 | 0.63 |
| 4 Proliferative | 0.39 | 0.52 |

### What this shows

- The model separates *referable* from *non-referable* eyes well on both external sets (AUC 0.93–0.98).
- It is **not reliable for the intermediate grades**. Mild and moderate cases are most often pushed up to
  moderate or severe (e.g. APTOS: 75 of 100 mild images predicted as grade 2–4; IDRiD: 73 of 156 moderate images
  predicted as severe). The app therefore tends to **over-estimate severity**: more unnecessary referrals than missed
  cases, which is the safer error for screening, but the exact stage should not be trusted.
- Results come from one run of one checkpoint. Labels in both datasets contain some noise, the APTOS sample
  is balanced (QWK is not comparable with a natural-prevalence QWK), and neither set is a prospective
  clinical study. This is **not** a clinical validation.

## Reproduce

The images are not included (they have their own licenses; download them from the links above). The per-image
scores that the numbers come from are in [`results/`](results/).

```bash
# recompute the metrics from the stored scores
python evaluation/summarize.py

# or re-score from scratch (needs the images and a CSV with columns id_code,diagnosis)
python evaluation/score.py --labels idrid_labels.csv --images path/to/images --ext .jpg --out evaluation/results/idrid_scores.json
```
