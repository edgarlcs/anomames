# Anomalib anomaly-detection experiments

## Executive summary

This project evaluated FRE, PatchCore, Dinomaly, input resolution, overlapping tiling, PatchCore coreset density, and the value of defect masks.

The main conclusion is that image-level recall is not enough for tiny defects. On KolektorSDD, one tiled PatchCore configuration achieved 100% image recall, image AUPR 0.961, and 26.2 false alarms per 100 good images, but detected only 40.5% of real defect regions at a pixel threshold calibrated to 1% false-positive rate on validation-good pixels. Without masks, this would have looked like the best configuration.

For the intended dataset of roughly 600 good and 50 anomalous images:

- Train only on verified-good images.
- Split by physical item, patient, batch, or acquisition session.
- Optimize for recall while reporting false-alarm cost.
- Annotate all 50 anomalies with tight boxes or coarse polygons if practical.
- Reserve about 20 annotated anomalies for validation and 30 for a frozen final test.
- Use pixel-perfect masks on a representative subset only if rigorous segmentation metrics are required.

## Scope

The work had three phases:

1. Establish reproducible anomalib baselines on 1024x1024 grayscale chest X-rays.
2. Add a reusable notebook for a custom good/anomaly folder dataset and test high-resolution tiling.
3. Use a real tiny-defect dataset with masks to quantify what image labels conceal, followed by an overnight parameter sweep.

This is a research benchmark, not a medical-device validation.

## Environment

| Component | Value |
|---|---|
| OS | Windows 11 |
| Python | 3.12.4 |
| anomalib | 2.5.1 |
| PyTorch | 2.12.1+cu130 |
| torchvision | 0.27.1+cu130 |
| CUDA runtime | 13.0 |
| GPU | NVIDIA GeForce RTX 4080, 16 GB |
| NVIDIA driver | 591.86 |
| Seed | 42 |

The complete snapshot is in `artifacts/hardware.json` (local-only generated file: `artifacts/hardware.json`).

## Experiment 1: BMAD Chest pilot

### Dataset

BMAD Chest contains 26,684 grayscale 1024x1024 images:

| Split | Good | Anomalous | Total |
|---|---:|---:|---:|
| Train | 8,000 | 0 | 8,000 |
| Validation | 70 | 1,420 | 1,490 |
| Test | 781 | 16,413 | 17,194 |

The official test set is approximately 95.5% anomalous. Raw AUPR therefore has an unusually high prevalence baseline and must not be interpreted without the class distribution.

The practical pilot used deterministic balanced subsets:

- 512 good training images;
- 256 balanced validation images;
- 512 balanced test images.

BMAD Chest supplies image labels but no defect masks, so localization heatmaps are qualitative in this phase.

### Models and settings

| Model | Input | Training setting |
|---|---|---|
| FRE | 256x256 | 2 pilot epochs |
| PatchCore | 256x256 | WideResNet50-2, layers 2/3, 10% coreset |
| Dinomaly | 448 input, 392 crop | float16, 200 pilot steps |

### Results

| Model | Recall | Specificity | Precision | AUPR | AUROC | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| FRE | 95.7% | 29.3% | 57.5% | 0.744 | 0.767 | 0.74 GB |
| PatchCore | 99.2% | 9.0% | 52.2% | 0.709 | 0.750 | 6.09 GB |
| Dinomaly | 96.9% | 11.3% | 52.2% | 0.722 | 0.754 | 2.63 GB |

All thresholds were recall-heavy and produced many false positives. Confidence intervals overlapped, so the pilot did not establish a decisive winner. FRE was the most efficient baseline.

Raw results are in `artifacts/comparison.csv` (local-only generated file: `artifacts/comparison.csv`).

## Experiment 2: custom notebook and tiling smoke test

The reusable notebook expects:

```text
MY_DATASET/
├── train/good/
├── test/good/
└── test/anomaly/
```

It trains on good images only, reserves part of the test folders for validation, selects a recall-constrained image threshold, reports confidence intervals, and saves false-negative and false-positive review tables.

The small BMAD example used 64 good training images, 20 candidate good images, 20 candidate anomalies, and a 40% validation split. A tiled PatchCore variant preserved 1024x1024 input and used 256x256 tiles with stride 192. It reduced false alarms but also reduced recall and was much slower. This was not treated as evidence against tiling because BMAD pneumonia labels are not a controlled tiny-defect task.

Notebooks:

- [`train_my_xrays.ipynb`](../notebooks/train_my_xrays.ipynb)
- `train_bmad_example.executed.ipynb` (local-only generated file: `notebooks/train_bmad_example.executed.ipynb`)
- `train_bmad_small_defects.executed.ipynb` (local-only generated file: `notebooks/train_bmad_small_defects.executed.ipynb`)

## Experiment 3: masks versus no masks on tiny defects

### Dataset

KolektorSDD was selected because anomalib supports it natively and its scale resembles the intended dataset:

- 399 real controlled-industrial images;
- 347 good and 52 defective images;
- a paired mask for every image;
- source dimensions approximately 500x1240-1285;
- anomalous area 0.123%-1.009%, median 0.534%.

The fixed split was:

| Split | Good | Anomalous |
|---|---:|---:|
| Train | 277 | 0 |
| Validation | 28 | 20 |
| Test | 42 | 32 |

Training remained unsupervised: masks were never given to FRE or PatchCore. Masks were used only for evaluation and a separate mask-assisted threshold diagnostic.

### Preliminary metric correction

An initial analysis applied an anomalib image-score threshold directly to pixel anomaly maps. This is invalid because postprocessed image scores and map values are not guaranteed to have an interchangeable scale.

These columns in `artifacts/kolektor_overnight/comparison.csv` (local-only generated file: `artifacts/kolektor_overnight/comparison.csv`) must not be used:

- `region_recall_at_image_threshold`;
- `regions_missed_at_image_threshold`;
- `normal_pixel_fpr_at_image_threshold`.

Threshold-independent `pixel_aupr` and `aupro_05` remain valid.

The corrected no-mask localization procedure is:

1. Generate validation anomaly maps.
2. Use only validation-good pixels.
3. Select map thresholds at fixed pixel FPR targets: 0.1%, 1%, and 5%.
4. Freeze each threshold.
5. Reveal test masks and compute real defect-region recall.

No anomaly mask is needed to calibrate the corrected operating point.

### Overnight sweep

Fourteen configurations completed successfully. The sweep covered:

- FRE at 256x256;
- PatchCore at 256x256 and 512x512;
- native approximately 1280x512 PatchCore;
- tile sizes 128, 256, and 384;
- strides 96, 128, 192, and 288;
- native/tiled coreset ratios from 0.005% through 0.5%.

Increasing coreset density was not monotonically beneficial. Some dense tiled models took 67-165 minutes to fit and localized worse than sparse variants.

The executed sweep is `kolektor_overnight_resume.executed.ipynb` (local-only generated file: `notebooks/kolektor_overnight_resume.executed.ipynb`).

### Corrected representative results

These thresholds were calibrated only from validation-good pixels:

| Model | Image recall | Image FP/100 good | Region recall @0.1% | Region recall @1% | Region recall @5% | AUPRO@5% |
|---|---:|---:|---:|---:|---:|---:|
| Native PatchCore, 0.01% coreset | 90.6% | 40.5 | 81.1% | 89.2% | 91.9% | 0.671 |
| Tile 256/stride 128, 0.05% | 87.5% | 21.4 | 81.1% | 89.2% | 91.9% | 0.669 |
| Tile 128/stride 96, 0.01% | 96.9% | 45.2 | 81.1% | 89.2% | 89.2% | 0.557 |
| PatchCore 512, 0.1% | 100.0% | 71.4 | 59.5% | 83.8% | 89.2% | 0.490 |
| PatchCore 256, 10% | 100.0% | 66.7 | 70.3% | 78.4% | 83.8% | 0.498 |
| Tile 256/stride 192, 0.1% | 100.0% | 26.2 | 13.5% | 40.5% | 73.0% | 0.072 |

The last configuration demonstrates the value of annotation. Its image-only metrics looked strongest: 100% recall, image AUPR 0.961, and fewer image false alarms than 256/512 PatchCore. Masks revealed that it missed 22 of 37 defect regions at the 1% pixel-FPR operating point.

Corrected results:

- `fixed_fpr_metrics.csv` (local-only generated file: `artifacts/kolektor_overnight/fixed_fpr/fixed_fpr_metrics.csv`)
- `ranked_representative_models.csv` (local-only generated file: `artifacts/kolektor_overnight/fixed_fpr/ranked_representative_models.csv`)
- `kolektor_fixed_fpr_recheck.executed.ipynb` (local-only generated file: `notebooks/kolektor_fixed_fpr_recheck.executed.ipynb`)

## Conclusions

### What worked

- PatchCore is a strong first model for small localized defects.
- Preserving resolution improved localization compared with 256x256.
- Native PatchCore and 256/128 tiling had the best threshold-independent localization results.
- Smaller overlapping tiles could preserve image recall, though with more false alarms.
- Validation-good pixel quantiles provide defensible mask-free localization thresholds.

### What did not work reliably

- Ranking models using image AUROC/AUPR alone.
- Assuming a correctly rejected image means the defect was found.
- Applying an image threshold directly to a pixel map.
- Assuming larger PatchCore coresets improve results.
- Treating a short Dinomaly smoke test as a fully optimized comparison.
- Using BMAD pneumonia labels as evidence about tiny localized defects.

### Recommended starting configurations

For 1024x1024 grayscale images:

1. PatchCore at 512x512 as a simple high-recall baseline.
2. Native-resolution PatchCore with a very small coreset ratio.
3. PatchCore with 256 tiles and stride 128.
4. PatchCore with 128 tiles and stride 96 if defects remain only a few pixels wide.
5. FRE as a fast efficiency baseline.
6. Dinomaly only after allocating enough steps for a fair comparison and confirming crops do not remove border defects.

Do not copy a coreset percentage blindly between resolutions. Record the actual number of retained embeddings, runtime, and peak memory.

## Recommended protocol for the intended dataset

### Data split

```text
Train:       about 500 good images
Validation:  about 50 good + 20 anomalies
Final test:  about 50 good + 30 anomalies
```

Split by item, patient, batch, or session. Keep near-duplicates together.

### Annotation

With only 50 anomalies, annotate all of them with a tight box or coarse polygon if possible. This is sufficient for defect-hit recall, completely missed-defect counts, recall by defect size/type, and wrong-location heatmap detection.

Pixel-perfect masks are optional. Create them for approximately 15-25 representative anomalies if pixel AUPR, AUPRO, Dice, or boundary quality is needed.

### Model selection order

1. Minimize image false negatives.
2. Maximize defect-region recall at a fixed validation-good pixel FPR.
3. Compare false alarms per 100 good images.
4. Use AUPRO@0.05 and pixel AUPR as supporting localization metrics.
5. Prefer the cheaper model within the same performance tier.
6. Review every false negative and a sample of correct rejects to confirm the heatmap overlaps the true defect.

### Reproducibility checklist

Save:

- exact image manifests and grouping keys;
- random seed;
- software and CUDA versions;
- backbone and pretrained weight version;
- input size, crop, tile size, and stride;
- coreset ratio and actual memory-bank size;
- epochs or steps and numerical precision;
- frozen image and pixel thresholds;
- per-image scores and image paths;
- checkpoints, heatmaps, masks/boxes, and false-negative review notes.

## Artifact index

| Artifact | Purpose |
|---|---|
| `artifacts/report.html` (local-only generated file: `artifacts/report.html`) | BMAD pilot report |
| `artifacts/plots/roc_pr_curves.png` (local-only generated file: `artifacts/plots/roc_pr_curves.png`) | BMAD ROC/PR comparison |
| `mask_value_comparison.png` (local-only generated file: `artifacts/kolektor_mask_study/mask_value_comparison.png`) | Initial image-versus-mask comparison |
| `overnight_comparison.png` (local-only generated file: `artifacts/kolektor_overnight/overnight_comparison.png`) | Overnight parameter sweep |
| `best_localization_examples.png` (local-only generated file: `artifacts/kolektor_overnight/best_localization_examples.png`) | Mask and heatmap examples |
| `metric-validity warning` (local-only generated file: `artifacts/kolektor_overnight/README.md`) | Columns superseded by fixed-FPR analysis |
