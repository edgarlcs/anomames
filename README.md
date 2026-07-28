# anomalib BMAD Chest benchmark

The complete experiment record, corrected tiny-defect evaluation, conclusions, and recommended protocol are in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

This project compares FRE, PatchCore, and Dinomaly on the 1024x1024 RSNA chest X-rays in anomalib's BMAD `Chest` datamodule.

For your own image folders, open [`notebooks/train_my_xrays.ipynb`](notebooks/train_my_xrays.ipynb). It uses recall-first threshold selection.

BMAD Chest provides image labels but no segmentation masks. AUROC, AUPR, and validation-thresholded classification metrics are quantitative; anomaly heatmaps are qualitative. This is a research benchmark, not a medical device.

## Run

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\anomames.exe hardware
.\.venv\Scripts\anomames.exe prepare --profile pilot
.\.venv\Scripts\anomames.exe train --model fre --profile pilot
.\.venv\Scripts\anomames.exe train --model patchcore --profile pilot
.\.venv\Scripts\anomames.exe train --model dinomaly --profile pilot
.\.venv\Scripts\anomames.exe report --profile pilot
```

After reviewing the pilot, run `anomames all --profile full`. Outputs are resumable under `artifacts/<model>/<profile>/`.

AUPR is primary because of class imbalance; always read it with its prevalence baseline. AUROC, precision, recall/sensitivity, specificity, F1, balanced accuracy, confusion counts, ROC/PR curves, score distributions, throughput, training time, and peak VRAM are reported. The threshold is selected on validation data and frozen for test evaluation.

Pixel AUROC, AUPRO, Dice, and IoU are intentionally omitted because BMAD Chest has no segmentation masks.

## Tiny-defect mask study

The methodology, corrected results, conclusions, and local artifact index are documented in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md). Generated artifacts and executed notebooks are intentionally excluded from version control.
