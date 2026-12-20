# PMRT-AutonomicSleep

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-blue" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.x-red" alt="PyTorch">
  <img src="https://img.shields.io/badge/License-MIT-green" alt="License">
  <a href="https://doi.org/10.5281/zenodo.XXXXXXX"><img src="https://img.shields.io/badge/DOI-Zenodo-blue" alt="DOI"></a>
</p>

Code, trained weights and result tables for the journal paper

> **PMRT: Multitask Estimation of Heart Rate, Sleep Stage and a Relative Stress Index During Sleep from Central EEG and Chin EMG, Without ECG at the Input**
> Sarvin Chitsaz, Zahra Mahmudi, Majid Sepahvand.

PMRT is one multi-task network. It reads 5-s windows of central EEG and chin EMG and predicts heart rate (HR), ln RMSSD, sleep stage and sleep-disorder type. ECG is used only to build the training labels and is never a model input. The stress index is relative to each recording and is derived from the ECG, so it is not a direct measure of stress.

This repository extends the conference version, [PMRT-SleepStress](https://github.com/SarvinChitsaz/PMRT-SleepStress), with three-seed results, rival methods trained under the same recipe, a Fusion/FPN ablation and the released weights.

<p align="center">
  <img src="assets/pipeline.png" alt="PMRT pipeline" width="900">
</p>

---

## Data and labels

[CAP Sleep Database](https://physionet.org/content/capslpdb/1.0.0/) (PhysioNet, Open Data Commons Attribution License v1.0): 103 subjects, 483,170 windows of 5 s at 125 Hz. Download and preprocessing steps are in [`data/README.md`](data/README.md).

| Label | How it is built |
|---|---|
| HR | RR intervals of the 5-s window from ECG (at least 3 beats) |
| ln RMSSD | RR intervals of the surrounding 60 s |
| Stress index | `SI = z(HR) - z(RMSSD)`, z-scored inside each record (population SD, ddof = 0); elevated if `SI > 1` (24.2% of windows) |
| Sleep stage | N1, N2, N3, REM from the expert hypnogram |
| Disorder | Healthy, NFLE, RBD, PLM, Insomnia, Narcolepsy |

Equal weights and the threshold 1 in the stress index are choices of this work, not taken from a source.

---

## Method

1. Two Phy-SE-ResNet branches, one for EEG and one for chin EMG.
2. Cross-modal fusion blocks at stages 2 to 4, then a parameter-free top-down feature pyramid.
3. A Transformer over 12 consecutive windows (60 s) gives a context vector for each window.
4. For each task, three MLP heads (one per pyramid level) combined by a softmax-weighted sum.

9.96 M parameters. Training: AdamW (lr 5e-4, weight decay 0.05), OneCycle, EMA 0.999, augmentation, subject-balanced sampling, at most 60 epochs, patience 12. Two checkpoints per fold: best validation stress score and best subject-level disorder loss.

---

## Results

CAP Sleep Database, 5-fold subject-wise cross-validation, test folds pooled. Seeds 42, 142, 242.

| Metric | PMRT, 3 seeds (mean ± SD) | Seed 42 |
|---|---|---|
| HR MAE (bpm) | 4.330 ± 0.052 | 4.300 |
| Stress AUC | 0.727 ± 0.006 | 0.719 |
| Stage accuracy | 0.727 ± 0.024 | 0.749 |
| Stage kappa | 0.597 ± 0.032 | 0.626 |
| Disorder balanced accuracy | 0.380 ± 0.004 | 0.378 |
| Healthy vs disorder AUC | 0.797 ± 0.016 | 0.815 |

Seed 42 is the best of the three seeds. A predictor that outputs the training median has an HR MAE of 7.72 bpm. RMSSD is not estimated better than a median predictor (seed 42: MAE 28.12 ms against 27.26 ms), so the stress index mostly reflects HR.

**External data (CinC 2018, 100 subjects, ensemble of the five CAP fold models, no retraining):** HR MAE 4.264 bpm, stress AUC 0.740, stage kappa 0.534 ([`results/external_validation_cinc2018.csv`](results/external_validation_cinc2018.csv)).

### Comparison with other methods

Same subjects, folds and metric code ([`results/comparison_same_protocol.csv`](results/comparison_same_protocol.csv)). All other methods are our adapted re-implementations for 5-s windows, central EEG and chin EMG, with HR and RMSSD heads added. "PMRT recipe" is the training recipe above; "own" is the method's own simple recipe.

| Method | Recipe | Seeds | HR MAE | Stress AUC | Stage acc | Kappa | Disorder | HvD AUC |
|---|---|---|---|---|---|---|---|---|
| **PMRT (mean of 3 seeds)** | PMRT | 3 | **4.330** | **0.727** | 0.727 | 0.597 | 0.380 | 0.797 |
| TinySleepNet | PMRT | 3 | 4.945 | 0.699 | 0.731 | 0.609 | 0.331 | 0.762 |
| Cheng-style VGG16 | PMRT | 1 | 4.931 | 0.687 | 0.672 | 0.518 | 0.401 | 0.810 |
| Cheng-style VGG16 | own | 1 | 5.012 | 0.691 | 0.672 | 0.481 | 0.350 | 0.812 |
| AttnSleep (EEG + EMG) | PMRT | 1 | 5.538 | 0.670 | 0.676 | 0.532 | 0.404 | 0.764 |
| EEGNet | PMRT | 1 | 7.461 | 0.576 | 0.597 | 0.403 | 0.334 | 0.697 |
| Sharma-style (EEG) | own | 1 | 7.592 | 0.579 | 0.624 | 0.423 | 0.264 | 0.702 |
| Band power + Random Forest | own | 1 | 7.747 | 0.575 | 0.672 | 0.495 | 0.286 | 0.732 |
| Sharma-style (EMG only) | own | 1 | 7.894 | 0.532 | 0.447 | 0.121 | 0.200 | 0.809 |

PMRT has the lowest HR error and the highest stress AUC. Sleep staging is on par with TinySleepNet. For disorder and healthy-vs-disorder the other methods are equal or higher, and the differences are not significant (subject bootstrap intervals include 0). Paired per-subject Wilcoxon tests of PMRT (seed 42) against AttnSleep and against Cheng-style VGG16 are in [`results/paired_tests_recomputed.csv`](results/paired_tests_recomputed.csv) and the paper; they are not corrected for multiple comparisons. The bootstrap intervals resample subjects and do not include training variance.

Sharma et al. (2022) uses EOG and EMG with epoch-wise 10-fold validation at 512 and 128 Hz. Our version uses the EMG only, with subject-wise folds. Only TinySleepNet was compared with its original paper in detail.

### Fusion and feature pyramid ablation (3 seeds)

Per-run values: [`results/ablation_fusion_fpn_3seeds_per_run.csv`](results/ablation_fusion_fpn_3seeds_per_run.csv).

| Variant | HR MAE | Stress AUC | Stage acc | Kappa | Disorder | HvD AUC |
|---|---|---|---|---|---|---|
| Full | 4.330 | 0.727 | 0.727 | 0.597 | 0.380 | 0.797 |
| Without fusion | 4.470 | 0.696 | 0.712 | 0.583 | 0.419 | 0.784 |
| Without FPN | 4.496 | 0.699 | 0.709 | 0.573 | 0.428 | 0.780 |
| Without both | 4.617 | 0.675 | 0.679 | 0.537 | 0.468 | 0.750 |

---

## Project structure

```
PMRT-AutonomicSleep/
├── main.py                  # build-cache, train
├── configs/config.py        # constants and hyper-parameters
├── data/                    # cache, folds, batch iterators, augmentation
├── models/                  # Phy-SE-ResNet, fusion, PMRT; checkpoints/ holds the weights
├── src/                     # losses, training loop, evaluation, EMA
├── baselines/               # other methods on the same protocol
├── evaluation/              # per-subject metrics and paired tests
├── tests/smoke_test.py      # end-to-end check on synthetic data
├── notebooks/               # experiments of the conference version
├── tables/                  # result tables of the final model (seed 42)
├── results/                 # three-seed results, comparison, ablation, external validation
└── assets/                  # figures
```

---

## Quick start

```bash
pip install -r requirements.txt

# check the installation without the dataset (synthetic data, CPU, about a minute)
python tests/smoke_test.py

# 1. preprocessing: run notebooks/cap_download.ipynb and notebooks/cap_preprocessing.ipynb
# 2. merge into x.npy + index.csv
python main.py build-cache --npz-dir /path/cap_processed --cache-dir /path/cap_dataset_cache

# 3. 5-fold subject-wise training (resumable; a GPU is strongly recommended)
python main.py train --cache-dir /path/cap_dataset_cache --run-dir runs/pmrt_seed42 --seed 42
```

### Recompute the metrics

`train` writes `runs/.../fold{k}/test_pred.csv`. The predictions of the paper runs are not part of this repository. To recompute the metrics of a run, copy its five `test_pred.csv` files to `results/final_model_v3/fold0` ... `fold4` and run

```bash
python evaluation/per_subject_metrics.py final_model_v3
```

This writes per-subject and per-fold tables to `results/per_subject_metrics/` and `results/per_fold_metrics/` and updates `results/pooled_metrics_recomputed.csv`. `python evaluation/paired_tests.py` then compares runs subject by subject with a paired Wilcoxon test; it needs the per-subject tables of every run it names (see the script). The tables in [`results/`](results/) are the reference values for the numbers in this README.

### Trained weights

The weights of the final model (seed 42, five folds, two checkpoints per fold) are in [`models/checkpoints/`](models/checkpoints/); see the README there for the file layout.

```python
import torch
from models.model import PMRTTemporal

ck = torch.load("models/checkpoints/seed42/fold0/best_stress.pt", map_location="cpu")
model = PMRTTemporal(L=12, stage_head=True)
model.load_state_dict(ck["model"])
model.eval()

x = torch.randn(12, 2, 625)                 # 12 windows of 5 s at 125 Hz: channel 0 = EEG, channel 1 = chin EMG
mask = torch.ones(1, 12, dtype=torch.bool)  # (batch, 12); True marks a real window
with torch.no_grad():
    out = model(x, mask)                    # dict: hr (12,), rmssd (12,), dis (12, 6), stg (12, 4)
```

`dis` and `stg` are logits. `hr` is a z-score and `rmssd` is a z-score of ln RMSSD, using the mean and SD of the training subjects of that fold. These statistics are not stored in the checkpoint; `Targets.decode` in [`src/losses.py`](src/losses.py) converts the outputs to bpm and ms once the cache of the data is built. `best_stress.pt` is the checkpoint for HR, RMSSD and stage, `best_dis.pt` for the disorder head.

---

## Limitations

- The stress index is relative to each recording and derived from the ECG, so it is not a direct measure of stress. RMSSD is estimated poorly (r = 0.21 for seed 42), so the index mostly reflects HR.
- Possible ECG leakage into the chin EMG channel was not tested, so the claim is "without ECG at the input".
- The other methods are our adapted re-implementations. PMRT and TinySleepNet have three seeds, the rest one. Seed 42, whose weights and tables are shown, is the best PMRT seed.
- Some disorder classes have few subjects (Narcolepsy 5, Insomnia 9, PLM 10).

---

## Citation

If you use this code, please cite the paper (see [`CITATION.cff`](CITATION.cff)) and the archived release on Zenodo.

```bibtex
@unpublished{chitsaz2026pmrt,
  author = {Chitsaz, Sarvin and Mahmudi, Zahra and Sepahvand, Majid},
  title  = {{PMRT}: Multitask Estimation of Heart Rate, Sleep Stage and a Relative Stress Index During Sleep from Central {EEG} and Chin {EMG}, Without {ECG} at the Input},
  note   = {Manuscript in preparation},
  year   = {2026}
}
```

## Code availability

GitHub: https://github.com/SarvinChitsaz/PMRT-AutonomicSleep. Archived version: https://doi.org/10.5281/zenodo.XXXXXXX.

## License

MIT. The CAP Sleep Database and the CinC 2018 database keep their own licenses.
