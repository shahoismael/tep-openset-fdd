# tep-openset-fdd

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25162704.svg)](https://doi.org/10.5281/zenodo.25162704)
[![Release](https://img.shields.io/github/v/release/shahoismael/tep-openset-fdd)](https://github.com/shahoismael/tep-openset-fdd/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![Dataset: TEP](https://img.shields.io/badge/Dataset-TEP%20(Harvard%20Dataverse)-0072B2.svg)](https://doi.org/10.7910/DVN/6C3JR1)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--6403--7748-A6CE39.svg)](https://orcid.org/0000-0002-6403-7748)

Code and results for a 1-D CNN fault-diagnosis study on the extended Tennessee Eastman Process (TEP) dataset. The model is compact (37k parameters). The repository covers:

- fault classification on 18 known classes (17 faults and normal operation);
- fault detection with a threshold set on validation normal data (false-alarm control);
- rejection of unknown faults 16, 17 and 18 (held out from training) with MSP, entropy, energy, conformal, Mahalanobis and k-NN scores;
- streaming (stride-1) detection delay and EWMA / k-of-n / CUSUM alarm rules;
- probability calibration, conformal coverage and simulated sensor drift;
- recent baselines (ResNet1D, InceptionTime) and classic baselines;
- a PRONTO multiphase-flow case study with a leakage check.

Main results use five seeds: 42, 7, 123, 2024 and 2025. The window-length and PRONTO leave-one-test-day-out tests use three.

## Layout

```
src/                       pipeline (step01 ... step23), config.py, tep_loader.py
r0_envcheck.py             environment and data check
r1_reanalysis.py           re-analysis of the saved arrays (open-set by negative set, delay)
r2_rerun.py                main resumable runner: groups main, ablation, baselines, imbalance, window, window_aligned
r3_pronto_leakage.py       PRONTO: published split, clean purged split, leave-one-test-day-out
r4_w50_check.py            processed W=50 arrays vs fresh rebuild (byte-identical check)
r5_stream_check.py         stride-1 streaming evaluation and chance-level (null) delay
r6_fixes.py                validation checkpoint selection (final model), group "fixes"
r7_recent_baselines.py     ResNet1D and InceptionTime, group "baselines2"
r8_stream_ewma_cusum.py    alarm rules calibrated on fault-free training runs 101-150
r9_make_figures.py         Figures 1-5
r10_conformal_coverage.py  coverage of split-conformal prediction sets
r11_streaming_figure.py    Figure S3 (alarm rules)
r12_perclass_confusion.py  Table S4 and Figure S4 (per-class results, confusion matrix)
r13_schematics.py          Figures S1 and S2 (conceptual schematics)
results_original/          results of src/ pipeline
results_R1/ results_R2/ results_R3/   results of r1, r2/r5-r12 and r3 (summary CSV + per-unit JSON;
                           saved outputs of the final model as .npz)
figures/                   figures (PNG 300 dpi and PDF)
data/                      datasets go here (not tracked, see data/README.md)
```

## Setup

Python 3.11, CPU only.

```
pip install -r requirements.txt
```

Download the datasets as described in `data/README.md`, then build the windows:

```
python src/step02_preprocess_tep.py
```

## Run order

Every training runner is resumable. After a power cut or interruption, run the same command again and it continues from the last finished unit or epoch.

```
python r0_envcheck.py
python r1_reanalysis.py
python r2_rerun.py
python r6_fixes.py
python r7_recent_baselines.py
python r2_rerun.py --aggregate
python r3_pronto_leakage.py
python r4_w50_check.py
python r5_stream_check.py
python r8_stream_ewma_cusum.py
python r9_make_figures.py
python r10_conformal_coverage.py
python r11_streaming_figure.py
python r12_perclass_confusion.py
python r13_schematics.py
```

Scripts r9 to r13 use saved results and do no training. The main summary is `results_R2/summary_all.csv`. Paired tests are in `results_R2/summary_paired_tests.csv`.

## Protocol (TEP)

- **Runs:** training runs 1-100 and test runs 1-50, from the dataset's own training and testing files.
- **Fault onset:** sample 20 in training runs and 160 in test runs.
- **Windows:** W = 50 with stride 25, 52 variables.
- **Phase-aligned windows** (window-length study): window starts are multiples of 10, which removes the analyser sample-and-hold artefact.
- **Detection threshold:** 95th percentile of validation normal scores.

## Citation

If you use this code, please cite:

Hassen, S. I. (2026). *Fault Diagnosis for the Tennessee Eastman Process: False-Alarm-Controlled Detection and Rejection of Unknown Faults (Code and Results)*. Zenodo. https://doi.org/10.5281/zenodo.25162704

This DOI always opens the latest version.

## Author

Shaho Ismael Hassen, Salahaddin University-Erbil, Erbil, Iraq
shaho.hassen@su.edu.krd | shahoismael@gmail.com

## License

MIT. The datasets keep their own licenses (see `data/README.md`).
