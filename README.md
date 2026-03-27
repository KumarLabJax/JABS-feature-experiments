# JABS Feature Experiments

Code accompanying the paper:

> **Optimizing Intermediate Representations: A Framework for Low-Cost, High-Accuracy Behavior Quantification**
> Jessica D. Choi, Brian Geuther, Vivek Kumar
> *TBD*, 2026

This repository benchmarks intermediate representations for supervised mouse behavior classification to determine the optimal trade-off between annotation cost and model performance. We systematically evaluate the sensitivity of classification to keypoint density, the impact of temporal feature engineering, and the viability of segmentation-derived shape descriptors as a low-cost alternative to pose estimation. We find that classifier performance is remarkably robust to keypoint variation, that FFT-based temporal features consistently drive performance improvements, and that whole-body segmentation achieves performance parity with explicit pose estimation across most behaviors.

## Repository Structure

```
JABS-feature-experiments/
├── train_script.py                     # Main training and evaluation entry point
├── src/
│   ├── feature_filtering.py            # Feature set definitions and filtering logic
│   ├── train_utils.py                  # TrainingDataset and Classifier classes
│   ├── sam_2/                          # SAM2 segmentation inference pipeline
│   └── convert_sturman_dataset/        # Sturman dataset conversion tools
├── superanimals/                       # DeepLabCut SuperAnimals pose estimation pipeline
├── figures/                            # Analysis and figure generation scripts
├── vm/                                 # Singularity container definitions and SLURM scripts
├── submodules/
│   └── mouse_tracking_runtime/         # Pose file utilities (git submodule)
└── tests/                              # Unit tests for feature filtering
```

## Installation

### Clone with submodules

```bash
git clone --recurse-submodules <repo-url>
cd JABS-feature-experiments
```

The `mouse-tracking-runtime` submodule is required for the SAM2 and SuperAnimals pose conversion pipelines. If you already cloned without `--recurse-submodules`, run:

```bash
git submodule update --init --recursive
```

### Python environment (local / development)

```bash
python -m venv jabs-feature-experiments
source jabs-feature-experiments/bin/activate
pip install -r vm/requirements.txt
```

### Singularity container (HPC clusters)

The primary training environment is packaged as a Singularity container for reproducibility on compute clusters:

```bash
cd vm
singularity build --fakeroot ../../cvpr_2025.sif cvpr_2025.def
```

### SAM2 container (segmentation experiments only)

Required only if running SAM2 segmentation inference to generate segmentation features:

```bash
cd src/sam_2
singularity build --fakeroot ../../sam2.sif sam2.def
```

### SuperAnimals environment (not used in paper)

The `superanimals/` directory contains a partial pipeline for generating pose estimates from raw video using DeepLabCut's SuperAnimals model. This was an early experiment that did not make it into the paper, but the code may serve as useful scaffolding for future experiments. The pose data used in the paper was generated with the standard JABS pipeline via [JABS-behavior-classifier](https://github.com/KumarLabJax/JABS-behavior-classifier).

```bash
pip install -r superanimals/superanimals-requirements.txt
```

## Related Libraries

This codebase relies on two external repositories:

1. [JABS-behavior-classifier](https://github.com/KumarLabJax/JABS-behavior-classifier) — calculates per-frame and window features from pose files and exports HDF5 training datasets used as input to `train_script.py`
2. [mouse-tracking-runtime](https://github.com/KumarLabJax/mouse-tracking-runtime) — utilities for converting external pose estimates and segmentation data into the JABS pose_v6 HDF5 format (included as a submodule)

## Data Preparation

Classifier training requires JABS-exported HDF5 training files (one per behavior), generated using the [JABS-behavior-classifier](https://github.com/KumarLabJax/JABS-behavior-classifier). If starting from raw video, the following pipelines generate compatible pose and segmentation data.

### SuperAnimals pose estimation (not used in paper)

The `superanimals/` directory contains a partial pipeline for running DeepLabCut SuperAnimals inference and converting the output to JABS pose_v6 format. This did not make it into the paper, but may serve as useful scaffolding for future experiments.

<details>
<summary>SuperAnimals usage (expand)</summary>

**Step 1 — Run inference on a batch of videos:**
```bash
superanimals/superanimals-inference.sh BATCH_FILE.txt
```
`BATCH_FILE.txt` contains one video path per line. Submits a SLURM array job (30 CPUs, 32 GB RAM, 6 hours per video).

**Step 2 — Convert DLC output to JABS pose_v6 format:**
```bash
python superanimals/superanimals-to-posev6.py --file_path <dlc_output.h5>
```
Reorders SuperAnimals keypoints to the JABS 12-keypoint convention and writes a `_pose_est_v6.h5` file.

</details>

### SAM2 segmentation inference

Required only for experiments using segmentation features. Runs Meta's Segment Anything 2 on each video using pose keypoints as prompts:

```bash
src/sam_2/sam2_inference.sh BATCH_FILE.txt
```
`BATCH_FILE.txt` contains one video path per line. Submits a SLURM array job (1 A100 GPU, 512 GB RAM, 4 hours per video). Outputs:
- `<video>_SAM2.mp4` — rendered video with segmentation masks overlaid
- `<video>_pose_est_v6.h5` — segmentation contours in JABS pose_v6 format

> **Note:** The prompt frame is hardcoded to frame 7500 in `sam2_inference.sh`, which is appropriate for the Sturman dataset (~5 min videos at 25 fps). Adjust this value for videos of different lengths.

### Sturman dataset conversion

These scripts convert the [Sturman et al.](https://pubmed.ncbi.nlm.nih.gov/33472154/) open-field rearing dataset from its original format into JABS-compatible files.

> **Note:** Both scripts contain paths hardcoded to the Kumar Lab cluster. Update the path variables at the top of each script before running on a different system.

**Convert behavior labels (CSV → JABS JSON):**
```bash
python src/convert_sturman_dataset/behavior-to-json.py
```
Reads the Sturman behavior annotation CSV and writes JABS-format JSON label files with frame-level Supported/Unsupported rearing annotations at 25 fps.

**Convert DLC pose outputs (CSV → pose_v6 HDF5):**
```bash
python src/convert_sturman_dataset/dlc-to-posev6.py
```
Reads Sturman DLC CSV outputs, reorders keypoints to the JABS 12-keypoint convention, and writes pose_v6 HDF5 files including arena corner calibration (45 cm open-field arena).

## Running Experiments

### Feature sets

The `--feature_set` argument selects which keypoints or feature type to use:

| Value | Description |
|---|---|
| `keypoints` | All 12 keypoints |
| `segmentation` | Segmentation-derived shape features (convexity, solidity, Hu moments, etc.) |
| `base` | Per-frame features only, no window aggregation |
| `mars_no_front_paws_no_center_spine` | Keypoint subset from [MARS](https://elifesciences.org/articles/63720) |
| `moseq_no_paws_no_tail` | Keypoint subset from [MoSeq](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10055085/) |
| `sun_wang_paper_mars_no_tail` | Keypoint subset from [Mouse Resource](https://www.mdpi.com/2073-8994/14/5/875) |
| `no_tail` | All keypoints except tail (mid, tip) |
| `no_ears` | All keypoints except ears |
| `no_paws` | All keypoints except front and rear paws |
| `no_nose_no_tail` | Excludes nose and tail |
| `paws_and_nose` | Only nose and paw keypoints |
| `nose_butt` | Only nose and base of tail |

### Window sets

The `--window_set` argument selects the temporal aggregation method:

| Value | Description |
|---|---|
| `base` | No window aggregation — per-frame features only |
| `jabs` | Summary statistics over a sliding window: min, max, std, mean, median, kurtosis |
| `fft` | FFT and power spectral density features as implemented in [Geuther et al. 2021](https://academic.oup.com/sleep/article/45/2/zsab260/6414386) |
| `jaaba` | Window features as implemented in [JAABA](https://www.nature.com/articles/nmeth.2281) |
| `jabs_and_fft` | Combined JABS + FFT features (used for main results in paper) |

> **Note:** FFT features must be pre-computed before training. If not present in your HDF5 files, run `vm/add_fft_features.sh BATCH_FILE.txt` first.

### Single experiment

```bash
python train_script.py \
    --feature_set keypoints \
    --window_set jabs_and_fft \
    --training_dataset path/to/behavior.h5 \
    --cross_validation \
    --out_results results/keypoints_jabs_and_fft.csv
```

Use `--cross_validation` for leave-one-video-out cross-validation (used for all paper results), or `--test_file VIDEOS.txt` to hold out a specific set of videos.

Multiple feature sets and window sets can be passed to run a grid in one call:

```bash
python train_script.py \
    --feature_set keypoints segmentation \
    --window_set jabs fft jabs_and_fft \
    --training_dataset path/to/behavior.h5 \
    --cross_validation \
    --out_results results/grid.csv
```

### Full experiment grid (SLURM)

To reproduce all 36 combinations (12 feature sets × 3 window sets) used in the paper:

```bash
sbatch vm/train_dataset_scaling.sh
```

Update the path variables at the top of `train_dataset_scaling.sh` before submitting. Each array job allocates 12 CPUs and 256 GB RAM (XGBoost parallelizes across CPUs; memory scales with dataset size).

## Generating Figures

All figure scripts are in `figures/`. They read from the CSV files written by `train_script.py`. Before running, set `DATA_FOLDER` in `figures/plotting_config.py` to the directory containing your results CSVs (one CSV per behavior).

| Script | Output |
|---|---|
| `plot_all_behaviors_subsets.py` | F1 by keypoint subset, with Friedman test letter annotations |
| `plot_all_behaviors_windows.py` | F1 by window aggregation method |
| `correlations_features.py` | Keypoint count and feature count vs F1 regression |
| `plots.py` | Dataset scaling curves across feature sets |
| `run_anova_f1_other_no_seg.py` | Friedman/ANOVA statistical tests; produces CSV, TXT, and LaTeX tables |

```bash
cd figures
python plot_all_behaviors_subsets.py --output_dir ../plots/
python plot_all_behaviors_windows.py --output_dir ../plots/
python correlations_features.py
```

Statistical significance annotations (compact letter display) on bar plots are generated by passing `--run-friedman` to `plot_all_behaviors_subsets.py`.


## Citation

```bibtex
@article{choi2026optimizing,
  title   = {Optimizing Intermediate Representations: A Framework for Low-Cost, High-Accuracy Behavior Quantification},
  author  = {Choi, Jessica D. and Geuther, Brian and Kumar, Vivek},
  journal = {TBD},
  year    = {2026},
}
```

## License

This repository is licensed under the Creative Commons Attribution-NonCommercial-ShareAlike 3.0 Unported license (`CC BY-NC-SA 3.0`). See [LICENSE](LICENSE) for details.
