"""Experiment 1: does upstream pose accuracy change downstream behavior classifier
performance? Plots per-architecture classifier F1 (from
vm/experiment1-export-and-train.sh's results CSVs) alongside each architecture's own
OFA pose accuracy (PCK@0.5 body length, OFA-only trained, tested on OFA ground truth --
taken directly from the published table in
mmpose_methods_paper/sections/3_results.tex:80-111, the "OFA" column's first/bold row
per model).

Produces two figures:
  1. <out-prefix>_bars.png   -- grouped bars, classifier F1 next to OFA PCK, same
     architecture order/colors in both panels, for an at-a-glance comparison.
  2. <out-prefix>_scatter.png -- F1 vs. PCK scatter (one point per architecture) with a
     linear fit and Pearson r/p -- the more direct test of whether pose accuracy
     predicts downstream classifier performance.

Usage:
    python plot_experiment1_pose_vs_classifier.py \
        --results-dir /projects/kumar-lab/choij/cvpr_2024/experiment1_results \
        --project scratch --behavior-safe-name scratch \
        --out-prefix figures/experiment1_scratch
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

ARCH_NAMES = [
    "hrnet_defdetr",
    "deeppose_defdetr",
    "hrnet_retinanet",
    "deeppose_retinanet",
    "hrnet_yolo",
    "deeppose_yolo",
    "dekr",
]

ARCH_LABELS = {
    "hrnet_defdetr": "Def-DETR\nHRNet",
    "deeppose_defdetr": "Def-DETR\nDeepPose",
    "hrnet_retinanet": "RetinaNet\nHRNet",
    "deeppose_retinanet": "RetinaNet\nDeepPose",
    "hrnet_yolo": "YOLO\nHRNet",
    "deeppose_yolo": "YOLO\nDeepPose",
    "dekr": "DEKR",
}

# OFA-only trained, tested on OFA ground truth, PCK@0.5 body length -- from the
# published table (mmpose_methods_paper/sections/3_results.tex:80-111, "OFA" column,
# bold/first row per model). NOT derived from checkpoint filenames (those only encode
# the best epoch, not the metric value).
OFA_PCK = {
    "hrnet_defdetr": 0.93,
    "deeppose_defdetr": 0.92,
    "hrnet_retinanet": 0.96,
    "deeppose_retinanet": 0.95,
    "hrnet_yolo": 0.92,
    "deeppose_yolo": 0.91,
    "dekr": 0.96,
}


def load_f1_per_arch(results_dir: Path, project: str, behavior_safe_name: str) -> dict:
    f1_stats = {}
    for arch in ARCH_NAMES:
        csv_path = results_dir / f"{project}_{arch}_{behavior_safe_name}_classifier_results.csv"
        if not csv_path.exists():
            print(f"WARNING: no results yet for {arch} ({csv_path.name}) -- skipping.")
            continue
        df = pd.read_csv(csv_path)
        f1_stats[arch] = (df["f1"].mean(), df["f1"].std())
    return f1_stats


def plot_bars(f1_stats: dict, out_path: Path):
    archs = [a for a in ARCH_NAMES if a in f1_stats]
    if not archs:
        print("No architectures with results -- skipping bar plot.")
        return

    f1_means = [f1_stats[a][0] for a in archs]
    f1_stds = [f1_stats[a][1] for a in archs]
    pck_vals = [OFA_PCK[a] for a in archs]
    labels = [ARCH_LABELS[a] for a in archs]
    x = np.arange(len(archs))

    fig, (ax_f1, ax_pck) = plt.subplots(1, 2, figsize=(max(8, 1.3 * len(archs) * 2), 4.5), sharey=True)

    ax_f1.bar(x, f1_means, yerr=f1_stds, capsize=3, color="tab:blue")
    ax_f1.set_xticks(x)
    ax_f1.set_xticklabels(labels, fontsize=8)
    ax_f1.set_ylabel("Classifier F1 (leave-one-video-out CV)")
    ax_f1.set_title("Scratch classifier performance")
    ax_f1.set_ylim(0, 1.0)

    ax_pck.bar(x, pck_vals, color="tab:orange")
    ax_pck.set_xticks(x)
    ax_pck.set_xticklabels(labels, fontsize=8)
    ax_pck.set_title("Upstream pose accuracy\n(OFA PCK@0.5 body length)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    print(f"Wrote {out_path}")


def plot_scatter(f1_stats: dict, out_path: Path):
    archs = [a for a in ARCH_NAMES if a in f1_stats]
    if len(archs) < 2:
        print("Need at least 2 architectures with results for a correlation -- skipping scatter plot.")
        return

    f1_means = np.array([f1_stats[a][0] for a in archs])
    pck_vals = np.array([OFA_PCK[a] for a in archs])

    r, p = pearsonr(pck_vals, f1_means)
    slope, intercept = np.polyfit(pck_vals, f1_means, 1)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(pck_vals, f1_means, s=60, color="tab:blue", zorder=3)
    for arch, x_val, y_val in zip(archs, pck_vals, f1_means):
        ax.annotate(ARCH_LABELS[arch].replace("\n", " "), (x_val, y_val),
                    textcoords="offset points", xytext=(5, 5), fontsize=7)

    x_line = np.linspace(min(pck_vals) - 0.01, max(pck_vals) + 0.01, 50)
    ax.plot(x_line, slope * x_line + intercept, "--", color="gray", zorder=1)

    ax.set_xlabel("Upstream pose accuracy (OFA PCK@0.5 body length)")
    ax.set_ylabel("Classifier F1 (mean, leave-one-video-out CV)")
    ax.set_title(f"Scratch: pose accuracy vs. classifier performance\nPearson r={r:.2f}, p={p:.3f}")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    print(f"Wrote {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--project", required=True, help='e.g. "scratch"')
    parser.add_argument("--behavior-safe-name", required=True, help='e.g. "scratch" or "Rearing__supported_"')
    parser.add_argument("--out-prefix", required=True, type=Path)
    args = parser.parse_args()

    f1_stats = load_f1_per_arch(args.results_dir, args.project, args.behavior_safe_name)
    if not f1_stats:
        print("No results found for any architecture -- nothing to plot.")
        return

    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    plot_bars(f1_stats, args.out_prefix.with_name(args.out_prefix.name + "_bars.png"))
    plot_scatter(f1_stats, args.out_prefix.with_name(args.out_prefix.name + "_scatter.png"))


if __name__ == "__main__":
    main()
