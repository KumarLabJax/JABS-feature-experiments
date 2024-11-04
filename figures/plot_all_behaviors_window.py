
import os
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict

# folder with all combined exported csv trained outfiles
data_folder = '/projects/kumar-lab/choij/cvpr_2024/behavior_exported_classifiers/outfiles/'
# metrics to make plots on
metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
# initializing dicts for baseline being base and jabs
metric_values_base = {metric: defaultdict(dict) for metric in metrics}
metric_values_jabs = {metric: defaultdict(dict) for metric in metrics}
baselines_jabs = {metric: {} for metric in metrics}  # baseline as jabs and keypoints
baselines_base = {metric: {} for metric in metrics}  # baseline as base and keypoints
desired_window_sets = ['base', 'jabs', 'jaaba', 'jabs_and_fft'] # removing fft since we only want to check the combined jabs_and_fft


# loop for every behavior in the folder
for filename in os.listdir(data_folder):
    if filename.endswith(".csv"):
        # extracting behavior from the csv filenames
        behavior = filename.replace(".csv", "")
        file_path = os.path.join(data_folder, filename)
        df = pd.read_csv(file_path)
        # filter for only keypoints (full keypoint set)
        df_keypoints = df[df['filter_set'] == 'keypoints']
        # loop every metric to calculate the mean value for each window set
        for metric in metrics:
            # calculating the baseline (which is jabs for each metric)
            baseline_jabs_df = df_keypoints[df_keypoints['window_set'] == 'jabs']
            if not baseline_jabs_df.empty:
                baselines_jabs[metric][behavior] = baseline_jabs_df[metric].mean()
            else:
                print(f"Warning: Baseline for '{behavior}' in metric '{metric}' with filter_set 'keypoints' and window_set 'jabs' not found.")
            baseline_base_df = df_keypoints[df_keypoints['window_set'] == 'base']
            if not baseline_base_df.empty:
                baselines_base[metric][behavior] = baseline_base_df[metric].mean()
            else:
                print(f"Warning: Base baseline for '{behavior}' in metric '{metric}' not found.")
            # calculating means
            for window_set, group in df_keypoints.groupby('window_set'):
                if window_set in desired_window_sets:
                    mean_value = group[metric].mean()
                    metric_values_base[metric][behavior][window_set] = mean_value
                    metric_values_jabs[metric][behavior][window_set] = mean_value  # storing a value for jabs and base


# calculating the offset from the baseline per window per behavior per metric
metric_offsets_base = {
    metric: {
        behavior: {
            window_set: value - baselines_base[metric].get(behavior, 0)
            for window_set, value in window_sets.items()
            if window_set in desired_window_sets
        } for behavior, window_sets in metric_values_base[metric].items() if behavior in baselines_base[metric]
    } for metric in metrics
}

metric_offsets_jabs = {
    metric: {
        behavior: {
            window_set: value - baselines_jabs[metric].get(behavior, 0)
            for window_set, value in window_sets.items()
            if window_set in desired_window_sets
        } for behavior, window_sets in metric_values_jabs[metric].items() if behavior in baselines_jabs[metric]
    } for metric in metrics
}

# Plotting each metric as a diff plot for both baselines (jabs and base)
behaviors = list(metric_offsets_base['roc_auc'].keys())
window_sets = list(next(iter(metric_offsets_base['roc_auc'].values())).keys())
num_behaviors = len(behaviors)
num_window_sets = len(window_sets)
bar_width = 0.15
x = range(num_behaviors)
# base keypoints as baseline plot
for metric in metrics:
    plt.figure(figsize=(10, 6))
    for i, window_set in enumerate(window_sets):
        offsets = [metric_offsets_base[metric].get(behavior, {}).get(window_set, 0) for behavior in behaviors]
        plt.bar([pos + i * bar_width for pos in x], offsets, bar_width, label=window_set)
    plt.axhline(0, color='red', linestyle='--', label='Baseline')
    plt.ylabel(f'Average {metric.capitalize()} Offset (Base)')
    plt.title(f'Average {metric.capitalize()} Offset from Base Keypoints Baseline')
    plt.xticks([pos + bar_width * (num_window_sets - 1) / 2 for pos in x], behaviors, rotation=45)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.legend(title="Window Set", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(f'average_{metric}_offsets_base_baseline.png')
    plt.close()

# jabs keypoints as baseline plot
for metric in metrics:
    plt.figure(figsize=(10, 6))
    for i, window_set in enumerate(window_sets):
        offsets = [metric_offsets_jabs[metric].get(behavior, {}).get(window_set, 0) for behavior in behaviors]
        plt.bar([pos + i * bar_width for pos in x], offsets, bar_width, label=window_set)
    plt.axhline(0, color='red', linestyle='--', label='Baseline')
    plt.ylabel(f'Average {metric.capitalize()} Offset (Jabs)')
    plt.title(f'Average {metric.capitalize()} Offset from Jabs Keypoints Baseline')
    plt.xticks([pos + bar_width * (num_window_sets - 1) / 2 for pos in x], behaviors, rotation=45)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.legend(title="Window Set", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(f'average_{metric}_offsets_jabs_baseline.png')
    plt.close()

