"""
Plots all behaviors for keypoint/segmentation subsets. Absolute values and offsets from baseline. 
This script uses jabs_and_fft as the window set.

you can use any container that has plotnine installed
"""

import os
import pandas as pd
import numpy as np
import plotnine as p9
import argparse
from plotting_config import DATA_FOLDER, METRICS, NAMED_KEYPOINT_SETS, OTHER_KEYPOINT_SETS, BEHAVIOR_ORDER, TRAINING_DATA_COUNTS
from plotting_utils import load_behavior_metrics

# Use imported config variables in the script
# For example, replace data_folder with DATA_FOLDER, metrics with METRICS, etc.

# Use the imported function to load the results
metric_df = load_behavior_metrics(
    DATA_FOLDER,
    METRICS,
    NAMED_KEYPOINT_SETS + OTHER_KEYPOINT_SETS,
    TRAINING_DATA_COUNTS
)
# Only use rows with the desired window set
metric_df = metric_df[metric_df['Window Set'] == 'jabs_and_fft']

# plotting function
def create_plots_for_filter_sets(filter_sets, group_name, output_dir, behavior_order=None):
    """
    Create plots for all behaviors for both keypoint and segmentation sets, with base as baseline.
    
    Inputs:
        filter_sets: list, list of filter sets to plot
        group_name: str, name of the group to plot
        output_dir: str, directory to save the plots
    """
    filter_sets = [fs for fs in filter_sets if fs != 'segmentation'] + ['segmentation']  # Place segmentation last
    # looping metrics to create a plot for each metric
    for metric in METRICS:
        metric_df_filtered = metric_df[metric_df['Metric'] == metric]
        metric_df_filtered = metric_df_filtered[metric_df_filtered['Filter Set'].isin(filter_sets)]
        # behavior order
        if behavior_order:
            metric_df_filtered['Behavior'] = pd.Categorical(metric_df_filtered['Behavior'], categories=behavior_order, ordered=True)
        metric_df_filtered['Filter Set'] = pd.Categorical(metric_df_filtered['Filter Set'], categories=filter_sets, ordered=True)
        # plotting code
        offset_plot = (
            p9.ggplot(metric_df_filtered, p9.aes(x='Behavior', y='Offset', fill='Filter Set')) +
            p9.geom_bar(stat='identity', position='dodge') +
            p9.geom_hline(yintercept=0, color='blue', linetype='dashed') +
            p9.scale_fill_brewer(type='qual', palette='Set2', name='Filter Sets') + 
            p9.labs(
                title=f'Average {metric.capitalize()} Offset from Baseline for Different Filter Sets - {group_name}',
                x='Behavior',
                y='Average Offset'
            ) +
            p9.ylim(-0.5, 0.5) +  # y-axis limits
            p9.theme_bw()
        )
        out_path = os.path.join(output_dir, f'average_{metric}_offsets_by_keypoint_subset_{group_name}.svg')
        offset_plot.save(out_path, width=8, height=8)
    # more plots for absolute values
    for metric in METRICS:
        absolute_metric_df = metric_df[metric_df['Metric'] == metric]
        absolute_metric_df = absolute_metric_df[absolute_metric_df['Filter Set'].isin(filter_sets)]
        if behavior_order:
            absolute_metric_df['Behavior'] = pd.Categorical(absolute_metric_df['Behavior'], categories=behavior_order, ordered=True)
        absolute_metric_df['Filter Set'] = pd.Categorical(absolute_metric_df['Filter Set'], categories=filter_sets, ordered=True)
        absolute_plot = (
            p9.ggplot(absolute_metric_df, p9.aes(x='Training Data Count', y='Value', shape='Behavior', color='Filter Set')) +
            p9.geom_point(size=5, alpha=0.7) +
            p9.scale_x_log10() +
            p9.ylim(0, 1) +
            p9.labs(
                title=f'Absolute {metric.capitalize()} Values by Filter Set - {group_name}',
                x='Training Data Amount (log scale)',
                y='Metric Value'
            ) +
            p9.scale_color_brewer(type='qual', palette='Set1', name='Filter Sets') +
            p9.scale_shape_discrete(name='Behaviors') +
            p9.theme(
                axis_text_y=p9.element_text(size=12),
                axis_text_x=p9.element_text(size=12),
            ) +
            p9.theme_bw()
        )
        out_path = os.path.join(output_dir, f'absolute_{metric}_values_by_keypoint_subset_{group_name}.svg')
        absolute_plot.save(out_path, width=8, height=8)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot all behaviors for keypoint/segmentation subsets.")
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Directory to save output plots')
    args = parser.parse_args()
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    metric_df = load_behavior_metrics(
        DATA_FOLDER,
        METRICS,
        NAMED_KEYPOINT_SETS + OTHER_KEYPOINT_SETS,
        TRAINING_DATA_COUNTS
    )
    metric_df = metric_df[metric_df['Window Set'] == 'jabs_and_fft']
    create_plots_for_filter_sets(NAMED_KEYPOINT_SETS, "Named keypoint sets", output_dir, BEHAVIOR_ORDER)
    create_plots_for_filter_sets(OTHER_KEYPOINT_SETS, "Other keypoint sets", output_dir, BEHAVIOR_ORDER)

