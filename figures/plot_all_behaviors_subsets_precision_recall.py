"""
Script for plotting precision-recall by filter set for all behaviors and keypoint subsets.

"""

import os
import pandas as pd
import numpy as np
import plotnine as p9
from plotting_config import DATA_FOLDER, METRICS, NAMED_KEYPOINT_SETS, OTHER_KEYPOINT_SETS, BEHAVIOR_ORDER, TRAINING_DATA_COUNTS
from plotting_utils import load_behavior_metrics
import argparse

# Use the imported function to load the results
metric_df = load_behavior_metrics(
    DATA_FOLDER,
    METRICS,
    NAMED_KEYPOINT_SETS + OTHER_KEYPOINT_SETS,
    TRAINING_DATA_COUNTS
)
metric_df = metric_df[metric_df['Window Set'] == 'jabs_and_fft']

# Function to create and save precision-recall plot with alpha adjustments based on top precision & recall
def create_precision_recall_plot_with_alpha(filter_sets, group_name, output_dir, behavior_order=None):
    """"
    Create precision-recall plot with alpha adjustments based on top precision & recall.
    
    Inputs:
        filter_sets: list, list of filter sets to plot
        group_name: str, name of the group to plot
        output_dir: str, directory to save the plots
    """
    # filter for precision and recall metrics within filter set
    precision_df = metric_df[(metric_df['Metric'] == 'precision') & (metric_df['Filter Set'].isin(filter_sets))]
    recall_df = metric_df[(metric_df['Metric'] == 'recall') & (metric_df['Filter Set'].isin(filter_sets))]
    precision_df = precision_df[['Behavior', 'Filter Set', 'Value', 'Training Data Count']]
    recall_df = recall_df[['Behavior', 'Filter Set', 'Value', 'Training Data Count']]
    # merge data
    merged_df = pd.merge(
        precision_df,
        recall_df,
        on=['Behavior', 'Filter Set', 'Training Data Count'],
        suffixes=('_precision', '_recall')
    )
    # behavior plotting order
    if behavior_order:
        merged_df['Behavior'] = pd.Categorical(merged_df['Behavior'], categories=behavior_order, ordered=True)
    if filter_sets:
        merged_df['Filter Set'] = pd.Categorical(merged_df['Filter Set'], categories=filter_sets, ordered=True)
    # color based on filter set (green for segmentation, purple for keypoint subsets)
    merged_df['Color'] = merged_df['Filter Set'].apply(lambda x: 'green' if x == 'segmentation' else 'purple')
    # alpha for keypoint subsets that aren't the top one
    merged_df['Alpha'] = 0.2
    # changing alpha based on highest performers
    for behavior in merged_df['Behavior'].unique():
        # Set segmentation alpha to 1.0 for each behavior
        merged_df.loc[(merged_df['Behavior'] == behavior) & (merged_df['Filter Set'] == 'segmentation'), 'Alpha'] = 1.0
        # Identify the keypoint subset with the highest combined precision and recall
        behavior_df = merged_df[(merged_df['Behavior'] == behavior) & (merged_df['Filter Set'] != 'segmentation')]
        if not behavior_df.empty:
            # calculate highest score for both precision and recall
            behavior_df['Combined_Score'] = behavior_df['Value_precision'] + behavior_df['Value_recall']
            top_index = behavior_df['Combined_Score'].idxmax()
            # set highest scoring to alpha of 1 (darkest)
            merged_df.loc[top_index, 'Alpha'] = 1.0
    # plotting code
    precision_recall_plot = (
        p9.ggplot(merged_df, p9.aes(
            x='Value_recall', y='Value_precision', color='Color', alpha='Alpha', size='Training Data Count', shape='Behavior'
        )) +
        p9.geom_point() +
        p9.scale_x_continuous(limits=(0.25, 1), name='Recall') +
        p9.scale_y_continuous(limits=(0.5, 1), name='Precision') +
        p9.scale_color_manual(values=['green', 'purple'], guide=False) +
        p9.scale_shape_discrete(name='Behaviors') +
        p9.scale_size_continuous(name='Training Data Count', range=(2, 10), trans='log10') +
        p9.labs(
            title=f'Precision vs. Recall by Filter Set - {group_name}',
            x='Recall',
            y='Precision'
        ) +
        p9.theme_bw()
    )
    # Save the plot
    out_path = os.path.join(output_dir, f'precision_recall_by_keypoint_subset_{group_name}.svg')
    precision_recall_plot.save(out_path, width=8, height=8)

# plots for named and other sets
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot precision-recall for all behaviors and keypoint subsets.")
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
    create_precision_recall_plot_with_alpha(NAMED_KEYPOINT_SETS, "Named keypoint sets", output_dir, BEHAVIOR_ORDER)
    create_precision_recall_plot_with_alpha(OTHER_KEYPOINT_SETS, "Other keypoint sets", output_dir, BEHAVIOR_ORDER)
