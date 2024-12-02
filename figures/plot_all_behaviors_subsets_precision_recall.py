"""Script for plotting precision-recall by filter set for all behaviors and keypoint subsets.

singularity container: /projects/kumar-lab/multimouse-pipeline/identity-current.sif
you can use any container that has plotnine installed
"""

import os
import pandas as pd
import numpy as np
import plotnine as p9

# folder with all combined exported CSV trained outfiles
data_folder = '/projects/kumar-lab/choij/cvpr_2024/behavior_exported_classifiers/outfiles/'
# metrics for separate plots
metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']

# different filter group sets
named_keypoint_sets = [
    'keypoints', 'segmentation', 'mars_no_front_paws_no_center_spine', 
    'sun_wang_paper_mars_no_tail', 'moseq_no_paws_no_tail'
]
other_keypoint_sets = [
    'keypoints', 'segmentation', 'nose_butt', 'no_ears', 
    'no_tail', 'no_paws', 'paws_and_nose', 'no_nose_no_tail'
]

# order to plot behaviors
behavior_order = [
    "rearing_supported", "rearing_unsupported", "scratch", 
    "left_turn", "right_turn", "Supported", "Unsupported", 
    "grooming"
]

# Hard-coding training data counts for each behavior
training_data_counts = {
    "rearing_supported": 6782,
    "rearing_unsupported": 9379,
    "scratch": 9758,
    "left_turn": 10034,
    "right_turn": 8971,
    "Supported": 304754,
    "Unsupported": 304754,
    "grooming": 2181790,
}

# storing info for plotting
metric_data = []
# looping each behavior present in the folder
for filename in os.listdir(data_folder):
    if filename.endswith(".csv"):
        behavior = filename.replace(".csv", "")
        file_path = os.path.join(data_folder, filename)
        df = pd.read_csv(file_path)
        # calculating baseline which is segmentation and jabs_and_fft
        baseline_df = df[(df['filter_set'] == 'segmentation') & (df['window_set'] == 'jabs_and_fft')]
        baseline_values = {metric: baseline_df[metric].mean() for metric in metrics if not baseline_df.empty}
        # looping each filter set for mean values
        for filter_set in named_keypoint_sets + other_keypoint_sets:  # Combine both groups
            df_filter = df[df['filter_set'] == filter_set]
            window_df = df_filter[df_filter['window_set'] == 'jabs_and_fft']
            if not window_df.empty:
                for metric in metrics:
                    metric_value = window_df[metric].mean()
                    baseline_value = baseline_values.get(metric, 0)
                    metric_data.append({
                        'Behavior': behavior,
                        'Filter Set': filter_set,
                        'Metric': metric,
                        'Value': metric_value,
                        'Offset': metric_value - baseline_value,
                        'Training Data Count': training_data_counts.get(behavior, 0)
                    })

# df for plotting
metric_df = pd.DataFrame(metric_data)

# Function to create and save precision-recall plot with alpha adjustments based on top precision & recall
def create_precision_recall_plot_with_alpha(filter_sets, group_name, behavior_order=None):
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
    precision_recall_plot.save(
        f'/projects/kumar-lab/choij/cvpr_2024/behavior_exported_classifiers/outfiles/plots/precision_recall_by_keypoint_subset_{group_name}.svg',
        width=8, height=8
    )

# plots for named and other sets
create_precision_recall_plot_with_alpha(named_keypoint_sets, "Named keypoint sets", behavior_order)
create_precision_recall_plot_with_alpha(other_keypoint_sets, "Other keypoint sets", behavior_order)
