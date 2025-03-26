import os
import pandas as pd
import numpy as np
import plotnine as p9

# Folder with all combined exported CSV trained outfiles
data_folder = '/projects/kumar-lab/choij/cvpr_2024/behavior_exported_classifiers/outfiles/'

# Metrics for separate plots
metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']

# Different filter group sets
named_keypoint_sets = [
    'mars_no_front_paws_no_center_spine', 
    'sun_wang_paper_mars_no_tail', 
    'moseq_no_paws_no_tail',
    'keypoints'
]

other_keypoint_sets = [
    'nose_butt', 'no_ears', 'no_tail', 
    'no_paws', 'paws_and_nose', 'no_nose_no_tail',
    'keypoints'
]


# Order to plot behaviors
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

# Store metric data for plotting
metric_data = []

# Process each behavior CSV
for filename in os.listdir(data_folder):
    if filename.endswith(".csv"):
        behavior = filename.replace(".csv", "")
        file_path = os.path.join(data_folder, filename)
        df = pd.read_csv(file_path)
        # Baseline: use 'keypoints' filter set with 'jabs_and_fft'
        baseline_df = df[(df['filter_set'] == 'keypoints') & (df['window_set'] == 'jabs_and_fft')]
        baseline_values = {metric: baseline_df[metric].mean() for metric in metrics if not baseline_df.empty}
        # Loop over all filter sets (excluding segmentation)
        for filter_set in set(named_keypoint_sets + other_keypoint_sets):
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


# Create DataFrame for plotting
metric_df = pd.DataFrame(metric_data)

def create_plots_for_filter_sets(filter_sets, group_name, behavior_order=None):
    """
    Create plots for given filter sets, both for offset and absolute metric values.

    Args:
        filter_sets (list): List of filter set names.
        group_name (str): Name of group for saving plot titles and filenames.
        behavior_order (list, optional): List specifying order of behaviors.
    """
    # Plot Offset from baseline
    for metric in metrics:
        metric_df_filtered = metric_df[(metric_df['Metric'] == metric) & (metric_df['Filter Set'].isin(filter_sets))]
        if behavior_order:
            metric_df_filtered['Behavior'] = pd.Categorical(metric_df_filtered['Behavior'], categories=behavior_order, ordered=True)
        metric_df_filtered['Filter Set'] = pd.Categorical(metric_df_filtered['Filter Set'], categories=filter_sets, ordered=True)
        offset_plot = (
            p9.ggplot(metric_df_filtered, p9.aes(x='Behavior', y='Offset', fill='Filter Set')) +
            p9.geom_bar(stat='identity', position='dodge') +
            p9.geom_hline(yintercept=0, color='blue', linetype='dashed') +
            p9.scale_fill_brewer(type='qual', palette='Set2', name='Filter Sets') +
            p9.labs(
                title=f'Average {metric.capitalize()} Offset from Keypoints Baseline - {group_name}',
                x='Behavior',
                y='Average Offset'
            ) +
            p9.ylim(-0.25, 0.25) +
            p9.theme_bw() +
            p9.theme(legend_position='none')
        )
        offset_plot.save(
            f'/projects/kumar-lab/choij/cvpr_2024/behavior_exported_classifiers/outfiles/plots/average_{metric}_offsets_by_keypoint_subset_{group_name}.svg',
            width=8, height=8
        )
    # Plot Absolute metric values
    for metric in metrics:
        absolute_metric_df = metric_df[(metric_df['Metric'] == metric) & (metric_df['Filter Set'].isin(filter_sets))]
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
            p9.theme_bw() +
            p9.theme(legend_position='none')
        )
        absolute_plot.save(
            f'/projects/kumar-lab/choij/cvpr_2024/behavior_exported_classifiers/outfiles/plots/absolute_{metric}_values_by_keypoint_subset_{group_name}.svg',
            width=8, height=8
        )

# Generate plots for both groups
create_plots_for_filter_sets(named_keypoint_sets, "Named keypoint sets", behavior_order)
create_plots_for_filter_sets(other_keypoint_sets, "Other keypoint sets", behavior_order)
