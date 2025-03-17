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

# Function to create and save precision-recall plot without segmentation and colored keypoint subsets
def create_precision_recall_plot_colored(filter_sets, group_name, behavior_order=None):
    # filter out 'segmentation' & precision/recall metrics
    keypoint_sets = [fs for fs in filter_sets if fs != 'segmentation']
    precision_df = metric_df[(metric_df['Metric'] == 'precision') & (metric_df['Filter Set'].isin(keypoint_sets))]
    recall_df = metric_df[(metric_df['Metric'] == 'recall') & (metric_df['Filter Set'].isin(keypoint_sets))]
    precision_df = precision_df[['Behavior', 'Filter Set', 'Value', 'Training Data Count']]
    recall_df = recall_df[['Behavior', 'Filter Set', 'Value', 'Training Data Count']]
    # merge precision & recall
    merged_df = pd.merge(
        precision_df,
        recall_df,
        on=['Behavior', 'Filter Set', 'Training Data Count'],
        suffixes=('_precision', '_recall')
    )
    # behavior order
    if behavior_order:
        merged_df['Behavior'] = pd.Categorical(merged_df['Behavior'], categories=behavior_order, ordered=True)
    if keypoint_sets:
        merged_df['Filter Set'] = pd.Categorical(merged_df['Filter Set'], categories=keypoint_sets, ordered=True)
    # plotting
    precision_recall_plot = (
        p9.ggplot(merged_df, p9.aes(
            x='Value_recall', y='Value_precision', color='Filter Set', size='Training Data Count', shape='Behavior'
        )) +
        p9.geom_point(alpha=0.6) +  # uniform alpha
        p9.scale_x_continuous(limits=(0.25, 1), name='Recall') +
        p9.scale_y_continuous(limits=(0.5, 1), name='Precision') +
        p9.scale_color_brewer(type='qual', palette='Set1') +
        p9.scale_shape_discrete(name='Behaviors') +
        p9.scale_size_continuous(name='Training Data Count', range=(2, 10), trans='log10') +
        p9.labs(
            title=f'Precision vs. Recall by Keypoint Subset - {group_name}',
            x='Recall',
            y='Precision'
        ) +
        p9.theme_bw() +
        # Adjust figure properties for square plot, remove legend
        p9.theme(
            legend_position='none',
            plot_margin=0.05,  # small uniform margin
            figure_size=(8, 8)
        )
    )
    # Save the plot
    precision_recall_plot.save(
        f'/projects/kumar-lab/choij/cvpr_2024/behavior_exported_classifiers/outfiles/plots/precision_recall_by_keypoint_subset_{group_name}_colored.svg',
        width=8, height=8
    )

# plot for named and other keypoint sets
create_precision_recall_plot_colored(named_keypoint_sets, "Named keypoint sets", behavior_order)
create_precision_recall_plot_colored(other_keypoint_sets, "Other keypoint sets", behavior_order)
