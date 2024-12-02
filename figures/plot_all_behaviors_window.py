import os
import pandas as pd
import numpy as np
import plotnine as p9

# Folder containing all combined exported CSV trained outfiles
data_folder = '/projects/kumar-lab/choij/cvpr_2024/behavior_exported_classifiers/outfiles/'

# Metrics for separate plots
metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']

# Different filter group sets
keypoint_set = 'keypoints'
segmentation_set = 'segmentation'

# Order to plot behaviors
behavior_order = [
    "rearing_supported", "rearing_unsupported", "scratch", 
    "left_turn", "right_turn", "Supported", "Unsupported", 
    "grooming"
]

# Hard-coded training data counts for each behavior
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

# List to store data for plotting
metric_data = []

# Loop through each CSV file in the folder
for filename in os.listdir(data_folder):
    if filename.endswith(".csv"):
        behavior = filename.replace(".csv", "")
        file_path = os.path.join(data_folder, filename)
        df = pd.read_csv(file_path)
        # Calculate baseline for the segmentation set and 'jabs_and_fft' window set
        baseline_df = df[(df['filter_set'] == segmentation_set) & (df['window_set'] == 'jabs_and_fft')]
        baseline_values = {metric: baseline_df[metric].mean() for metric in metrics if not baseline_df.empty}
        # Loop over filter sets and window sets for mean values
        for filter_set in [keypoint_set, segmentation_set]:
            df_filter = df[df['filter_set'] == filter_set]
            for window_set in ['base', 'jabs', 'jaaba', 'jabs_and_fft']:
                window_df = df_filter[df_filter['window_set'] == window_set]
                if not window_df.empty:
                    for metric in metrics:
                        metric_value = window_df[metric].mean()
                        baseline_value = baseline_values.get(metric, 0)
                        # Append data for each window set
                        metric_data.append({
                            'Behavior': behavior,
                            'Filter Set': filter_set,
                            'Metric': metric,
                            'Value': metric_value,
                            'Offset': metric_value - baseline_value,
                            'Training Data Count': training_data_counts.get(behavior, 0),
                            'Window Set': window_set
                        })


# Convert the list of data to a DataFrame
metric_df = pd.DataFrame(metric_data)

# Function to create plots with custom color shades
def create_plots_with_custom_shades(group_name, behavior_order=None):
    for metric in metrics:
        metric_df_filtered = metric_df[metric_df['Metric'] == metric]
        # Order behaviors if specified
        if behavior_order:
            metric_df_filtered['Behavior'] = pd.Categorical(metric_df_filtered['Behavior'], categories=behavior_order, ordered=True)
        # Skip if no data for the metric
        if metric_df_filtered.empty:
            print(f"No valid data available for {metric}. Skipping plot.")
            continue
        # Custom colors for each combination of filter set and window set
        color_map = {
            'keypoints_base': '#c5b0d5',
            'keypoints_jabs': '#9467bd',
            'keypoints_jaaba': '#7b4173',
            'keypoints_jabs_and_fft': '#6a0dad',
            'segmentation_base': '#98df8a',
            'segmentation_jabs': '#2ca02c',
            'segmentation_jaaba': '#228b22',
            'segmentation_jabs_and_fft': '#006400'
        }
        # Combine filter and window set for unique keys
        metric_df_filtered['Combination'] = metric_df_filtered['Filter Set'] + "_" + metric_df_filtered['Window Set']
        # Map color based on combination
        metric_df_filtered['Color'] = metric_df_filtered['Combination'].apply(
            lambda comb: color_map.get(comb, '#000000')  # Black if not found in color_map
        )
        # Plot: Absolute Metric Values
        try:
            absolute_plot = (
                p9.ggplot(metric_df_filtered, p9.aes(x='Training Data Count', y='Value', shape='Behavior', color='Color')) +
                p9.geom_point(size=3, alpha=0.7) +
                p9.scale_x_log10() +
                p9.ylim(0, 1) +
                p9.labs(title=f'Absolute {metric.capitalize()} Values by Keypoint Set and Window Set - {group_name}', 
                        x='Training Data Amount (log scale)', y='Metric Value') +
                p9.scale_color_identity() +
                p9.scale_shape_discrete(name='Behaviors') +
                p9.theme(axis_text_y=p9.element_text(size=10)) +
                p9.theme_bw()
            )
            absolute_plot.save(f'/projects/kumar-lab/choij/cvpr_2024/behavior_exported_classifiers/outfiles/plots/absolute_{metric}_values_by_keypoint_and_windows_{group_name}.svg', width=8, height=8)
        except Exception as e:
            print(f"Error while plotting absolute metric values for metric {metric}: {e}")

# Execute the function with the provided group name and behavior order
create_plots_with_custom_shades("Keypoints and Segmentation with Shades", behavior_order)
