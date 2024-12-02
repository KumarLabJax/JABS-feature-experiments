import os
import pandas as pd
import numpy as np
import plotnine as p9

# folder with all combined exported CSV trained outfiles
data_folder = '/projects/kumar-lab/choij/cvpr_2024/behavior_exported_classifiers/outfiles/'
# metrics for separate plots
metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']

# filter group sets
keypoint_set = 'keypoints'
segmentation_set = 'segmentation'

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


metric_data = []
# looping behaviors present in the folder
for filename in os.listdir(data_folder):
    if filename.endswith(".csv"):
        behavior = filename.replace(".csv", "")
        file_path = os.path.join(data_folder, filename)
        df = pd.read_csv(file_path)
        # set baselines separately for segmentation and keypoints
        baseline_values = {}
        for filter_set in [keypoint_set, segmentation_set]:
            baseline_df = df[(df['filter_set'] == filter_set) & (df['window_set'] == 'base')]
            baseline_values[filter_set] = {metric: baseline_df[metric].mean() for metric in metrics if not baseline_df.empty}
        for filter_set in [keypoint_set, segmentation_set]:  # only the chosen sets
            df_filter = df[df['filter_set'] == filter_set]
            for window_set in ['base', 'jabs', 'jaaba', 'jabs_and_fft']:
                window_df = df_filter[df_filter['window_set'] == window_set]
                if not window_df.empty:
                    for metric in metrics:
                        metric_value = window_df[metric].mean()
                        baseline_value = baseline_values[filter_set].get(metric, 0)
                        # Append with window_set included
                        metric_data.append({
                            'Behavior': behavior,
                            'Filter Set': filter_set,
                            'Metric': metric,
                            'Value': metric_value,
                            'Offset': metric_value - baseline_value,
                            'Training Data Count': training_data_counts.get(behavior, 0),
                            'Window Set': window_set
                        })


metric_df = pd.DataFrame(metric_data)
# plotting code
def create_separate_offset_plots(group_name, behavior_order=None):
    for metric in metrics:
        for filter_set in [keypoint_set, segmentation_set]:  # Separate for each set
            metric_df_filtered = metric_df[(metric_df['Metric'] == metric) & (metric_df['Filter Set'] == filter_set)]
            if behavior_order:
                metric_df_filtered['Behavior'] = pd.Categorical(metric_df_filtered['Behavior'], categories=behavior_order, ordered=True)
            if metric_df_filtered.empty:
                print(f"No valid data available for {metric} in {filter_set}. Skipping plot.")
                continue
            color_map = {
                f'{filter_set}_base': '#c5b0d5' if filter_set == 'keypoints' else '#98df8a',
                f'{filter_set}_jabs': '#9467bd' if filter_set == 'keypoints' else '#2ca02c',
                f'{filter_set}_jaaba': '#7b4173' if filter_set == 'keypoints' else '#228b22',
                f'{filter_set}_jabs_and_fft': '#6a0dad' if filter_set == 'keypoints' else '#006400'
            }
            metric_df_filtered['Combination'] = metric_df_filtered['Filter Set'] + "_" + metric_df_filtered['Window Set']
            try:
                offset_plot = (
                    p9.ggplot(metric_df_filtered, p9.aes(x='Behavior', y='Offset', fill='Combination')) +
                    p9.geom_bar(stat='identity', position='dodge') +
                    p9.geom_hline(yintercept=0, color='blue', linetype='dashed') +
                    p9.scale_fill_manual(values=color_map) +  
                    p9.scale_y_continuous(breaks=np.arange(-0.1, 0.4, 0.1)) + 
                    p9.labs(title=f'Average {metric.capitalize()} Offset from Baseline - {filter_set.capitalize()} ({group_name})', 
                            x='Behavior', y='Average Offset') +
                    p9.ylim(-0.1, 0.4) +
                    p9.theme_bw() +
                    p9.theme(legend_position="right", axis_text_x=p9.element_text(size=12), axis_text_y=p9.element_text(size=12))
                )
                offset_plot.save(f'/projects/kumar-lab/choij/cvpr_2024/behavior_exported_classifiers/outfiles/plots/average_{metric}_offsets_{filter_set}_{group_name}.svg', width=8, height=4)
            except Exception as e:
                print(f"Error while plotting average offset for metric {metric} in {filter_set}: {e}")

# function for the plots
create_separate_offset_plots("Separate Offsets", behavior_order)
