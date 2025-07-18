"""
Plot all behaviors for both keypoint and segmentation sets, with base as baseline.
"""
import os
import pandas as pd
import numpy as np
import plotnine as p9
from plotting_config import DATA_FOLDER, METRICS, BEHAVIOR_ORDER, TRAINING_DATA_COUNTS
from plotting_utils import load_behavior_metrics
import argparse

# filter group sets
KEYPOINT_SET = 'keypoints'
SEGMENTATION_SET = 'segmentation'

# Use the imported function to load the results for both keypoint and segmentation sets, for all window sets
metric_df = load_behavior_metrics(
    DATA_FOLDER,
    METRICS,
    [KEYPOINT_SET, SEGMENTATION_SET],
    TRAINING_DATA_COUNTS
)

# plotting code
def create_separate_offset_plots(group_name, output_dir, behavior_order=None):
    """
    Create plots for all behaviors for both keypoint and segmentation sets, with base as baseline.
    
    Inputs:
        group_name: str, name of the group to plot
        output_dir: str, directory to save the plots
        behavior_order: list, order of the behaviors to plot

    Outputs:
        Plots saved to output_dir
    """
    for metric in METRICS:
        for filter_set in [KEYPOINT_SET, SEGMENTATION_SET]:  # Separate for each set
            # Only plot for window sets that are not 'base'
            metric_df_filtered = metric_df[(metric_df['Metric'] == metric) & (metric_df['Filter Set'] == filter_set) & (metric_df['Window Set'] != 'base')]
            if behavior_order:
                metric_df_filtered['Behavior'] = pd.Categorical(metric_df_filtered['Behavior'], categories=behavior_order, ordered=True)
            if metric_df_filtered.empty:
                print(f"No valid data available for {metric} in {filter_set}. Skipping plot.")
                continue
            color_map = {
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
                out_path = os.path.join(output_dir, f'average_{metric}_offsets_{filter_set}_{group_name}.svg')
                offset_plot.save(out_path, width=8, height=4)
            except Exception as e:
                print(f"Error while plotting average offset for metric {metric} in {filter_set}: {e}")

# function for the plots
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot separate offsets for keypoint and segmentation sets.")
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Directory to save output plots')
    args = parser.parse_args()
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    metric_df = load_behavior_metrics(
        DATA_FOLDER,
        METRICS,
        [KEYPOINT_SET, SEGMENTATION_SET],
        TRAINING_DATA_COUNTS
    )
    create_separate_offset_plots("Separate Offsets", output_dir, BEHAVIOR_ORDER)
