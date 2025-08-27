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
from plotting_config import DATA_FOLDER, METRICS, NAMED_KEYPOINT_SETS, OTHER_KEYPOINT_SETS, BEHAVIOR_ORDER, TRAINING_DATA_COUNTS, FILTER_SET_DISPLAY_NAMES, BEHAVIOR_DISPLAY_NAMES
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
        
        # Remove rows with missing values
        metric_df_filtered = metric_df_filtered.dropna(subset=['Value'])
        
        # Skip if no data after filtering
        if len(metric_df_filtered) == 0:
            print(f"Warning: No data available for {metric} with filter sets {filter_sets}")
            continue
            
        # Add display names for filter sets and behaviors
        metric_df_filtered['Filter Set Display'] = metric_df_filtered['Filter Set'].map(FILTER_SET_DISPLAY_NAMES)
        metric_df_filtered['Behavior Display'] = metric_df_filtered['Behavior'].map(BEHAVIOR_DISPLAY_NAMES)
        
        # Set categorical order
        if behavior_order:
            # First set order for raw behavior names
            metric_df_filtered['Behavior'] = pd.Categorical(metric_df_filtered['Behavior'], categories=behavior_order, ordered=True)
            # Then map the order to display names
            behavior_display_order = [BEHAVIOR_DISPLAY_NAMES.get(b, b) for b in behavior_order]
            metric_df_filtered['Behavior Display'] = pd.Categorical(metric_df_filtered['Behavior Display'], categories=behavior_display_order, ordered=True)
        metric_df_filtered['Filter Set'] = pd.Categorical(metric_df_filtered['Filter Set'], categories=filter_sets, ordered=True)
        
        # Sort by behavior display to ensure proper ordering
        metric_df_filtered = metric_df_filtered.sort_values('Behavior Display')
        
        # plotting code
        offset_plot = (
            p9.ggplot(metric_df_filtered, p9.aes(x='Filter Set Display', y='Value', fill='Filter Set Display')) +
            p9.geom_bar(stat='identity') +
            p9.scale_fill_brewer(type='qual', palette='Set2', name='Filter Sets') + 
            p9.labs(
                title=f'{metric.capitalize()} Values by Behavior - {group_name}',
                x='',  # Remove x-axis label
                y=f'{metric.capitalize()} Value'
            ) +
            p9.facet_wrap('~ Behavior', scales='free_x', labeller=p9.labeller(Behavior=lambda x: BEHAVIOR_DISPLAY_NAMES.get(x, x))) +
            p9.ylim(0, 1) +  # y-axis limits for metric values (0 to 1)
            p9.theme_bw() +
            p9.theme(
                axis_text_x=p9.element_blank(),  # Remove x-axis text
                axis_ticks_major_x=p9.element_blank(),  # Remove x-axis ticks
                strip_text=p9.element_text(size=12)
            )
        )
        out_path = os.path.join(output_dir, f'{metric}_values_by_keypoint_subset_{group_name}.svg')
        offset_plot.save(out_path, width=11, height=8)

        # Also create relative plots compared to segmentation baseline
        # Calculate offset from segmentation for each behavior
        segmentation_baseline = metric_df_filtered[metric_df_filtered['Filter Set'] == 'segmentation']
        if len(segmentation_baseline) > 0:
            relative_data = []
            for behavior in metric_df_filtered['Behavior'].unique():
                behavior_data = metric_df_filtered[metric_df_filtered['Behavior'] == behavior]
                seg_baseline = segmentation_baseline[segmentation_baseline['Behavior'] == behavior]['Value'].iloc[0] if len(segmentation_baseline[segmentation_baseline['Behavior'] == behavior]) > 0 else 0
                
                for _, row in behavior_data.iterrows():
                    relative_data.append({
                        'Behavior': row['Behavior'],
                        'Behavior Display': row['Behavior Display'],
                        'Filter Set': row['Filter Set'],
                        'Filter Set Display': row['Filter Set Display'],
                        'Relative to Segmentation': row['Value'] - seg_baseline
                    })
            
            relative_df = pd.DataFrame(relative_data)
            
            # Create relative plot
            relative_plot = (
                p9.ggplot(relative_df, p9.aes(x='Filter Set Display', y='Relative to Segmentation', fill='Filter Set Display')) +
                p9.geom_bar(stat='identity') +
                p9.geom_hline(yintercept=0, color='blue', linetype='dashed') +
                p9.scale_fill_brewer(type='qual', palette='Set2', name='Filter Sets') + 
                p9.labs(
                    title=f'{metric.capitalize()} Relative to Segmentation by Behavior - {group_name}',
                    x='',  # Remove x-axis label
                    y=f'{metric.capitalize()} Difference from Segmentation'
                ) +
                p9.facet_wrap('~ Behavior', scales='free_x', labeller=p9.labeller(Behavior=lambda x: BEHAVIOR_DISPLAY_NAMES.get(x, x))) +
                p9.theme_bw() +
                p9.theme(
                    axis_text_x=p9.element_blank(),  # Remove x-axis text
                    axis_ticks_major_x=p9.element_blank(),  # Remove x-axis ticks
                    strip_text=p9.element_text(size=12)
                )
            )
            relative_path = os.path.join(output_dir, f'{metric}_relative_to_segmentation_{group_name}.svg')
            relative_plot.save(relative_path, width=11, height=8)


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

