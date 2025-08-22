"""
Plot all behaviors for both keypoint and segmentation sets, with base as baseline.
"""
import os
import pandas as pd
import numpy as np
import plotnine as p9
from plotting_config import DATA_FOLDER, METRICS, BEHAVIOR_ORDER, TRAINING_DATA_COUNTS
from plotting_utils import (load_behavior_metrics, get_color_map, filter_and_prepare_data, 
                          create_base_plot, create_faceted_plot)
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
def create_separate_offset_plots(output_dir, behavior_order=None):
    """
    Create plots for all behaviors for both keypoint and segmentation sets, with base as baseline.
    
    Inputs:
        output_dir: str, directory to save the plots
        behavior_order: list, order of the behaviors to plot

    Outputs:
        Plots saved to output_dir
    """
    for metric in METRICS:
        for filter_set in [KEYPOINT_SET, SEGMENTATION_SET]:
            # Filter data for this metric and filter set, excluding base and jabs_and_fft
            metric_df_filtered = metric_df[(metric_df['Metric'] == metric)]
            data = filter_and_prepare_data(
                metric_df_filtered, filter_set, behavior_order, 
                exclude_window_sets=['base', 'jabs_and_fft']
            )
            
            if data.empty:
                print(f"No valid data available for {metric} in {filter_set}. Skipping plot.")
                continue
            
            color_map = get_color_map(filter_set)
            
            try:
                plot = create_base_plot(
                    data, 'Behavior', 'Offset', 'Combination', color_map,
                    title=f'Average {metric.capitalize()} Offset from Baseline - {filter_set.capitalize()}',
                    y_label='Average Offset',
                    y_limits=(-0.1, 0.4),
                    y_breaks=np.arange(-0.1, 0.4, 0.1),
                    add_hline=True
                )
                out_path = os.path.join(output_dir, f'average_{metric}_offsets_{filter_set}.svg')
                plot.save(out_path, width=8, height=4)
            except Exception as e:
                print(f"Error while plotting average offset for metric {metric} in {filter_set}: {e}")

def create_separate_absolute_plots(output_dir, behavior_order=None):
    """
    Create plots for all behaviors for both keypoint and segmentation sets showing absolute values.
    
    Inputs:
        output_dir: str, directory to save the plots
        behavior_order: list, order of the behaviors to plot

    Outputs:
        Plots saved to output_dir
    """
    for metric in METRICS:
        for filter_set in [KEYPOINT_SET, SEGMENTATION_SET]:
            # Filter data for this metric and filter set, excluding only jabs_and_fft
            metric_df_filtered = metric_df[(metric_df['Metric'] == metric)]
            data = filter_and_prepare_data(
                metric_df_filtered, filter_set, behavior_order, 
                exclude_window_sets=['jabs_and_fft']
            )
            
            if data.empty:
                print(f"No valid data available for {metric} in {filter_set}. Skipping plot.")
                continue
            
            color_map = get_color_map(filter_set)
            
            try:
                plot = create_base_plot(
                    data, 'Behavior', 'Value', 'Combination', color_map,
                    title=f'Absolute {metric.capitalize()} Values - {filter_set.capitalize()}',
                    y_label=f'{metric.capitalize()}',
                    y_limits=(0.0, 1.0),
                    y_breaks=np.arange(0.0, 1.1, 0.1),
                    add_hline=False
                )
                out_path = os.path.join(output_dir, f'absolute_{metric}_values_{filter_set}.svg')
                plot.save(out_path, width=8, height=4)
            except Exception as e:
                print(f"Error while plotting absolute values for metric {metric} in {filter_set}: {e}")

def create_faceted_offset_plots(output_dir, behavior_order=None):
    """
    Create faceted plots for all behaviors for both keypoint and segmentation sets, with base as baseline.
    All metrics are shown in different panels within the same plot.
    
    Inputs:
        output_dir: str, directory to save the plots
        behavior_order: list, order of the behaviors to plot

    Outputs:
        Plots saved to output_dir
    """
    for filter_set in [KEYPOINT_SET, SEGMENTATION_SET]:
        # Filter data for this filter set, excluding base and jabs_and_fft
        data = filter_and_prepare_data(
            metric_df, filter_set, behavior_order, 
            exclude_window_sets=['base', 'jabs_and_fft']
        )
        
        if data.empty:
            print(f"No valid data available for {filter_set}. Skipping plot.")
            continue
        
        color_map = get_color_map(filter_set)
        
        try:
            plot = create_faceted_plot(
                data, 'Behavior', 'Offset', 'Combination', color_map,
                title=f'Average Metric Offsets from Baseline - {filter_set.capitalize()}',
                y_label='Average Offset',
                y_limits=(-0.1, 0.4),
                y_breaks=np.arange(-0.1, 0.4, 0.1),
                add_hline=True
            )
            out_path = os.path.join(output_dir, f'faceted_offsets_{filter_set}.svg')
            plot.save(out_path, width=12, height=8)
        except Exception as e:
            print(f"Error while plotting faceted offsets for {filter_set}: {e}")

def create_faceted_absolute_plots(output_dir, behavior_order=None):
    """
    Create faceted plots for all behaviors for both keypoint and segmentation sets showing absolute values.
    All metrics are shown in different panels within the same plot.
    
    Inputs:
        output_dir: str, directory to save the plots
        behavior_order: list, order of the behaviors to plot

    Outputs:
        Plots saved to output_dir
    """
    for filter_set in [KEYPOINT_SET, SEGMENTATION_SET]:
        # Filter data for this filter set, excluding only jabs_and_fft
        data = filter_and_prepare_data(
            metric_df, filter_set, behavior_order, 
            exclude_window_sets=['jabs_and_fft']
        )
        
        if data.empty:
            print(f"No valid data available for {filter_set}. Skipping plot.")
            continue
        
        color_map = get_color_map(filter_set)
        
        try:
            plot = create_faceted_plot(
                data, 'Behavior', 'Value', 'Combination', color_map,
                title=f'Absolute Metric Values - {filter_set.capitalize()}',
                y_label='Metric Value',
                y_limits=(0.0, 1.0),
                y_breaks=np.arange(0.0, 1.1, 0.1),
                add_hline=False
            )
            out_path = os.path.join(output_dir, f'faceted_absolute_{filter_set}.svg')
            plot.save(out_path, width=12, height=8)
        except Exception as e:
            print(f"Error while plotting faceted absolute values for {filter_set}: {e}")

# function for the plots
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot separate offsets and absolute values for keypoint and segmentation sets.")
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
    
    # Create offset plots
    create_separate_offset_plots(output_dir, BEHAVIOR_ORDER)
    
    # Create absolute value plots
    create_separate_absolute_plots(output_dir, BEHAVIOR_ORDER)
    
    # Create faceted plots
    create_faceted_offset_plots(output_dir, BEHAVIOR_ORDER)
    create_faceted_absolute_plots(output_dir, BEHAVIOR_ORDER)
