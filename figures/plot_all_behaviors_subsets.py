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

# Common theme similar to compare-datasets-maze.py
COMMON_THEME = p9.theme_bw() + p9.theme(
    panel_border=p9.element_rect(color='black', size=1),
    panel_grid_major=p9.element_line(color='grey', alpha=0.3),
    panel_grid_minor=p9.element_blank()
)

# Pastel palette from ColorBrewer Pastel1 and Pastel2 only
PASTEL1 = [
    '#8DD3C7', '#FFFFB3', '#BEBADA', '#FB8072', '#80B1D3', '#FDB462', '#B3DE69', '#FCCDE5', '#D9D9D9', '#BC80BD', '#CCEBC5', '#FFED6F'
]
PASTEL2 = [
    '#66C2A5', '#FC8D62', '#8DA0CB', '#E78AC3', '#A6D854', '#FFD92F', '#E5C494', '#B3B3B3'
]
PASTEL_PALETTE = PASTEL1 + PASTEL2

# Helper to darken a hex color by a factor (0-1). Lower factor -> darker
def darken_hex(hex_color, factor=0.85):
    c = hex_color.lstrip('#')
    if len(c) != 6:
        return hex_color
    try:
        r = int(c[0:2], 16)
        g = int(c[2:4], 16)
        b = int(c[4:6], 16)
    except ValueError:
        return hex_color
    r = max(0, min(255, int(r * factor)))
    g = max(0, min(255, int(g * factor)))
    b = max(0, min(255, int(b * factor)))
    return f"#{r:02X}{g:02X}{b:02X}"

# Build a consistent color map for all filter sets across all plots
_all_filter_set_keys = list(dict.fromkeys(NAMED_KEYPOINT_SETS + OTHER_KEYPOINT_SETS))
_all_filter_set_displays = [FILTER_SET_DISPLAY_NAMES.get(fs, fs) for fs in _all_filter_set_keys]
# Reserve specific pastel colors for All Keypoints and Segmentation (bolder palette)
_reserved_colors = {
    'All Keypoints': '#80B1D3',  # Set3 blue
    'Segmentation': '#FB8072',   # Set3 coral/pink
}
COLOR_MAP = {}
for name, color in _reserved_colors.items():
    if name in _all_filter_set_displays:
        COLOR_MAP[name] = color
# Assign remaining colors without repetition from pastel palette
_remaining_colors = [c for c in PASTEL_PALETTE if c not in _reserved_colors.values()]
_color_idx = 0
for name in _all_filter_set_displays:
    if name not in COLOR_MAP:
        if _color_idx < len(_remaining_colors):
            COLOR_MAP[name] = _remaining_colors[_color_idx]
            _color_idx += 1
        else:
            COLOR_MAP[name] = '#CCCCCC'  # neutral fallback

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
            p9.scale_fill_manual(values=COLOR_MAP, name='Filter Sets') + 
            p9.labs(
                title=f'{metric.capitalize()} Values by Behavior - {group_name}',
                x='',  # Remove x-axis label
                y=f'{metric.capitalize()} Value'
            ) +
            p9.facet_wrap('~ Behavior', scales='free_x', labeller=p9.labeller(Behavior=lambda x: BEHAVIOR_DISPLAY_NAMES.get(x, x))) +
            p9.ylim(0, 1) +  # y-axis limits for metric values (0 to 1)
            COMMON_THEME + p9.theme(axis_text_x=p9.element_blank(), axis_text_y=p9.element_text(size=12), legend_position='bottom')
        )
        out_path = os.path.join(output_dir, f'{metric}_values_by_keypoint_subset_{group_name}.svg')
        offset_plot.save(out_path, width=8, height=8)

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
                p9.scale_fill_manual(values=COLOR_MAP, name='Filter Sets') + 
                p9.labs(
                    title=f'{metric.capitalize()} Relative to Segmentation by Behavior - {group_name}',
                    x='',  # Remove x-axis label
                    y=f'{metric.capitalize()} Difference from Segmentation'
                ) +
                p9.facet_wrap('~ Behavior', scales='free_x', labeller=p9.labeller(Behavior=lambda x: BEHAVIOR_DISPLAY_NAMES.get(x, x))                ) +
                COMMON_THEME + p9.theme(axis_text_x=p9.element_blank(), axis_text_y=p9.element_text(size=12), legend_position='bottom')
            )
            relative_path = os.path.join(output_dir, f'{metric}_relative_to_segmentation_{group_name}.svg')
            relative_plot.save(relative_path, width=8, height=8)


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
    
    # Save the filtered metrics dataframe for reference
    metrics_csv_path = os.path.join(output_dir, 'metric_df_jabs_and_fft.csv')
    df_to_save = metric_df.drop(columns=['Offset', 'Window Set'], errors='ignore')
    df_to_save.to_csv(metrics_csv_path, index=False)
    
    create_plots_for_filter_sets(NAMED_KEYPOINT_SETS, "named", output_dir, BEHAVIOR_ORDER)
    create_plots_for_filter_sets(OTHER_KEYPOINT_SETS, "other", output_dir, BEHAVIOR_ORDER)

