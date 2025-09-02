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
    '#8DD3C7', '#FDD49E', '#BEBADA', '#FB8072', '#80B1D3', '#FDB462', '#B3DE69', '#FCCDE5', '#D9D9D9', '#BC80BD', '#CCEBC5', '#FDAE6B'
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
        
        # Enforce preferred order for filter sets using the current group list
        preferred_display_order = [FILTER_SET_DISPLAY_NAMES.get(fs, fs) for fs in filter_sets]
        metric_df_filtered['Filter Set Display'] = pd.Categorical(
            metric_df_filtered['Filter Set Display'], categories=preferred_display_order, ordered=True
        )
        
        # Set categorical order
        if behavior_order:
            # First set order for raw behavior names
            metric_df_filtered['Behavior'] = pd.Categorical(metric_df_filtered['Behavior'], categories=behavior_order, ordered=True)
            # Then map the order to display names
            behavior_display_order = [BEHAVIOR_DISPLAY_NAMES.get(b, b) for b in behavior_order]
            metric_df_filtered['Behavior Display'] = pd.Categorical(metric_df_filtered['Behavior Display'], categories=behavior_display_order, ordered=True)
        metric_df_filtered['Filter Set'] = pd.Categorical(metric_df_filtered['Filter Set'], categories=filter_sets, ordered=True)
        
        # Sort by behavior display to ensure proper ordering
        metric_df_filtered = metric_df_filtered.sort_values('Behavior')
        
        # plotting code
        # Variant A: exclude segmentation entirely
        order_no_seg = [name for name in preferred_display_order if name != 'Segmentation']
        df_no_seg = metric_df_filtered[metric_df_filtered['Filter Set'] != 'segmentation'].copy()
        df_no_seg['Filter Set Display'] = pd.Categorical(df_no_seg['Filter Set Display'], categories=order_no_seg, ordered=True)
        color_map_no_seg = {name: COLOR_MAP.get(name, '#CCCCCC') for name in order_no_seg}
        
        bar_no_seg = (
            p9.ggplot(df_no_seg, p9.aes(x='Filter Set Display', y='Value', fill='Filter Set Display')) +
            p9.geom_bar(stat='identity') +
            p9.scale_fill_manual(values=[color_map_no_seg[n] for n in order_no_seg], limits=order_no_seg, name='Filter Sets') + 
            p9.labs(
                title=f'{metric.capitalize()} Values by Behavior (no segmentation) - {group_name}',
                x='',
                y=f'{metric.capitalize()} Value'
            ) +
            p9.facet_wrap('~ Behavior', scales='free_x', labeller=p9.labeller(Behavior=lambda x: BEHAVIOR_DISPLAY_NAMES.get(x, x))) +
            p9.ylim(0, 1) +
            COMMON_THEME + p9.theme(axis_text_x=p9.element_blank(), axis_text_y=p9.element_text(size=12), legend_position='bottom')
        )
        out_path = os.path.join(output_dir, f'{metric}_values_by_keypoint_subset_{group_name}_no_seg.svg')
        bar_no_seg.save(out_path, width=8, height=8)
        
        # Ranked dot plot (no segmentation): per-behavior order from order_no_seg
        ranked_df_ns = (
            df_no_seg.groupby(['Behavior', 'Filter Set Display'], as_index=False)['Value']
            .mean()
        )
        ordered_frames_ns = []
        for behavior_name, sub in ranked_df_ns.groupby('Behavior'):
            y_order = [name for name in order_no_seg if name in set(sub['Filter Set Display'])]
            if 'All Keypoints' in y_order:
                y_order = [n for n in y_order if n != 'All Keypoints'] + ['All Keypoints']
            sub = sub.copy()
            sub['Filter Set Ordered'] = pd.Categorical(sub['Filter Set Display'], categories=y_order, ordered=True)
            ordered_frames_ns.append(sub)
        ranked_df_ns = pd.concat(ordered_frames_ns, ignore_index=True)
        ranked_no_seg = (
            p9.ggplot(ranked_df_ns, p9.aes(x='Value', y='Filter Set Ordered', color='Filter Set Display')) +
            p9.geom_segment(p9.aes(x=0, xend='Value', y='Filter Set Ordered', yend='Filter Set Ordered', color='Filter Set Display'), size=0.6) +
            p9.geom_point(size=2.5, alpha=0.95) +
            p9.scale_color_manual(values=[color_map_no_seg[n] for n in order_no_seg], limits=order_no_seg, name='Filter Sets') +
            p9.scale_x_continuous(limits=(0, 1)) +
            p9.labs(
                title='Ranked Filter Set Performance by Behavior (no segmentation)',
                x=f'{metric.capitalize()} Value',
                y=''
            ) +
            p9.facet_wrap('~ Behavior', scales='free_y', ncol=1, labeller=p9.labeller(Behavior=lambda x: BEHAVIOR_DISPLAY_NAMES.get(x, x))) +
            COMMON_THEME + p9.theme(legend_position='bottom', axis_text_y=p9.element_text(size=10), panel_grid_major_y=p9.element_blank(), panel_grid_minor_y=p9.element_blank())
        )
        ranked_out_path_ns = os.path.join(output_dir, f'{metric}_ranked_dot_by_behavior_{group_name}_no_seg.svg')
        ranked_no_seg.save(ranked_out_path_ns, width=5.5, height=10)
        
        # Variant B: include segmentation, grey out others
        order_with_seg = preferred_display_order
        df_with_seg = metric_df_filtered.copy()
        df_with_seg['Filter Set Display'] = pd.Categorical(df_with_seg['Filter Set Display'], categories=order_with_seg, ordered=True)
        highlight_map = {name: (COLOR_MAP.get(name, '#CCCCCC') if name == 'Segmentation' else '#B3B3B3') for name in order_with_seg}
        
        bar_seg_hl = (
            p9.ggplot(df_with_seg, p9.aes(x='Filter Set Display', y='Value', fill='Filter Set Display')) +
            p9.geom_bar(stat='identity') +
            p9.scale_fill_manual(values=[highlight_map[n] for n in order_with_seg], limits=order_with_seg, name='Filter Sets') + 
            p9.labs(
                title=f'{metric.capitalize()} Values by Behavior (segmentation highlighted) - {group_name}',
                x='',
                y=f'{metric.capitalize()} Value'
            ) +
            p9.facet_wrap('~ Behavior', scales='free_x', labeller=p9.labeller(Behavior=lambda x: BEHAVIOR_DISPLAY_NAMES.get(x, x))) +
            p9.ylim(0, 1) +
            COMMON_THEME + p9.theme(axis_text_x=p9.element_blank(), axis_text_y=p9.element_text(size=12), legend_position='bottom')
        )
        out_path_hl = os.path.join(output_dir, f'{metric}_values_by_keypoint_subset_{group_name}_seg_highlighted.svg')
        bar_seg_hl.save(out_path_hl, width=8, height=8)
        
        ranked_df_hl = (
            df_with_seg.groupby(['Behavior', 'Filter Set Display'], as_index=False)['Value']
            .mean()
        )
        ordered_frames_hl = []
        for behavior_name, sub in ranked_df_hl.groupby('Behavior'):
            y_order = [name for name in order_with_seg if name in set(sub['Filter Set Display'])]
            if 'All Keypoints' in y_order:
                y_order = [n for n in y_order if n != 'All Keypoints'] + ['All Keypoints']
            sub = sub.copy()
            sub['Filter Set Ordered'] = pd.Categorical(sub['Filter Set Display'], categories=y_order, ordered=True)
            ordered_frames_hl.append(sub)
        ranked_df_hl = pd.concat(ordered_frames_hl, ignore_index=True)
        ranked_seg_hl = (
            p9.ggplot(ranked_df_hl, p9.aes(x='Value', y='Filter Set Ordered', color='Filter Set Display')) +
            p9.geom_segment(p9.aes(x=0, xend='Value', y='Filter Set Ordered', yend='Filter Set Ordered', color='Filter Set Display'), size=0.6) +
            p9.geom_point(size=2.5, alpha=0.95) +
            p9.scale_color_manual(values=[highlight_map[n] for n in order_with_seg], limits=order_with_seg, name='Filter Sets') +
            p9.scale_x_continuous(limits=(0, 1)) +
            p9.labs(
                title='Ranked Filter Set Performance by Behavior (segmentation highlighted)',
                x=f'{metric.capitalize()} Value',
                y=''
            ) +
            p9.facet_wrap('~ Behavior', scales='free_y', ncol=1, labeller=p9.labeller(Behavior=lambda x: BEHAVIOR_DISPLAY_NAMES.get(x, x))) +
            COMMON_THEME + p9.theme(legend_position='bottom', axis_text_y=p9.element_text(size=10), panel_grid_major_y=p9.element_blank(), panel_grid_minor_y=p9.element_blank())
        )
        ranked_out_path_hl = os.path.join(output_dir, f'{metric}_ranked_dot_by_behavior_{group_name}_seg_highlighted.svg')
        ranked_seg_hl.save(ranked_out_path_hl, width=5.5, height=10)
        
        # Variant C: include segmentation with normal colors (original scheme)
        order_norm = preferred_display_order
        df_norm = metric_df_filtered.copy()
        df_norm['Filter Set Display'] = pd.Categorical(df_norm['Filter Set Display'], categories=order_norm, ordered=True)
        
        bar_norm = (
            p9.ggplot(df_norm, p9.aes(x='Filter Set Display', y='Value', fill='Filter Set Display')) +
            p9.geom_bar(stat='identity') +
            p9.scale_fill_manual(values=[COLOR_MAP[n] for n in order_norm], limits=order_norm, name='Filter Sets') + 
            p9.labs(
                title=f'{metric.capitalize()} Values by Behavior (with segmentation) - {group_name}',
                x='',
                y=f'{metric.capitalize()} Value'
            ) +
            p9.facet_wrap('~ Behavior', scales='free_x', labeller=p9.labeller(Behavior=lambda x: BEHAVIOR_DISPLAY_NAMES.get(x, x))) +
            p9.ylim(0, 1) +
            COMMON_THEME + p9.theme(axis_text_x=p9.element_blank(), axis_text_y=p9.element_text(size=12), legend_position='bottom')
        )
        out_path_norm = os.path.join(output_dir, f'{metric}_values_by_keypoint_subset_{group_name}_with_seg.svg')
        bar_norm.save(out_path_norm, width=8, height=8)
        
        ranked_df_norm = (
            df_norm.groupby(['Behavior', 'Filter Set Display'], as_index=False)['Value']
            .mean()
        )
        ordered_frames_norm = []
        for behavior_name, sub in ranked_df_norm.groupby('Behavior'):
            y_order = [name for name in order_norm if name in set(sub['Filter Set Display'])]
            if 'All Keypoints' in y_order:
                y_order = [n for n in y_order if n != 'All Keypoints'] + ['All Keypoints']
            sub = sub.copy()
            sub['Filter Set Ordered'] = pd.Categorical(sub['Filter Set Display'], categories=y_order, ordered=True)
            ordered_frames_norm.append(sub)
        ranked_df_norm = pd.concat(ordered_frames_norm, ignore_index=True)
        ranked_norm = (
            p9.ggplot(ranked_df_norm, p9.aes(x='Value', y='Filter Set Ordered', color='Filter Set Display')) +
            p9.geom_segment(p9.aes(x=0, xend='Value', y='Filter Set Ordered', yend='Filter Set Ordered', color='Filter Set Display'), size=0.6) +
            p9.geom_point(size=2.5, alpha=0.95) +
            p9.scale_color_manual(values=[COLOR_MAP[n] for n in order_norm], limits=order_norm, name='Filter Sets') +
            p9.scale_x_continuous(limits=(0, 1)) +
            p9.labs(
                title='Ranked Filter Set Performance by Behavior (with segmentation)',
                x=f'{metric.capitalize()} Value',
                y=''
            ) +
            p9.facet_wrap('~ Behavior', scales='free_y', ncol=1, labeller=p9.labeller(Behavior=lambda x: BEHAVIOR_DISPLAY_NAMES.get(x, x))) +
            COMMON_THEME + p9.theme(legend_position='bottom', axis_text_y=p9.element_text(size=10), panel_grid_major_y=p9.element_blank(), panel_grid_minor_y=p9.element_blank())
        )
        ranked_out_path_norm = os.path.join(output_dir, f'{metric}_ranked_dot_by_behavior_{group_name}_with_seg.svg')
        ranked_norm.save(ranked_out_path_norm, width=5.5, height=10)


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

