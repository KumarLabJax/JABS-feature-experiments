"""
Plots all behaviors for keypoint/segmentation subsets. Absolute values and offsets from baseline.

This script uses jabs_and_fft as the window set.

You can use any container that has plotnine installed.
"""

import argparse
import math
import os

import pandas as pd
import plotnine as p9

from plotting_config import (
    BEHAVIOR_DISPLAY_NAMES,
    BEHAVIOR_ORDER,
    DATA_FOLDER,
    FILTER_SET_DISPLAY_NAMES,
    METRICS,
    NAMED_KEYPOINT_SETS,
    OTHER_KEYPOINT_SETS,
    TRAINING_DATA_COUNTS,
)
from plotting_utils import load_behavior_metrics

# Common theme similar to compare-datasets-maze.py
COMMON_THEME = p9.theme_bw() + p9.theme(
    panel_border=p9.element_rect(color='black', size=1),
    panel_grid_major=p9.element_line(color='grey', alpha=0.3),
    panel_grid_minor=p9.element_blank(),
    text=p9.element_text(family='sans-serif')  # Enforce sans-serif font
)

# Pastel palette from ColorBrewer Pastel1 and Pastel2
PASTEL_PALETTE = [
    '#8DD3C7', '#FDD49E', '#BEBADA', '#FB8072', '#80B1D3', '#FDB462', '#B3DE69', '#FCCDE5', '#D9D9D9', '#BC80BD', '#CCEBC5', '#FDAE6B',
    '#66C2A5', '#FC8D62', '#8DA0CB', '#E78AC3', '#A6D854', '#FFD92F', '#E5C494', '#B3B3B3'
]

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


def split_behavior_label_3lines(label: str) -> str:
    r"""
    Split behavior label into exactly 3 centered lines.
    
    Examples:
    - "JABS Supported Rearing" -> "JABS\nSupported\nRearing"
    - "Scratch" -> "\nScratch\n"
    - "Left Turn" -> "\nLeft Turn\n" (kept on one line)
    """
    if not label:
        return '\n\n'
    
    # Special case: keep "Left Turn" and "Right Turn" on one line
    if label in ['Left Turn', 'Right Turn']:
        return f'\n{label}\n'
    
    words = label.split()
    
    if len(words) == 1:
        # Single word: center on middle line
        return f'\n{words[0]}\n'
    elif len(words) == 2:
        # Two words: one per line, empty third line
        return f'{words[0]}\n{words[1]}\n'
    elif len(words) == 3:
        # Three words: one per line
        return f'{words[0]}\n{words[1]}\n{words[2]}'
    else:
        # More than 3 words: try to balance across 3 lines
        # Put first word on line 1, last word on line 3, rest in middle
        first = words[0]
        last = words[-1]
        middle = ' '.join(words[1:-1])
        return f'{first}\n{middle}\n{last}'

# Use the imported function to load the results
metric_df = load_behavior_metrics(
    DATA_FOLDER,
    METRICS,
    NAMED_KEYPOINT_SETS + OTHER_KEYPOINT_SETS,
    TRAINING_DATA_COUNTS
)
# Only use rows with the desired window set
metric_df = metric_df[metric_df['Window Set'] == 'jabs_and_fft']

# New dot plot: one dot per keypoint set per behavior (no segmentation), per metric
def create_behavior_dot_plots(filter_sets, group_name, output_dir, behavior_order=None, jitter=False):
    """
    Create dot plots where X is behavior (categorical) and each keypoint set is a dot.

    - Single dot per behavior x keypoint set (averaged over repeats)
    - No segmentation included
    - Colors follow existing COLOR_MAP using display names
    - Optionally jitter dots horizontally to reduce overlap
    """
    # restrict to requested keypoint filter sets (exclude segmentation by contract)
    keypoint_filter_sets = [fs for fs in filter_sets if fs != 'segmentation']
    if len(keypoint_filter_sets) == 0:
        return

    # Helper: consistent color order for legend
    def _color_values(order_list, mapping):
        return [mapping[n] for n in order_list if n in mapping]

    for metric in METRICS:
        df = metric_df[(metric_df['Metric'] == metric) & (metric_df['Filter Set'].isin(keypoint_filter_sets))].copy()
        if df.empty:
            continue

        # drop NAs and ignore training count for aggregation
        df = df.dropna(subset=['Value'])

        # map display names
        df['Filter Set Display'] = df['Filter Set'].map(FILTER_SET_DISPLAY_NAMES)
        df['Behavior Display'] = df['Behavior'].map(BEHAVIOR_DISPLAY_NAMES)

        # order behaviors
        if behavior_order:
            df['Behavior'] = pd.Categorical(df['Behavior'], categories=behavior_order, ordered=True)
            behavior_display_order = [BEHAVIOR_DISPLAY_NAMES.get(b, b) for b in behavior_order]
            df['Behavior Display'] = pd.Categorical(df['Behavior Display'], categories=behavior_display_order, ordered=True)

        # order filter sets by provided order
        preferred_display_order = [FILTER_SET_DISPLAY_NAMES.get(fs, fs) for fs in keypoint_filter_sets]
        df['Filter Set Display'] = pd.Categorical(df['Filter Set Display'], categories=preferred_display_order, ordered=True)

        # aggregate means for dots (no error bars)
        sem_agg = (
            df.groupby(['Behavior', 'Behavior Display', 'Filter Set', 'Filter Set Display'], observed=True)['Value']
              .mean()
              .reset_index()
        )

        # color values
        color_vals = _color_values(preferred_display_order, COLOR_MAP)

        # build plot
        aesthetics = p9.aes(x='Behavior Display', y='Value', color='Filter Set Display')
        # Plot all dots on a single x position per behavior (no jitter or dodge)
        geom = p9.geom_point(size=3, alpha=0.95)

        plot = (
            p9.ggplot(sem_agg, aesthetics)
            + geom
            + p9.scale_color_manual(values=color_vals, limits=preferred_display_order, name='Keypoint Sets')
            + p9.scale_y_continuous(limits=(0, 1))
            + p9.labs(title=f'{metric.capitalize()} by Behavior - {group_name}', x='', y=f'{metric.capitalize()}')
            + COMMON_THEME
            + p9.theme(axis_text_x=p9.element_text(rotation=45, ha='right'), legend_position='bottom')
        )

        out_name = f'{metric}_dot_by_behavior_{group_name}_keypoints_only.svg'
        plot.save(os.path.join(output_dir, out_name), width=5, height=8)

# New improved bar plot function for no-seg plots
def create_improved_bar_plots_no_seg(filter_sets, group_name, output_dir, behavior_order=None):
    """
    Create improved bar plots for keypoint sets only (no segmentation).

    These plots have larger behavior labels and larger legends for better readability.
    """
    # Exclude segmentation
    keypoint_filter_sets = [fs for fs in filter_sets if fs != 'segmentation']
    if len(keypoint_filter_sets) == 0:
        return

    def color_values_for(order_list, mapping):
        return [mapping[n] for n in order_list if n in mapping]

    for metric in METRICS:
        df = metric_df[(metric_df['Metric'] == metric) & (metric_df['Filter Set'].isin(keypoint_filter_sets))].copy()
        if df.empty:
            continue

        # Remove rows with missing values
        df = df.dropna(subset=['Value'])

        # Add display names
        df['Filter Set Display'] = df['Filter Set'].map(FILTER_SET_DISPLAY_NAMES)
        df['Behavior Display'] = df['Behavior'].map(BEHAVIOR_DISPLAY_NAMES)

        # Set categorical order for behaviors
        if behavior_order:
            df['Behavior'] = pd.Categorical(df['Behavior'], categories=behavior_order, ordered=True)
            behavior_display_order = [BEHAVIOR_DISPLAY_NAMES.get(b, b) for b in behavior_order]
            df['Behavior Display'] = pd.Categorical(df['Behavior Display'], categories=behavior_display_order, ordered=True)

        # Order filter sets
        preferred_display_order = [FILTER_SET_DISPLAY_NAMES.get(fs, fs) for fs in keypoint_filter_sets]
        df['Filter Set Display'] = pd.Categorical(
            df['Filter Set Display'], categories=preferred_display_order, ordered=True
        )

        # Aggregate for bars
        if 'Std' in df.columns or 'Sem' in df.columns:
            df_agg = (
                df.groupby(['Behavior', 'Behavior Display', 'Filter Set', 'Filter Set Display'], observed=True)
                  .agg({'Value': 'mean', ('Std' if 'Std' in df.columns else 'Sem'): 'mean'})
                  .reset_index()
            )
        else:
            df_agg = (
                df.groupby(['Behavior', 'Behavior Display', 'Filter Set', 'Filter Set Display'], observed=True)
                  .agg({'Value': 'mean'})
                  .reset_index()
            )

        # Compute error bars if available
        err_col = 'Std' if 'Std' in df_agg.columns else ('Sem' if 'Sem' in df_agg.columns else None)
        if err_col:
            df_agg['ymin'] = (df_agg['Value'] - df_agg[err_col]).clip(lower=0, upper=1)
            df_agg['ymax'] = (df_agg['Value'] + df_agg[err_col]).clip(lower=0, upper=1)

        color_vals = color_values_for(preferred_display_order, COLOR_MAP)

        # Calculate number of unique behaviors and adjust layout
        n_behaviors = df_agg['Behavior Display'].nunique()
        n_rows = 1 if n_behaviors <= 5 else 2
        n_cols = math.ceil(n_behaviors / n_rows)
        
        # Publication-friendly sizing: target half-page width (~10 inches)
        # Ensure each facet still gets enough width without exceeding 11 inches total.
        plot_width = min(max(9.0, n_cols * 2.2), 11.0)
        plot_height = max(2.8, 2.5 * n_rows)  # reduced height (2/3 of original)

        # Create the plot with improved aesthetics
        plot = (
            p9.ggplot(df_agg, p9.aes(x='Filter Set Display', y='Value', fill='Filter Set Display')) +
            p9.geom_bar(stat='identity', width=0.7) +
            (p9.geom_errorbar(p9.aes(ymin='ymin', ymax='ymax'), width=0.2, size=0.5)
             if 'ymin' in df_agg.columns else p9.theme()) +
            p9.scale_fill_manual(values=color_vals, limits=preferred_display_order, name='Keypoint Sets') +
            p9.labs(
                title=f'{metric.capitalize()} Values by Behavior - {group_name.capitalize()} Keypoint Sets',
                x='',
                y=f'{metric.capitalize()} Value'
            ) +
            p9.facet_wrap(
                '~ Behavior',
                scales='free_x',
                nrow=n_rows,
                labeller=p9.labeller(
                    Behavior=lambda b: split_behavior_label_3lines(BEHAVIOR_DISPLAY_NAMES.get(b, b))
                )
            ) +
            p9.ylim(0, 1) +
            COMMON_THEME +
            p9.theme(
                figure_size=(plot_width, plot_height),
                axis_text_x=p9.element_blank(),  # No x-axis labels since we have a legend
                axis_text_y=p9.element_text(size=13),
                axis_title_y=p9.element_text(size=15),
                strip_text=p9.element_text(size=12, face='bold', margin={'t': 2, 'b': 2}, hjust=0.5),  # Smaller behavior titles, centered
                legend_title=p9.element_text(size=16, face='bold'),  # Bigger legend title
                legend_text=p9.element_text(size=14),  # Bigger legend text
                legend_position='bottom',
                plot_title=p9.element_text(size=18, face='bold', margin={'b': 6}),
                panel_spacing=0.04,  # tighter spacing between rows/columns
                panel_grid_major=p9.element_blank(),  # Remove grid lines
                panel_grid_minor=p9.element_blank()  # Remove grid lines
            )
        )

        out_name = f'{metric}_improved_bar_by_behavior_{group_name}_keypoints_only.svg'
        plot.save(os.path.join(output_dir, out_name), width=plot_width, height=plot_height)

# Combined bar plot function with named and unnamed in separate rows
def create_combined_bar_plots_no_seg(named_sets, unnamed_sets, output_dir, behavior_order=None):
    """
    Create combined bar plots with one row for named sets and one row for unnamed sets.

    These plots have larger behavior labels and larger legends for better readability.
    """
    # Exclude segmentation from both
    named_keypoint_sets = [fs for fs in named_sets if fs != 'segmentation']
    unnamed_keypoint_sets = [fs for fs in unnamed_sets if fs != 'segmentation']
    
    if len(named_keypoint_sets) == 0 and len(unnamed_keypoint_sets) == 0:
        return

    def color_values_for(order_list, mapping):
        return [mapping[n] for n in order_list if n in mapping]

    for metric in METRICS:
        # Get data for both groups
        named_df = metric_df[(metric_df['Metric'] == metric) & (metric_df['Filter Set'].isin(named_keypoint_sets))].copy()
        unnamed_df = metric_df[(metric_df['Metric'] == metric) & (metric_df['Filter Set'].isin(unnamed_keypoint_sets))].copy()
        
        if named_df.empty and unnamed_df.empty:
            continue

        frames = []
        for df, group_name, filter_sets in [(named_df, 'Named', named_keypoint_sets), 
                                             (unnamed_df, 'Unnamed', unnamed_keypoint_sets)]:
            if df.empty:
                continue
                
            # Remove rows with missing values
            df = df.dropna(subset=['Value'])

            # Add display names
            df['Filter Set Display'] = df['Filter Set'].map(FILTER_SET_DISPLAY_NAMES)
            df['Behavior Display'] = df['Behavior'].map(BEHAVIOR_DISPLAY_NAMES)
            df['Group'] = group_name

            # Set categorical order for behaviors
            if behavior_order:
                df['Behavior'] = pd.Categorical(df['Behavior'], categories=behavior_order, ordered=True)
                behavior_display_order = [BEHAVIOR_DISPLAY_NAMES.get(b, b) for b in behavior_order]
                df['Behavior Display'] = pd.Categorical(df['Behavior Display'], categories=behavior_display_order, ordered=True)

            # Order filter sets
            preferred_display_order = [FILTER_SET_DISPLAY_NAMES.get(fs, fs) for fs in filter_sets]
            df['Filter Set Display'] = pd.Categorical(
                df['Filter Set Display'], categories=preferred_display_order, ordered=True
            )

            # Aggregate for bars
            if 'Std' in df.columns or 'Sem' in df.columns:
                df_agg = (
                    df.groupby(['Behavior', 'Behavior Display', 'Filter Set', 'Filter Set Display', 'Group'], observed=True)
                      .agg({'Value': 'mean', ('Std' if 'Std' in df.columns else 'Sem'): 'mean'})
                      .reset_index()
                )
            else:
                df_agg = (
                    df.groupby(['Behavior', 'Behavior Display', 'Filter Set', 'Filter Set Display', 'Group'], observed=True)
                      .agg({'Value': 'mean'})
                      .reset_index()
                )

            frames.append(df_agg)

        if not frames:
            continue
            
        combined_df = pd.concat(frames, ignore_index=True)
        combined_df['Group'] = pd.Categorical(combined_df['Group'], categories=['Named', 'Unnamed'], ordered=True)

        # Ensure consistent behavior ordering across both groups
        if behavior_order:
            behavior_display_order = [BEHAVIOR_DISPLAY_NAMES.get(b, b) for b in behavior_order]
            # Set categorical order for all behaviors, even if not present in data
            combined_df['Behavior Display'] = pd.Categorical(
                combined_df['Behavior Display'], 
                categories=behavior_display_order, 
                ordered=True
            )
            n_behaviors = len(behavior_display_order)
        else:
            n_behaviors = combined_df['Behavior Display'].nunique()

        # Compute error bars if available
        err_col = 'Std' if 'Std' in combined_df.columns else ('Sem' if 'Sem' in combined_df.columns else None)
        if err_col:
            combined_df['ymin'] = (combined_df['Value'] - combined_df[err_col]).clip(lower=0, upper=1)
            combined_df['ymax'] = (combined_df['Value'] + combined_df[err_col]).clip(lower=0, upper=1)

        # Get all unique filter sets for color mapping
        all_filter_sets = list(dict.fromkeys(named_keypoint_sets + unnamed_keypoint_sets))
        all_display_order = [FILTER_SET_DISPLAY_NAMES.get(fs, fs) for fs in all_filter_sets]
        color_vals = color_values_for(all_display_order, COLOR_MAP)

        # Calculate number of behaviors for proper sizing
        plot_width = max(14, n_behaviors * 1.8)  # At least 1.8 inches per behavior
        plot_height = 5.3  # Fixed height for 2 groups (reduced to 2/3 of original)

        # Create the plot with two rows (Group) and facets for behaviors
        plot = (
            p9.ggplot(combined_df, p9.aes(x='Filter Set Display', y='Value', fill='Filter Set Display')) +
            p9.geom_bar(stat='identity', width=0.7) +
            (p9.geom_errorbar(p9.aes(ymin='ymin', ymax='ymax'), width=0.2, size=0.5)
             if 'ymin' in combined_df.columns else p9.theme()) +
            p9.scale_fill_manual(values=color_vals, limits=all_display_order, name='Keypoint Sets') +
            p9.labs(
                title=f'{metric.capitalize()} Values by Behavior - Keypoint Sets Only',
                x='',
                y=f'{metric.capitalize()} Value'
            ) +
            p9.facet_grid(
                'Group ~ Behavior',
                scales='free_x',
                labeller=p9.labeller(Behavior=lambda b: BEHAVIOR_DISPLAY_NAMES.get(b, b))
            ) +
            p9.ylim(0, 1) +
            COMMON_THEME +
            p9.theme(
                axis_text_x=p9.element_text(size=10, angle=30, ha='right'),  # Show x labels, rotated
                axis_text_y=p9.element_text(size=14),
                axis_title_y=p9.element_text(size=16),
                strip_text_x=p9.element_text(size=16, face='bold'),  # Bigger behavior labels
                strip_text_y=p9.element_text(size=16, face='bold'),  # Bigger group labels
                legend_title=p9.element_text(size=16, face='bold'),  # Bigger legend title
                legend_text=p9.element_text(size=14),  # Bigger legend text
                legend_position='bottom',
                plot_title=p9.element_text(size=18, face='bold', margin={'b': 6}),
                panel_spacing=0.08,  # Reduced spacing between panels
                panel_grid_major=p9.element_blank(),  # Remove grid lines
                panel_grid_minor=p9.element_blank()  # Remove grid lines
            )
        )

        out_name = f'{metric}_combined_bar_named_unnamed_keypoints_only.svg'
        plot.save(os.path.join(output_dir, out_name), width=plot_width, height=plot_height)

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

    # Helpers scoped to this function
    def color_values_for(order_list, mapping):
        return [mapping[n] for n in order_list if n in mapping]

    def build_ranked_df(df_in, order_list):
        base = (
            df_in.groupby(['Behavior', 'Filter Set Display'], as_index=False)['Value']
            .mean()
        )
        frames = []
        for _behavior_name, sub in base.groupby('Behavior'):
            y_order = [name for name in order_list if name in set(sub['Filter Set Display'])]
            if 'All Keypoints' in y_order:
                y_order = [n for n in y_order if n != 'All Keypoints'] + ['All Keypoints']
            sub = sub.copy()
            sub['Filter Set Ordered'] = pd.Categorical(sub['Filter Set Display'], categories=y_order, ordered=True)
            frames.append(sub)
        return pd.concat(frames, ignore_index=True)

    def save_bar(df_in, order_list, values_list, title, out_name):
        df_loc = df_in.copy()
        df_loc['Filter Set Display'] = pd.Categorical(df_loc['Filter Set Display'], categories=order_list, ordered=True)
        err_col = 'Std' if 'Std' in df_loc.columns else ('Sem' if 'Sem' in df_loc.columns else None)
        if err_col:
            # Assume one row per Behavior x Filter Set Display at this stage; compute bounds directly
            df_loc['ymin'] = (df_loc['Value'] - df_loc[err_col]).clip(lower=0, upper=1)
            df_loc['ymax'] = (df_loc['Value'] + df_loc[err_col]).clip(lower=0, upper=1)
        
        # Calculate number of unique behaviors and adjust layout (matching improved bar plots)
        n_behaviors = df_loc['Behavior'].nunique()
        n_rows = 1 if n_behaviors <= 5 else 2
        n_cols = math.ceil(n_behaviors / n_rows)
        
        # Publication-friendly sizing: target half-page width (~10 inches)
        # Ensure each facet still gets enough width without exceeding 11 inches total.
        plot_width = min(max(9.0, n_cols * 2.2), 11.0)
        plot_height = max(2.8, 2.5 * n_rows)  # reduced height (2/3 of original)
        
        plot = (
            p9.ggplot(df_loc, p9.aes(x='Filter Set Display', y='Value', fill='Filter Set Display')) +
            p9.geom_bar(stat='identity', width=0.7) +
            (p9.geom_errorbar(p9.aes(ymin='ymin', ymax='ymax'), width=0.2, size=0.5)
             if 'ymin' in df_loc.columns else p9.theme()) +
            p9.scale_fill_manual(values=values_list, limits=order_list, name='Representation Sets') +
            p9.labs(title=title, x='', y=f'{metric.capitalize()} Value') +
            p9.facet_wrap(
                '~ Behavior',
                scales='free_x',
                nrow=n_rows,
                labeller=p9.labeller(
                    Behavior=lambda b: split_behavior_label_3lines(BEHAVIOR_DISPLAY_NAMES.get(b, b))
                )
            ) +
            p9.ylim(0, 1) +
            COMMON_THEME +
            p9.theme(
                figure_size=(plot_width, plot_height),
                axis_text_x=p9.element_blank(),  # No x-axis labels since we have a legend
                axis_text_y=p9.element_text(size=13),
                axis_title_y=p9.element_text(size=15),
                strip_text=p9.element_text(size=12, face='bold', margin={'t': 2, 'b': 2}, hjust=0.5),  # Smaller behavior titles, centered
                legend_title=p9.element_text(size=16, face='bold'),  # Bigger legend title
                legend_text=p9.element_text(size=14),  # Bigger legend text
                legend_position='bottom',
                plot_title=p9.element_text(size=18, face='bold', margin={'b': 6}),
                panel_spacing=0.04,  # tighter spacing between rows/columns
                panel_grid_major=p9.element_blank(),  # Remove grid lines
                panel_grid_minor=p9.element_blank()  # Remove grid lines
            )
        )
        plot.save(os.path.join(output_dir, out_name), width=plot_width, height=plot_height)

    def save_ranked(df_in, order_list, values_list, title, out_name):
        ranked_df = build_ranked_df(df_in, order_list)
        # no error bars for ranked plots
        # Ensure no NA categories and unify category orders across all facets
        ranked_df = ranked_df.dropna(subset=['Filter Set Ordered']).copy()
        # Force global order with All Keypoints at the end (top)
        global_y_order = [n for n in order_list if n != 'All Keypoints'] + ['All Keypoints'] if 'All Keypoints' in order_list else order_list
        ranked_df['Filter Set Ordered'] = pd.Categorical(ranked_df['Filter Set Ordered'].astype(str), categories=global_y_order, ordered=True)
        ranked_df['Filter Set Display'] = pd.Categorical(ranked_df['Filter Set Display'].astype(str), categories=order_list, ordered=True)
        plot = (
            p9.ggplot(ranked_df, p9.aes(x='Value', y='Filter Set Ordered', color='Filter Set Display')) +
            p9.geom_segment(p9.aes(x=0, xend='Value', y='Filter Set Ordered', yend='Filter Set Ordered', color='Filter Set Display'), size=0.6) +
            p9.geom_point(size=2.5, alpha=0.95) +
            p9.scale_color_manual(values=values_list, limits=order_list, name='Representation Sets') +
            p9.scale_x_continuous(limits=(0, 1)) +
            p9.labs(title=title, x=f'{metric.capitalize()} Value', y='') +
            p9.facet_wrap('~ Behavior', scales='free_y', ncol=1, labeller=p9.labeller(Behavior=lambda x: BEHAVIOR_DISPLAY_NAMES.get(x, x))) +
            COMMON_THEME + p9.theme(legend_position='bottom', axis_text_y=p9.element_text(size=10), panel_grid_major_y=p9.element_blank(), panel_grid_minor_y=p9.element_blank())
        )
        plot.save(os.path.join(output_dir, out_name), width=5.5, height=10)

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
        
        # Sort by behavior to ensure stable facet ordering
        metric_df_filtered = metric_df_filtered.sort_values('Behavior')

        # Variant A: exclude segmentation
        order_no_seg = [name for name in preferred_display_order if name != 'Segmentation']
        df_no_seg = metric_df_filtered[metric_df_filtered['Filter Set'] != 'segmentation'].copy()
        # Aggregate SEM by Behavior x Filter Set Display for stable bars and ranked error bars
        if 'Std' in df_no_seg.columns or 'Sem' in df_no_seg.columns:
            df_no_seg = (
                df_no_seg.groupby(['Behavior', 'Filter Set', 'Filter Set Display'], observed=True)
                         .agg({'Value': 'mean', ('Std' if 'Std' in df_no_seg.columns else 'Sem'): 'mean'})
                         .reset_index()
            )
        vals_no_seg = color_values_for(order_no_seg, COLOR_MAP)
        save_bar(
            df_no_seg,
            order_no_seg,
            vals_no_seg,
            f'{metric.capitalize()} Values by Behavior (no segmentation) - {group_name}',
            f'{metric}_values_by_keypoint_subset_{group_name}_no_seg.svg'
        )
        save_ranked(
            df_no_seg,
            order_no_seg,
            vals_no_seg,
            'Ranked Filter Set Performance by Behavior (no segmentation)',
            f'{metric}_ranked_dot_by_behavior_{group_name}_no_seg.svg'
        )

        # Variant B: include segmentation, grey out others
        order_with_seg = preferred_display_order
        df_with_seg = metric_df_filtered.copy()
        if 'Std' in df_with_seg.columns or 'Sem' in df_with_seg.columns:
            df_with_seg = (
                df_with_seg.groupby(['Behavior', 'Filter Set', 'Filter Set Display'], observed=True)
                           .agg({'Value': 'mean', ('Std' if 'Std' in df_with_seg.columns else 'Sem'): 'mean'})
                           .reset_index()
            )
        # ColorBrewer Blues palette (darker shades for better visibility)
        # Using Blues palette: #DEEBF7, #C6DBEF, #9ECAE1, #6BAED6, #4292C6, #2171B5, #08519C, #08306B
        blues_palette = ['#6BAED6', '#4292C6', '#2171B5', '#08519C', '#08306B', '#9ECAE1', '#C6DBEF', '#DEEBF7']
        # Get keypoint sets (excluding segmentation)
        keypoint_sets = [name for name in order_with_seg if name != 'Segmentation']
        # Create color map: blue shades for keypoints, red for segmentation
        highlight_map = {}
        for name in order_with_seg:
            if name == 'Segmentation':
                highlight_map[name] = '#DC143C'  # Crimson red
            else:
                # Assign blue shades to keypoint sets based on their position in keypoint_sets
                keypoint_idx = keypoint_sets.index(name)
                blue_idx = keypoint_idx % len(blues_palette)
                highlight_map[name] = blues_palette[blue_idx]
        vals_hl = color_values_for(order_with_seg, highlight_map)
        save_bar(
            df_with_seg,
            order_with_seg,
            vals_hl,
            f'{metric.capitalize()} Values by Behavior (segmentation highlighted) - {group_name}',
            f'{metric}_values_by_keypoint_subset_{group_name}_seg_highlighted.svg'
        )
        save_ranked(
            df_with_seg,
            order_with_seg,
            vals_hl,
            'Ranked Filter Set Performance by Behavior (segmentation highlighted)',
            f'{metric}_ranked_dot_by_behavior_{group_name}_seg_highlighted.svg'
        )

        # Variant C: include segmentation with normal colors
        order_norm = preferred_display_order
        df_norm = metric_df_filtered.copy()
        if 'Std' in df_norm.columns or 'Sem' in df_norm.columns:
            df_norm = (
                df_norm.groupby(['Behavior', 'Filter Set', 'Filter Set Display'], observed=True)
                       .agg({'Value': 'mean', ('Std' if 'Std' in df_norm.columns else 'Sem'): 'mean'})
                       .reset_index()
            )
        vals_norm = color_values_for(order_norm, COLOR_MAP)
        save_bar(
            df_norm,
            order_norm,
            vals_norm,
            f'{metric.capitalize()} Values by Behavior (with segmentation) - {group_name}',
            f'{metric}_values_by_keypoint_subset_{group_name}_with_seg.svg'
        )
        save_ranked(
            df_norm,
            order_norm,
            vals_norm,
            'Ranked Filter Set Performance by Behavior (with segmentation)',
            f'{metric}_ranked_dot_by_behavior_{group_name}_with_seg.svg'
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot all behaviors for keypoint/segmentation subsets.")
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Directory to save output plots')
    parser.add_argument(
        '--plots',
        nargs='+',
        choices=['all', 'standard', 'dot', 'improved', 'combined'],
        default=['all'],
        help=(
            "Which plot groups to generate. "
            "'standard': original bar/ranked plots per group; "
            "'dot': keypoint-only dot plots; "
            "'improved': single-row keypoint bar plots (no segmentation); "
            "'combined': named vs unnamed stacked plot. "
            "Use 'all' (default) to generate everything."
        )
    )
    args = parser.parse_args()
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    plot_choices = set(args.plots)
    run_all = 'all' in plot_choices
    run_standard = run_all or 'standard' in plot_choices
    run_dot = run_all or 'dot' in plot_choices
    run_improved = run_all or 'improved' in plot_choices
    run_combined = run_all or 'combined' in plot_choices

    metric_df = load_behavior_metrics(
        DATA_FOLDER,
        METRICS,
        NAMED_KEYPOINT_SETS + OTHER_KEYPOINT_SETS,
        TRAINING_DATA_COUNTS
    )
    metric_df = metric_df[metric_df['Window Set'] == 'jabs_and_fft']
    
    # Save the filtered metrics dataframe for reference (only if it doesn't already exist)
    metrics_csv_path = os.path.join(output_dir, 'metric_df_jabs_and_fft.csv')
    if not os.path.exists(metrics_csv_path):
        df_to_save = metric_df.drop(columns=['Offset', 'Window Set'], errors='ignore')
        df_to_save.to_csv(metrics_csv_path, index=False)
    
    if run_standard:
        create_plots_for_filter_sets(NAMED_KEYPOINT_SETS, "named", output_dir, BEHAVIOR_ORDER)
        create_plots_for_filter_sets(OTHER_KEYPOINT_SETS, "other", output_dir, BEHAVIOR_ORDER)

    if run_dot:
        # New dot plots: keypoint subsets only, per metric
        create_behavior_dot_plots(NAMED_KEYPOINT_SETS, "named", output_dir, BEHAVIOR_ORDER, jitter=False)
        create_behavior_dot_plots(OTHER_KEYPOINT_SETS, "other", output_dir, BEHAVIOR_ORDER, jitter=False)

    if run_improved:
        # New improved bar plots: keypoint subsets only (no segmentation), with larger labels and legend
        create_improved_bar_plots_no_seg(NAMED_KEYPOINT_SETS, "named", output_dir, BEHAVIOR_ORDER)
        create_improved_bar_plots_no_seg(OTHER_KEYPOINT_SETS, "other", output_dir, BEHAVIOR_ORDER)

    if run_combined:
        # Combined bar plots: one row for named, one row for unnamed
        create_combined_bar_plots_no_seg(NAMED_KEYPOINT_SETS, OTHER_KEYPOINT_SETS, output_dir, BEHAVIOR_ORDER)

