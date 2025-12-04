"""
Plot all behaviors for both keypoint and segmentation sets, with base as baseline.
"""
import os
import pandas as pd
import numpy as np
import plotnine as p9
from plotting_config import DATA_FOLDER, METRICS, BEHAVIOR_ORDER, TRAINING_DATA_COUNTS, BEHAVIOR_DISPLAY_NAMES
from plotting_utils import (load_behavior_metrics, get_color_map, filter_and_prepare_data, 
                          create_base_plot, create_faceted_plot)
import argparse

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

def create_behavior_faceted_offset_plots_combined(output_dir, behavior_order=None):
    """
    Create behavior-faceted plots combining keypoints and segmentation, showing average offsets from baseline.

    One SVG per metric. Bars are grouped by window set within each behavior facet,
    with colors preserved via the existing Combination mapping.
    """
    color_map_combined = {**get_color_map(KEYPOINT_SET), **get_color_map(SEGMENTATION_SET)}
    window_order = ['jabs', 'jaaba', 'fft']

    for metric in METRICS:
        metric_df_filtered = metric_df[(metric_df['Metric'] == metric)]
        data_keypoints = filter_and_prepare_data(
            metric_df_filtered, KEYPOINT_SET, behavior_order,
            exclude_window_sets=['base', 'jabs_and_fft']
        )
        data_segmentation = filter_and_prepare_data(
            metric_df_filtered, SEGMENTATION_SET, behavior_order,
            exclude_window_sets=['base', 'jabs_and_fft']
        )
        data = pd.concat([data_keypoints, data_segmentation], ignore_index=True)

        if data.empty:
            print(f"No valid data available for {metric} in combined sets. Skipping plot.")
            continue

        # Ensure consistent x-order
        data['Window Set'] = pd.Categorical(data['Window Set'], categories=window_order, ordered=True)

        try:
            plot = (
                p9.ggplot(data, p9.aes(x='Window Set', y='Offset', fill='Combination')) +
                p9.geom_bar(stat='identity', position='dodge') +
                p9.scale_fill_manual(values=color_map_combined) +
                p9.scale_y_continuous(breaks=np.arange(-0.1, 0.4, 0.1), limits=(-0.1, 0.4)) +
                p9.labs(
                    title=f'Average {metric.capitalize()} Offsets from Baseline — Keypoints vs Segmentation',
                    x='Window Set', y='Average Offset'
                ) +
                p9.facet_wrap('~Behavior', scales='free_x') +
                p9.theme_bw() +
                p9.theme(
                    legend_position="right",
                    axis_text_x=p9.element_text(size=10, angle=90, hjust=1),
                    axis_text_y=p9.element_text(size=10),
                    strip_text=p9.element_text(size=12)
                ) +
                p9.geom_hline(yintercept=0, color='blue', linetype='dashed')
            )
            out_path = os.path.join(output_dir, f'behavior_faceted_offsets_combined_{metric}.svg')
            plot.save(out_path, width=12, height=8)
        except Exception as e:
            print(f"Error while plotting behavior-faceted offsets for metric {metric}: {e}")


def create_behavior_faceted_absolute_plots_combined(output_dir, behavior_order=None):
    """
    Create behavior-faceted plots combining keypoints and segmentation, showing absolute values.

    One SVG per metric. Bars are grouped by window set within each behavior facet,
    with colors preserved via the existing Combination mapping.
    """
    color_map_combined = {**get_color_map(KEYPOINT_SET), **get_color_map(SEGMENTATION_SET)}
    window_order = ['base', 'jabs', 'jaaba', 'fft']

    for metric in METRICS:
        metric_df_filtered = metric_df[(metric_df['Metric'] == metric)]
        data_keypoints = filter_and_prepare_data(
            metric_df_filtered, KEYPOINT_SET, behavior_order,
            exclude_window_sets=['jabs_and_fft']
        )
        data_segmentation = filter_and_prepare_data(
            metric_df_filtered, SEGMENTATION_SET, behavior_order,
            exclude_window_sets=['jabs_and_fft']
        )
        data = pd.concat([data_keypoints, data_segmentation], ignore_index=True)

        if data.empty:
            print(f"No valid data available for {metric} in combined sets. Skipping plot.")
            continue

        # Ensure consistent x-order
        data['Window Set'] = pd.Categorical(data['Window Set'], categories=window_order, ordered=True)

        try:
            plot = (
                p9.ggplot(data, p9.aes(x='Window Set', y='Value', fill='Combination')) +
                p9.geom_bar(stat='identity', position='dodge') +
                p9.scale_fill_manual(values=color_map_combined) +
                p9.scale_y_continuous(breaks=np.arange(0.0, 1.1, 0.1), limits=(0.0, 1.0)) +
                p9.labs(
                    title=f'Absolute {metric.capitalize()} Values — Keypoints vs Segmentation',
                    x='Window Set', y=f'{metric.capitalize()}'
                ) +
                p9.facet_wrap('~Behavior', scales='free_x') +
                p9.theme_bw() +
                p9.theme(
                    legend_position="right",
                    axis_text_x=p9.element_text(size=10, angle=90, hjust=1),
                    axis_text_y=p9.element_text(size=10),
                    strip_text=p9.element_text(size=12)
                )
            )
            out_path = os.path.join(output_dir, f'behavior_faceted_absolute_combined_{metric}.svg')
            plot.save(out_path, width=12, height=8)
        except Exception as e:
            print(f"Error while plotting behavior-faceted absolute values for metric {metric}: {e}")

def create_behavior_faceted_offset_plots_separate_sets(output_dir, behavior_order=None):
    """
    Create behavior-faceted offset plots separately for keypoints and segmentation.

    Each figure shows bars grouped by window set within each behavior facet, with colors
    preserved via the existing Combination mapping for the corresponding filter set.
    """
    window_order = ['jabs', 'jaaba', 'fft']

    for filter_set in [KEYPOINT_SET, SEGMENTATION_SET]:
        color_map_current = get_color_map(filter_set)
        for metric in METRICS:
            metric_df_filtered = metric_df[(metric_df['Metric'] == metric)]
            data = filter_and_prepare_data(
                metric_df_filtered, filter_set, behavior_order,
                exclude_window_sets=['base', 'jabs_and_fft']
            )

            if data.empty:
                print(f"No valid data available for {metric} in {filter_set}. Skipping plot.")
                continue

            data['Window Set'] = pd.Categorical(data['Window Set'], categories=window_order, ordered=True)
            # Ensure Combination ordering and explicit limits for color mapping
            combination_order = [f'{filter_set}_{ws}' for ws in window_order if f'{filter_set}_{ws}' in set(data['Combination'])]
            data['Combination'] = pd.Categorical(data['Combination'], categories=combination_order, ordered=True)
            # Add display names and enforce display order for facets
            data['Behavior Display'] = data['Behavior'].map(BEHAVIOR_DISPLAY_NAMES)
            behavior_display_order = [BEHAVIOR_DISPLAY_NAMES.get(b, b) for b in (behavior_order or [])]
            data['Behavior Display'] = pd.Categorical(data['Behavior Display'], categories=behavior_display_order, ordered=True)

            try:
                plot = (
                    p9.ggplot(data, p9.aes(x='Window Set', y='Offset', fill='Combination')) +
                    p9.geom_bar(stat='identity', position='dodge') +
                    p9.scale_fill_manual(values={k: color_map_current[k] for k in combination_order}, limits=combination_order) +
                    p9.scale_y_continuous(breaks=np.arange(-0.1, 0.4, 0.1), limits=(-0.1, 0.4)) +
                    p9.labs(
                        title=f'Average {metric.capitalize()} Offsets from Baseline — {filter_set.capitalize()}',
                        x='Window Set', y='Average Offset'
                    ) +
                    p9.facet_wrap('~Behavior Display', scales='free_x') +
                    p9.theme_bw() +
                    p9.theme(
                        legend_position="right",
                        axis_text_x=p9.element_text(size=10, angle=90, hjust=1),
                        axis_text_y=p9.element_text(size=10),
                        strip_text=p9.element_text(size=12)
                    ) +
                    p9.geom_hline(yintercept=0, color='blue', linetype='dashed')
                )
                out_path = os.path.join(output_dir, f'behavior_faceted_offsets_{filter_set}_{metric}.svg')
                plot.save(out_path, width=16, height=6)
            except Exception as e:
                print(f"Error while plotting behavior-faceted offsets for metric {metric} in {filter_set}: {e}")


def create_behavior_faceted_absolute_plots_separate_sets(output_dir, behavior_order=None):
    """
    Create behavior-faceted absolute value plots separately for keypoints and segmentation.

    Each figure shows bars grouped by window set within each behavior facet, with colors
    preserved via the existing Combination mapping for the corresponding filter set.
    """
    window_order = ['base', 'jabs', 'jaaba', 'fft']

    for filter_set in [KEYPOINT_SET, SEGMENTATION_SET]:
        color_map_current = get_color_map(filter_set)
        for metric in METRICS:
            metric_df_filtered = metric_df[(metric_df['Metric'] == metric)]
            data = filter_and_prepare_data(
                metric_df_filtered, filter_set, behavior_order,
                exclude_window_sets=['jabs_and_fft']
            )

            if data.empty:
                print(f"No valid data available for {metric} in {filter_set}. Skipping plot.")
                continue

            data['Window Set'] = pd.Categorical(data['Window Set'], categories=window_order, ordered=True)
            # Ensure Combination ordering and explicit limits for color mapping
            combination_order = [f'{filter_set}_{ws}' for ws in window_order if f'{filter_set}_{ws}' in set(data['Combination'])]
            data['Combination'] = pd.Categorical(data['Combination'], categories=combination_order, ordered=True)
            # Add display names and enforce display order for facets
            data['Behavior Display'] = data['Behavior'].map(BEHAVIOR_DISPLAY_NAMES)
            behavior_display_order = [BEHAVIOR_DISPLAY_NAMES.get(b, b) for b in (behavior_order or [])]
            data['Behavior Display'] = pd.Categorical(data['Behavior Display'], categories=behavior_display_order, ordered=True)

            try:
                plot = (
                    p9.ggplot(data, p9.aes(x='Window Set', y='Value', fill='Combination')) +
                    p9.geom_bar(stat='identity', position='dodge') +
                    p9.scale_fill_manual(values={k: color_map_current[k] for k in combination_order}, limits=combination_order) +
                    p9.scale_y_continuous(breaks=[0, 0.25, 0.5, 0.75, 1], limits=(0.0, 1.0)) +
                    p9.labs(
                        title=f'Absolute {metric.capitalize()} Values — {filter_set.capitalize()}',
                        x='Window Set', y=f'{metric.capitalize()}'
                    ) +
                    p9.facet_wrap('~Behavior Display', scales='free_x') +
                    p9.theme_bw() +
                    p9.theme(
                        legend_position="right",
                        axis_text_x=p9.element_text(size=10, angle=90, hjust=1),
                        axis_text_y=p9.element_text(size=10),
                        strip_text=p9.element_text(size=12)
                    )
                )
                out_path = os.path.join(output_dir, f'behavior_faceted_absolute_{filter_set}_{metric}.svg')
                plot.save(out_path, width=16, height=5)
            except Exception as e:
                print(f"Error while plotting behavior-faceted absolute values for metric {metric} in {filter_set}: {e}")




def create_behavior_faceted_absolute_dotplots_separate_sets(output_dir, behavior_order=None):
    """
    Create behavior-faceted ranked dot plots for absolute values, separately for keypoints and segmentation.
    """
    window_order = ['base', 'jabs', 'jaaba', 'fft']

    for filter_set in [KEYPOINT_SET, SEGMENTATION_SET]:
        color_map_current = get_color_map(filter_set)
        for metric in METRICS:
            metric_df_filtered = metric_df[(metric_df['Metric'] == metric)]
            data = filter_and_prepare_data(
                metric_df_filtered, filter_set, behavior_order,
                exclude_window_sets=['jabs_and_fft']
            )

            if data.empty:
                print(f"No valid data available for {metric} in {filter_set} (dotplot absolute). Skipping plot.")
                continue

            data = data.copy()
            data['Window Set Ordered'] = pd.Categorical(data['Window Set'], categories=window_order, ordered=True)
            # Ensure Combination ordering and explicit limits for color mapping
            combination_order = [f'{filter_set}_{ws}' for ws in window_order if f'{filter_set}_{ws}' in set(data['Combination'])]
            data['Combination'] = pd.Categorical(data['Combination'], categories=combination_order, ordered=True)
            # Add display names and enforce display order for facets
            data['Behavior Display'] = data['Behavior'].map(BEHAVIOR_DISPLAY_NAMES)
            behavior_display_order = [BEHAVIOR_DISPLAY_NAMES.get(b, b) for b in (behavior_order or [])]
            data['Behavior Display'] = pd.Categorical(data['Behavior Display'], categories=behavior_display_order, ordered=True)

            try:
                plot = (
                    p9.ggplot(data, p9.aes(x='Value', y='Window Set Ordered', color='Combination')) +
                    p9.geom_segment(p9.aes(x=0, xend='Value', y='Window Set Ordered', yend='Window Set Ordered', color='Combination'), size=0.6) +
                    p9.geom_point(size=2.5, alpha=0.95) +
                    p9.scale_color_manual(values={k: color_map_current[k] for k in combination_order}, limits=combination_order) +
                    p9.scale_x_continuous(limits=(0, 1), breaks=[0, 0.25, 0.5, 0.75, 1]) +
                    p9.labs(title=f'Ranked Window Set Values by Behavior — {metric.capitalize()} — {filter_set.capitalize()}', x=f'{metric.capitalize()} Value', y='') +
                    p9.facet_wrap('~Behavior Display', scales='free_y', ncol=1) +
                    p9.theme_bw() +
                    p9.theme(
                        legend_position='right',
                        axis_text_y=p9.element_text(size=10),
                        panel_grid_major_y=p9.element_blank(),
                        panel_grid_minor_y=p9.element_blank(),
                        strip_text=p9.element_text(size=12)
                    )
                )
                out_path = os.path.join(output_dir, f'behavior_faceted_ranked_absolute_{filter_set}_{metric}.svg')
                plot.save(out_path, width=8, height=7)
            except Exception as e:
                print(f"Error while plotting behavior-faceted ranked absolute values for metric {metric} in {filter_set}: {e}")

def create_behavior_faceted_absolute_plots_filterset_rows(output_dir, behavior_order=None):
    """
    Create behavior-faceted absolute value plots with filter sets as rows (Keypoints above Segmentation)
    and behaviors as columns, per metric. Bars are grouped by window set with the hard-coded colors.
    """
    window_order = ['base', 'jabs', 'jaaba', 'fft']
    color_map_combined = {**get_color_map(KEYPOINT_SET), **get_color_map(SEGMENTATION_SET)}

    for metric in METRICS:
        metric_df_filtered = metric_df[(metric_df['Metric'] == metric)]
        data_keypoints = filter_and_prepare_data(
            metric_df_filtered, KEYPOINT_SET, behavior_order,
            exclude_window_sets=['jabs_and_fft']
        )
        data_segmentation = filter_and_prepare_data(
            metric_df_filtered, SEGMENTATION_SET, behavior_order,
            exclude_window_sets=['jabs_and_fft']
        )
        data = pd.concat([data_keypoints, data_segmentation], ignore_index=True)

        if data.empty:
            print(f"No valid data available for absolute values in combined sets. Skipping plot for metric {metric}.")
            continue

        # Facet row labels
        data = data.copy()
        data['Filter Set Facet'] = data['Filter Set'].map({KEYPOINT_SET: 'Keypoints', SEGMENTATION_SET: 'Segmentation'})
        # Ensure consistent orders
        data['Window Set'] = pd.Categorical(data['Window Set'], categories=window_order, ordered=True)
        combination_order = [
            *(f'{KEYPOINT_SET}_{ws}' for ws in window_order),
            *(f'{SEGMENTATION_SET}_{ws}' for ws in window_order)
        ]
        data['Combination'] = pd.Categorical(data['Combination'], categories=combination_order, ordered=True)
        # Add display names and enforce display order for facets
        data['Behavior Display'] = data['Behavior'].map(BEHAVIOR_DISPLAY_NAMES)
        behavior_display_order = [BEHAVIOR_DISPLAY_NAMES.get(b, b) for b in (behavior_order or [])]
        data['Behavior Display'] = pd.Categorical(data['Behavior Display'], categories=behavior_display_order, ordered=True)

        try:
            plot = (
                p9.ggplot(data, p9.aes(x='Window Set', y='Value', fill='Combination')) +
                p9.geom_bar(stat='identity', position='dodge') +
                p9.scale_fill_manual(values={k: color_map_combined[k] for k in combination_order}, limits=combination_order) +
                p9.scale_y_continuous(breaks=[0, 0.25, 0.5, 0.75, 1], limits=(0.0, 1.0)) +
                p9.labs(
                    title=f'Absolute {metric.capitalize()} Values — Keypoints (top) vs Segmentation (bottom)',
                    x='Window Set', y=f'{metric.capitalize()}'
                ) +
                p9.facet_grid('Filter Set Facet ~ Behavior Display', scales='free_x') +
                p9.theme_bw() +
                p9.theme(
                    legend_position="right",
                    axis_text_x=p9.element_text(size=10, angle=90, hjust=1),
                    axis_text_y=p9.element_text(size=10),
                    strip_text=p9.element_text(size=12)
                )
            )
            out_path = os.path.join(output_dir, f'behavior_faceted_absolute_filterset_rows_{metric}.svg')
            plot.save(out_path, width=16, height=5)
        except Exception as e:
            print(f"Error while plotting behavior-faceted absolute values (rows by filter set) for metric {metric}: {e}")

def create_behavior_faceted_offset_plots_filterset_rows(output_dir, behavior_order=None):
    """
    Create behavior-faceted offset plots with filter sets as rows (Keypoints above Segmentation)
    and behaviors as columns, per metric. Bars are grouped by window set with the hard-coded colors.
    """
    window_order = ['jabs', 'jaaba', 'fft']
    color_map_combined = {**get_color_map(KEYPOINT_SET), **get_color_map(SEGMENTATION_SET)}

    for metric in METRICS:
        metric_df_filtered = metric_df[(metric_df['Metric'] == metric)]
        data_keypoints = filter_and_prepare_data(
            metric_df_filtered, KEYPOINT_SET, behavior_order,
            exclude_window_sets=['base', 'jabs_and_fft']
        )
        data_segmentation = filter_and_prepare_data(
            metric_df_filtered, SEGMENTATION_SET, behavior_order,
            exclude_window_sets=['base', 'jabs_and_fft']
        )
        data = pd.concat([data_keypoints, data_segmentation], ignore_index=True)

        if data.empty:
            print(f"No valid data available for offset values in combined sets. Skipping plot for metric {metric}.")
            continue

        # Facet row labels
        data = data.copy()
        data['Filter_Set_Facet'] = data['Filter Set'].map({KEYPOINT_SET: 'Keypoints', SEGMENTATION_SET: 'Segmentation'})
        # Ensure consistent orders
        data['Window Set'] = pd.Categorical(data['Window Set'], categories=window_order, ordered=True)
        combination_order = [
            *(f'{KEYPOINT_SET}_{ws}' for ws in window_order),
            *(f'{SEGMENTATION_SET}_{ws}' for ws in window_order)
        ]
        data['Combination'] = pd.Categorical(data['Combination'], categories=combination_order, ordered=True)
        # Add display names and enforce display order for facets
        data['Behavior_Display'] = data['Behavior'].map(BEHAVIOR_DISPLAY_NAMES)
        behavior_display_order = [BEHAVIOR_DISPLAY_NAMES.get(b, b) for b in (behavior_order or [])]
        data['Behavior_Display'] = pd.Categorical(data['Behavior_Display'], categories=behavior_display_order, ordered=True)
        
        # Create combined facet variable for wrapping: Filter Set + Behavior
        # This allows us to have 4 behaviors per row while maintaining filter set distinction
        data['Facet_Label'] = data['Filter_Set_Facet'] + ' - ' + data['Behavior_Display'].astype(str)
        # Create ordered list for proper sorting: Keypoints behaviors first, then Segmentation behaviors
        facet_order = []
        for filter_set in ['Keypoints', 'Segmentation']:
            for behavior in behavior_display_order:
                facet_order.append(f'{filter_set} - {behavior}')
        data['Facet_Label'] = pd.Categorical(data['Facet_Label'], categories=facet_order, ordered=True)

        # Create display name mapping for combinations
        combination_display_map = {
            'keypoints_jabs': 'Keypoints JABS',
            'keypoints_jaaba': 'Keypoints JAABA',
            'keypoints_fft': 'Keypoints FFT',
            'segmentation_jabs': 'Segmentation JABS',
            'segmentation_jaaba': 'Segmentation JAABA',
            'segmentation_fft': 'Segmentation FFT'
        }

        try:
            plot = (
                p9.ggplot(data, p9.aes(x='Window Set', y='Offset', fill='Combination')) +
                p9.geom_bar(stat='identity', position='dodge') +
                p9.scale_fill_manual(
                    values={k: color_map_combined[k] for k in combination_order}, 
                    limits=combination_order,
                    labels=combination_display_map,
                    name='Window Sets'
                ) +
                p9.scale_y_continuous(breaks=[-0.2, 0.0, 0.2, 0.4], limits=(-0.2, 0.4)) +
                p9.labs(
                    title=f'Average {metric.capitalize()} Offsets from Baseline — Keypoints (top) vs Segmentation (bottom)',
                    x='', y=f'Average {metric.capitalize()} Offset'
                ) +
                p9.facet_wrap(
                    '~ Facet_Label',
                    ncol=4,
                    scales='free_x',
                    labeller=p9.labeller(Facet_Label=lambda x: (
                        split_behavior_label_3lines(x.split(' - ', 1)[1])
                        if ' - ' in str(x) else str(x)
                    ))
                ) +
                p9.theme_bw() +
                p9.theme(
                    legend_position="bottom",
                    axis_text_x=p9.element_blank(),  # No x-axis labels since they are in the legend
                    axis_text_y=p9.element_text(size=13),
                    axis_title_y=p9.element_text(size=15),
                    strip_text=p9.element_text(size=12, face='bold'),
                    legend_title=p9.element_text(size=16, face='bold'),
                    legend_text=p9.element_text(size=14),
                    plot_title=p9.element_text(size=18, face='bold', margin={'b': 6}),
                    panel_grid_major=p9.element_blank(),
                    panel_grid_minor=p9.element_blank()
                ) +
                p9.geom_hline(yintercept=0, color='blue', linetype='dashed')
            )
            out_path = os.path.join(output_dir, f'behavior_faceted_offset_filterset_rows_{metric}.svg')
            plot.save(out_path, width=8, height=11)
        except Exception as e:
            import traceback
            print(f"Error while plotting behavior-faceted offset values (rows by filter set) for metric {metric}: {e}")
            print(f"Traceback: {traceback.format_exc()}")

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
    
    # Generate behavior-faceted plots per filter set for offsets (relative to their own base)
    create_behavior_faceted_offset_plots_separate_sets(output_dir, BEHAVIOR_ORDER)
    
    # Generate absolute value plots with filter sets stacked as rows (like original format)
    create_behavior_faceted_absolute_plots_filterset_rows(output_dir, BEHAVIOR_ORDER)
    
    # Generate offset plots with filter sets stacked as rows (Keypoints top, Segmentation bottom)
    create_behavior_faceted_offset_plots_filterset_rows(output_dir, BEHAVIOR_ORDER)

    # Add ranked dot plots for absolute values only
    create_behavior_faceted_absolute_dotplots_separate_sets(output_dir, BEHAVIOR_ORDER)
