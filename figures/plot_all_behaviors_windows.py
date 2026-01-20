"""
Plot all behaviors for both keypoint and segmentation sets, with base as baseline.
"""
import os
import warnings
import pandas as pd
import numpy as np
import plotnine as p9
from scipy.stats import ttest_rel, ttest_ind, wilcoxon, mannwhitneyu, f_oneway, ttest_1samp
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.multitest import multipletests
from plotting_config import DATA_FOLDER, BEHAVIOR_ORDER, TRAINING_DATA_COUNTS, BEHAVIOR_DISPLAY_NAMES
from plotting_utils import (load_behavior_metrics, get_color_map, filter_and_prepare_data, 
                          create_base_plot, create_faceted_plot)
import argparse

warnings.filterwarnings('ignore')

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

# Statistical analysis constants
WINDOW_SETS = ['jabs', 'jaaba', 'fft']
BASE_WINDOW_SET = 'base'
FILTER_SETS = [KEYPOINT_SET, SEGMENTATION_SET]

# Use the imported function to load the results for both keypoint and segmentation sets, for all window sets
METRIC = 'f1'
metric_df = load_behavior_metrics(
    DATA_FOLDER,
    [METRIC],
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
    metric = METRIC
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
    metric = METRIC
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

    metric = METRIC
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
        return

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

    metric = METRIC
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
        return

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
    metric = METRIC

    for filter_set in [KEYPOINT_SET, SEGMENTATION_SET]:
        color_map_current = get_color_map(filter_set)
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
    metric = METRIC

    for filter_set in [KEYPOINT_SET, SEGMENTATION_SET]:
        color_map_current = get_color_map(filter_set)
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
    metric = METRIC

    for filter_set in [KEYPOINT_SET, SEGMENTATION_SET]:
        color_map_current = get_color_map(filter_set)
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
    metric = METRIC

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
        return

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
    metric = METRIC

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
        return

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


# Statistical analysis functions
def load_raw_data_for_stats(data_folder, filter_sets, metric):
    """
    Load raw replicate-level data from CSV files for statistical analysis.
    
    Returns:
        pd.DataFrame with columns: Behavior, filter_set, window_set, f1 (and other metrics)
    """
    all_data = []
    
    for filename in os.listdir(data_folder):
        if filename.endswith(".csv"):
            behavior = filename.replace(".csv", "")
            file_path = os.path.join(data_folder, filename)
            df = pd.read_csv(file_path)
            
            # Filter for desired filter sets and window sets (base + window sets)
            window_sets_to_load = [BASE_WINDOW_SET] + WINDOW_SETS
            df_filtered = df[
                (df['filter_set'].isin(filter_sets)) & 
                (df['window_set'].isin(window_sets_to_load))
            ].copy()
            
            if not df_filtered.empty:
                df_filtered['Behavior'] = behavior
                all_data.append(df_filtered)
    
    if not all_data:
        raise ValueError(f"No data found for filter_sets {filter_sets}")
    
    combined_df = pd.concat(all_data, ignore_index=True)
    return combined_df


def calculate_cohens_d(group1, group2):
    """Calculate Cohen's d effect size."""
    n1, n2 = len(group1), len(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    
    # Pooled standard deviation
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    
    if pooled_std == 0:
        return np.nan
    
    d = (np.mean(group1) - np.mean(group2)) / pooled_std
    return d


def interpret_cohens_d(d):
    """Interpret Cohen's d effect size."""
    abs_d = abs(d)
    if abs_d < 0.2:
        return "negligible"
    elif abs_d < 0.5:
        return "small"
    elif abs_d < 0.8:
        return "medium"
    else:
        return "large"


def paired_comparisons_per_condition(data, metric_col='f1'):
    """
    Compare each window set vs base for each behavior/filter_set combination.
    
    Uses paired t-test if replicates are paired, otherwise independent t-test.
    """
    results = []
    
    for behavior in data['Behavior'].unique():
        for filter_set in data['filter_set'].unique():
            behavior_data = data[
                (data['Behavior'] == behavior) & 
                (data['filter_set'] == filter_set)
            ].copy()
            
            if behavior_data.empty:
                continue
            
            # Get base values
            base_data = behavior_data[behavior_data['window_set'] == BASE_WINDOW_SET][metric_col].dropna()
            
            if len(base_data) == 0:
                continue
            
            for window_set in WINDOW_SETS:
                window_data = behavior_data[behavior_data['window_set'] == window_set][metric_col].dropna()
                
                if len(window_data) == 0:
                    continue
                
                # Try paired test first (if same number of replicates)
                if len(base_data) == len(window_data):
                    try:
                        # Paired t-test
                        stat, p_val = ttest_rel(window_data, base_data)
                        test_type = 'paired_ttest'
                    except Exception:
                        # Fallback to independent
                        stat, p_val = ttest_ind(window_data, base_data)
                        test_type = 'independent_ttest'
                else:
                    # Independent t-test
                    stat, p_val = ttest_ind(window_data, base_data)
                    test_type = 'independent_ttest'
                
                # Also try non-parametric if sample size is small
                if len(base_data) < 30 or len(window_data) < 30:
                    try:
                        if len(base_data) == len(window_data):
                            _, p_val_np = wilcoxon(window_data, base_data, alternative='two-sided')
                            test_type_np = 'wilcoxon'
                        else:
                            _, p_val_np = mannwhitneyu(window_data, base_data, alternative='two-sided')
                            test_type_np = 'mannwhitneyu'
                    except Exception:
                        p_val_np = np.nan
                        test_type_np = None
                else:
                    p_val_np = np.nan
                    test_type_np = None
                
                # Calculate effect size
                cohens_d_val = calculate_cohens_d(window_data, base_data)
                effect_size_interp = interpret_cohens_d(cohens_d_val) if not np.isnan(cohens_d_val) else None
                
                # Calculate mean difference
                mean_diff = np.mean(window_data) - np.mean(base_data)
                mean_base = np.mean(base_data)
                mean_window = np.mean(window_data)
                
                results.append({
                    'Behavior': behavior,
                    'Filter Set': filter_set,
                    'Window Set': window_set,
                    'Test Type': test_type,
                    'Statistic': float(stat),
                    'P Value': float(p_val),
                    'Mean Base': float(mean_base),
                    'Mean Window': float(mean_window),
                    'Mean Difference': float(mean_diff),
                    'Percent Improvement': float((mean_diff / mean_base) * 100) if mean_base > 0 else np.nan,
                    "Cohen's d": float(cohens_d_val) if not np.isnan(cohens_d_val) else np.nan,
                    'Effect Size': effect_size_interp,
                    'N Base': len(base_data),
                    'N Window': len(window_data),
                    'Non-parametric Test': test_type_np,
                    'Non-parametric P': float(p_val_np) if not np.isnan(p_val_np) else np.nan,
                })
    
    results_df = pd.DataFrame(results)
    
    # Apply multiple comparison corrections
    if len(results_df) > 0:
        # Bonferroni correction (conservative)
        _, p_bonf, _, _ = multipletests(results_df['P Value'], alpha=0.05, method='bonferroni')
        results_df['P Value Bonferroni'] = p_bonf
        results_df['Significant Bonferroni'] = p_bonf < 0.05
        
        # FDR correction (Benjamini-Hochberg, less conservative)
        _, p_fdr, _, _ = multipletests(results_df['P Value'], alpha=0.05, method='fdr_bh')
        results_df['P Value FDR'] = p_fdr
        results_df['Significant FDR'] = p_fdr < 0.05
        
        # Also keep uncorrected significance for reference
        results_df['Significant Uncorrected'] = results_df['P Value'] < 0.05
    
    return results_df


def anova_per_condition(data, metric_col='f1'):
    """
    Run one-way ANOVA for each behavior/filter_set combination.
    Tests if there are differences between base and all window sets.
    """
    results = []
    
    for behavior in data['Behavior'].unique():
        for filter_set in data['filter_set'].unique():
            behavior_data = data[
                (data['Behavior'] == behavior) & 
                (data['filter_set'] == filter_set)
            ].copy()
            
            if behavior_data.empty:
                continue
            
            # Get all groups (base + window sets)
            groups = {}
            for ws in [BASE_WINDOW_SET] + WINDOW_SETS:
                ws_data = behavior_data[behavior_data['window_set'] == ws][metric_col].dropna()
                if len(ws_data) > 0:
                    groups[ws] = ws_data
            
            if len(groups) < 2:
                continue
            
            # Run ANOVA
            group_arrays = list(groups.values())
            f_stat, p_val = f_oneway(*group_arrays)
            
            # Post-hoc Tukey HSD if ANOVA is significant
            posthoc_results = None
            significant_pairs = []
            
            if p_val < 0.05:
                # Prepare data for Tukey
                tukey_data = []
                for ws, values in groups.items():
                    for val in values:
                        tukey_data.append({'window_set': ws, metric_col: val})
                tukey_df = pd.DataFrame(tukey_data)
                
                try:
                    tukey = pairwise_tukeyhsd(
                        tukey_df[metric_col],
                        tukey_df['window_set'],
                        alpha=0.05
                    )
                    
                    # Extract significant pairs
                    if hasattr(tukey, '_results_table') and tukey._results_table is not None:
                        for row in tukey._results_table.data[1:]:
                            group1, group2 = row[0], row[1]
                            p_adj = float(row[3])
                            if p_adj < 0.05:
                                significant_pairs.append((group1, group2))
                    
                    posthoc_results = str(tukey.summary())
                except Exception as e:
                    posthoc_results = f"Error: {str(e)}"
            
            # Calculate summary statistics
            summary_stats = {}
            for ws, values in groups.items():
                summary_stats[ws] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values, ddof=1)),
                    'n': len(values),
                    'sem': float(np.std(values, ddof=1) / np.sqrt(len(values)))
                }
            
            results.append({
                'Behavior': behavior,
                'Filter Set': filter_set,
                'F Statistic': float(f_stat),
                'P Value': float(p_val),
                'Significant': p_val < 0.05,
                'N Groups': len(groups),
                'Summary Stats': summary_stats,
                'Significant Pairs': significant_pairs,
                'Post-hoc Results': posthoc_results
            })
    
    return results


def overall_mixed_effects_analysis(data, metric_col='f1'):
    """
    Overall analysis testing if window features improve over base across all behaviors/filter_sets.
    
    Uses a simple approach: compare base vs all window sets combined, accounting for behavior/filter_set.
    """
    # Create a binary variable: base vs window_features
    data_analysis = data.copy()
    data_analysis['is_window'] = data_analysis['window_set'] != BASE_WINDOW_SET
    data_analysis['is_window'] = data_analysis['is_window'].astype(int)
    
    # Calculate mean improvement per behavior/filter_set
    improvements = []
    
    for behavior in data_analysis['Behavior'].unique():
        for filter_set in data_analysis['filter_set'].unique():
            behavior_data = data_analysis[
                (data_analysis['Behavior'] == behavior) & 
                (data_analysis['filter_set'] == filter_set)
            ].copy()
            
            base_mean = behavior_data[behavior_data['is_window'] == 0][metric_col].mean()
            window_mean = behavior_data[behavior_data['is_window'] == 1][metric_col].mean()
            
            if not (np.isnan(base_mean) or np.isnan(window_mean)):
                improvement = window_mean - base_mean
                percent_improvement = (improvement / base_mean * 100) if base_mean > 0 else np.nan
                
                improvements.append({
                    'Behavior': behavior,
                    'Filter Set': filter_set,
                    'Base Mean': base_mean,
                    'Window Mean': window_mean,
                    'Improvement': improvement,
                    'Percent Improvement': percent_improvement
                })
    
    improvements_df = pd.DataFrame(improvements)
    
    # Overall statistics
    overall_improvement = improvements_df['Improvement'].mean()
    overall_percent = improvements_df['Percent Improvement'].mean()
    
    # Test if improvement is significantly different from zero
    t_stat, p_val = ttest_1samp(improvements_df['Improvement'], 0)
    
    return {
        'overall_improvement': overall_improvement,
        'overall_percent_improvement': overall_percent,
        'n_comparisons': len(improvements_df),
        't_statistic': float(t_stat),
        'p_value': float(p_val),
        'significant': p_val < 0.05,
        'per_condition_improvements': improvements_df
    }


def save_statistical_results(paired_results, anova_results, overall_results, output_dir):
    """Save all statistical results to CSV and text files."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Save paired comparisons
    paired_path = os.path.join(output_dir, 'window_vs_base_paired_comparisons.csv')
    paired_results.to_csv(paired_path, index=False)
    print(f"Saved paired comparisons to {paired_path}")
    
    # Save summary of paired comparisons
    summary_path = os.path.join(output_dir, 'window_vs_base_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("WINDOW FEATURES vs BASE FEATURES - STATISTICAL ANALYSIS\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("OVERALL SUMMARY\n")
        f.write("-" * 80 + "\n")
        f.write(f"Overall mean improvement: {overall_results['overall_improvement']:.4f}\n")
        f.write(f"Overall percent improvement: {overall_results['overall_percent_improvement']:.2f}%\n")
        f.write(f"T-test vs zero: t={overall_results['t_statistic']:.4f}, p={overall_results['p_value']:.6f}\n")
        f.write(f"Significant improvement: {'YES' if overall_results['significant'] else 'NO'}\n")
        f.write(f"Number of comparisons: {overall_results['n_comparisons']}\n\n")
        
        f.write("PAIRED COMPARISONS SUMMARY\n")
        f.write("-" * 80 + "\n")
        total_comparisons = len(paired_results)
        sig_uncorrected = paired_results['Significant Uncorrected'].sum()
        sig_bonf = paired_results['Significant Bonferroni'].sum()
        sig_fdr = paired_results['Significant FDR'].sum()
        f.write(f"Total comparisons: {total_comparisons}\n")
        f.write(f"Significant improvements (uncorrected p < 0.05): {sig_uncorrected} ({100*sig_uncorrected/total_comparisons:.1f}%)\n")
        f.write(f"Significant improvements (Bonferroni corrected): {sig_bonf} ({100*sig_bonf/total_comparisons:.1f}%)\n")
        f.write(f"Significant improvements (FDR corrected): {sig_fdr} ({100*sig_fdr/total_comparisons:.1f}%)\n")
        f.write("\nNOTE: Bonferroni is conservative, FDR (Benjamini-Hochberg) is less conservative.\n")
        f.write("For publication, prefer FDR correction or report both.\n\n")
        
        # By window set
        f.write("BY WINDOW SET (FDR corrected):\n")
        for ws in WINDOW_SETS:
            ws_data = paired_results[paired_results['Window Set'] == ws]
            if len(ws_data) > 0:
                sig_count = ws_data['Significant FDR'].sum()
                mean_improvement = ws_data['Mean Difference'].mean()
                mean_percent = ws_data['Percent Improvement'].mean()
                f.write(f"  {ws.upper()}: {sig_count}/{len(ws_data)} significant (FDR), "
                       f"mean improvement: {mean_improvement:.4f} ({mean_percent:.2f}%)\n")
        f.write("\n")
        
        # By filter set
        f.write("BY FILTER SET (FDR corrected):\n")
        for fs in FILTER_SETS:
            fs_data = paired_results[paired_results['Filter Set'] == fs]
            if len(fs_data) > 0:
                sig_count = fs_data['Significant FDR'].sum()
                mean_improvement = fs_data['Mean Difference'].mean()
                mean_percent = fs_data['Percent Improvement'].mean()
                f.write(f"  {fs.capitalize()}: {sig_count}/{len(fs_data)} significant (FDR), "
                       f"mean improvement: {mean_improvement:.4f} ({mean_percent:.2f}%)\n")
        f.write("\n")
        
        f.write("DETAILED PAIRED COMPARISONS\n")
        f.write("-" * 80 + "\n")
        f.write("Format: p_uncorrected (p_fdr) [sig_marker]\n")
        f.write("sig_marker: *** p<0.001, ** p<0.01, * p<0.05 (FDR corrected), ns=not significant\n\n")
        for _, row in paired_results.iterrows():
            behavior_display = BEHAVIOR_DISPLAY_NAMES.get(row['Behavior'], row['Behavior'])
            # Use FDR corrected p-value for significance marker
            p_fdr_val = row['P Value FDR']
            sig_marker = "***" if p_fdr_val < 0.001 else "**" if p_fdr_val < 0.01 else "*" if row['Significant FDR'] else "ns"
            cohens_d_val = row["Cohen's d"]
            f.write(f"{behavior_display} | {row['Filter Set']} | {row['Window Set']}: "
                   f"Δ={row['Mean Difference']:.4f} ({row['Percent Improvement']:.2f}%), "
                   f"d={cohens_d_val:.3f} ({row['Effect Size']}), "
                   f"p={row['P Value']:.4f} (p_fdr={p_fdr_val:.4f}) {sig_marker}\n")
        
        f.write("\n\n")
        f.write("ANOVA RESULTS (per behavior/filter_set)\n")
        f.write("-" * 80 + "\n")
        for result in anova_results:
            behavior_display = BEHAVIOR_DISPLAY_NAMES.get(result['Behavior'], result['Behavior'])
            sig_marker = "***" if result['P Value'] < 0.001 else "**" if result['P Value'] < 0.01 else "*" if result['Significant'] else "ns"
            f.write(f"{behavior_display} | {result['Filter Set']}: "
                   f"F={result['F Statistic']:.4f}, p={result['P Value']:.6f} {sig_marker}\n")
            if result['Significant Pairs']:
                f.write(f"  Significant pairs: {result['Significant Pairs']}\n")
    
    print(f"Saved summary to {summary_path}")


def run_statistical_analysis(output_dir):
    """Run statistical analysis comparing window features vs base."""
    print("\n" + "=" * 80)
    print("RUNNING STATISTICAL ANALYSIS: Window Features vs Base")
    print("=" * 80 + "\n")
    
    print("Loading raw data...")
    raw_data = load_raw_data_for_stats(DATA_FOLDER, FILTER_SETS, METRIC)
    print(f"Loaded {len(raw_data)} rows of data")
    print(f"Behaviors: {raw_data['Behavior'].nunique()}")
    print(f"Filter sets: {raw_data['filter_set'].nunique()}")
    print(f"Window sets: {raw_data['window_set'].nunique()}\n")
    
    # Remove missing values
    raw_data = raw_data.dropna(subset=[METRIC])
    
    print("Running paired comparisons (each window set vs base)...")
    paired_results = paired_comparisons_per_condition(raw_data, METRIC)
    print(f"Completed {len(paired_results)} comparisons\n")
    
    print("Running ANOVA per condition...")
    anova_results = anova_per_condition(raw_data, METRIC)
    print(f"Completed {len(anova_results)} ANOVA tests\n")
    
    print("Running overall analysis...")
    overall_results = overall_mixed_effects_analysis(raw_data, METRIC)
    print("Completed overall analysis\n")
    
    print("Saving results...")
    save_statistical_results(paired_results, anova_results, overall_results, output_dir)
    
    print("\n" + "=" * 80)
    print("STATISTICAL ANALYSIS COMPLETE")
    print("=" * 80)
    print(f"\nOverall improvement: {overall_results['overall_improvement']:.4f} "
          f"({overall_results['overall_percent_improvement']:.2f}%)")
    print(f"Significant: {'YES' if overall_results['significant'] else 'NO'} "
          f"(p={overall_results['p_value']:.6f})")
    print(f"\nSignificant improvements (uncorrected): {paired_results['Significant Uncorrected'].sum()}/{len(paired_results)} "
          f"({100*paired_results['Significant Uncorrected'].sum()/len(paired_results):.1f}%)")
    print(f"Significant improvements (Bonferroni): {paired_results['Significant Bonferroni'].sum()}/{len(paired_results)} "
          f"({100*paired_results['Significant Bonferroni'].sum()/len(paired_results):.1f}%)")
    print(f"Significant improvements (FDR): {paired_results['Significant FDR'].sum()}/{len(paired_results)} "
          f"({100*paired_results['Significant FDR'].sum()/len(paired_results):.1f}%)")
    print("\nNOTE: For publication, use FDR-corrected p-values (less conservative than Bonferroni)")
    print()

# function for the plots
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot separate offsets and absolute values for keypoint and segmentation sets.")
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Directory to save output plots')
    parser.add_argument('--run_stats', action='store_true',
                        help='Run statistical analysis comparing window features vs base')
    args = parser.parse_args()
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    metric_df = load_behavior_metrics(
        DATA_FOLDER,
        [METRIC],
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
    
    # Run statistical analysis if requested
    if args.run_stats:
        run_statistical_analysis(output_dir)