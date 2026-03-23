"""
Plot all behaviors for both keypoint and segmentation sets, with base as baseline.
"""
import os
import warnings
import pandas as pd
import numpy as np
import plotnine as p9
from scipy.stats import friedmanchisquare, kruskal

# Try to import scikit-posthocs for Nemenyi test (post-hoc for Friedman)
try:
    import scikit_posthocs as sp
    HAS_SCIKIT_POSTHOCS = True
except ImportError:
    HAS_SCIKIT_POSTHOCS = False
    print("Warning: scikit-posthocs not available. Dunn's test will use manual implementation.")
from plotting_config import DATA_FOLDER, BEHAVIOR_ORDER, TRAINING_DATA_COUNTS, BEHAVIOR_DISPLAY_NAMES, METRICS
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


def create_behavior_faceted_absolute_plots_filterset_rows_keypoints_only(output_dir, behavior_order=None):
    """
    Create behavior-faceted absolute value plots for keypoints only, using the
    same layout style as `create_behavior_faceted_absolute_plots_filterset_rows_same_layout`
    but with the segmentation rows removed entirely. This writes to a different
    output filename so the original combined plot is preserved.
    """
    window_order = ['base', 'jabs', 'jaaba', 'fft', 'jabs_and_fft']
    color_map_keypoints = get_color_map(KEYPOINT_SET)
    # Add color for jabs_and_fft (between jabs and fft in the gradient)
    color_map_keypoints[f'{KEYPOINT_SET}_jabs_and_fft'] = '#7087A6'  # intermediate color between jabs and fft
    metric = METRIC

    metric_df_filtered = metric_df[(metric_df['Metric'] == metric)]
    data_keypoints = filter_and_prepare_data(
        metric_df_filtered, KEYPOINT_SET, behavior_order,
        exclude_window_sets=[]  # Include all window sets including jabs_and_fft
    )

    if data_keypoints.empty:
        print(f"No valid data available for absolute values in keypoints only. Skipping plot for metric {metric}.")
        return

    # Prepare data (only keypoints)
    data = data_keypoints.copy()
    data['Filter_Set_Facet'] = 'Keypoints'

    # Ensure consistent orders
    data['Window Set'] = pd.Categorical(data['Window Set'], categories=window_order, ordered=True)
    combination_order = [f'{KEYPOINT_SET}_{ws}' for ws in window_order]
    data['Combination'] = pd.Categorical(data['Combination'], categories=combination_order, ordered=True)

    # Add display names and enforce display order for facets
    data['Behavior_Display'] = data['Behavior'].map(BEHAVIOR_DISPLAY_NAMES)
    behavior_display_order = [BEHAVIOR_DISPLAY_NAMES.get(b, b) for b in (behavior_order or [])]
    data['Behavior_Display'] = pd.Categorical(data['Behavior_Display'], categories=behavior_display_order, ordered=True)

    # Compute error bars (Value ± Std or Sem, clipped to [0, 1]) if available
    err_col = 'Std' if 'Std' in data.columns else ('Sem' if 'Sem' in data.columns else None)
    if err_col:
        data['ymin'] = (data['Value'] - data[err_col]).clip(lower=0, upper=1)
        data['ymax'] = (data['Value'] + data[err_col]).clip(lower=0, upper=1)
    
    # Create combined facet variable for wrapping: Filter Set + Behavior
    # This allows us to have 4 behaviors per row
    data['Facet_Label'] = data['Filter_Set_Facet'] + ' - ' + data['Behavior_Display'].astype(str)
    # Create ordered list for proper sorting: only Keypoints behaviors
    facet_order = [f'Keypoints - {behavior}' for behavior in behavior_display_order]
    data['Facet_Label'] = pd.Categorical(data['Facet_Label'], categories=facet_order, ordered=True)

    # Create display name mapping for combinations
    combination_display_map = {
        'keypoints_base': 'Base',
        'keypoints_jabs': 'JABS',
        'keypoints_jaaba': 'JAABA',
        'keypoints_fft': 'FFT',
        'keypoints_jabs_and_fft': 'JABS + FFT'
    }

    # Build combined dataset with both absolute values and offsets stacked vertically
    abs_data = data.copy()
    abs_data['Measure'] = 'Absolute'
    abs_data['Y'] = abs_data['Value']

    off_data = data.copy()
    off_data['Measure'] = 'Offset'
    off_data['Y'] = off_data['Offset']

    plot_data = pd.concat([abs_data, off_data], ignore_index=True)

    try:
        plot = (
            p9.ggplot(plot_data, p9.aes(x='Window Set', y='Y', fill='Combination')) +
            p9.geom_bar(stat='identity', position='dodge') +
            # Error bars only for absolute values (if available)
            (
                p9.geom_errorbar(
                    p9.aes(ymin='ymin', ymax='ymax'),
                    data=abs_data if 'ymin' in abs_data.columns else None,
                    width=0.15,
                    size=0.4,
                    position=p9.position_dodge(width=0.9)
                )
                if 'ymin' in abs_data.columns
                else p9.theme()
            ) +
            p9.scale_fill_manual(
                values={k: color_map_keypoints[k] for k in combination_order},
                limits=combination_order,
                labels=combination_display_map,
                name='Window Sets'
            ) +
            p9.labs(
                title=f'{metric.capitalize()} Values and Offsets — Keypoints Only',
                x='',
                y=f'{metric.capitalize()} / Offset'
            ) +
            p9.facet_grid(
                'Measure ~ Facet_Label',
                scales='free_y',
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
            )
        )
        out_path = os.path.join(output_dir, f'behavior_faceted_absolute_filterset_rows_keypoints_only_{metric}.svg')
        plot.save(out_path, width=8, height=4)
    except Exception as e:
        import traceback
        print(f"Error while plotting behavior-faceted absolute/offset values for keypoints only (rows by filter set style) for metric {metric}: {e}")
        print(f"Traceback: {traceback.format_exc()}")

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

def create_behavior_faceted_absolute_plots_filterset_rows_same_layout(output_dir, behavior_order=None):
    """
    Create behavior-faceted absolute value plots with filter sets as rows (Keypoints above Segmentation)
    and behaviors as columns, per metric. Same layout as offset plot but showing absolute values.
    Bars are grouped by window set with the hard-coded colors, including base.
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
        'keypoints_base': 'Base',
        'keypoints_jabs': 'JABS',
        'keypoints_jaaba': 'JAABA',
        'keypoints_fft': 'FFT',
        'segmentation_base': 'Base',
        'segmentation_jabs': 'JABS',
        'segmentation_jaaba': 'JAABA',
        'segmentation_fft': 'FFT'
    }

    # Compute error bars (Value ± Std or Sem, clipped to [0, 1]) if available
    err_col = 'Std' if 'Std' in data.columns else ('Sem' if 'Sem' in data.columns else None)
    if err_col:
        data['ymin'] = (data['Value'] - data[err_col]).clip(lower=0, upper=1)
        data['ymax'] = (data['Value'] + data[err_col]).clip(lower=0, upper=1)

    try:
        plot = (
            p9.ggplot(data, p9.aes(x='Window Set', y='Value', fill='Combination')) +
            p9.geom_bar(stat='identity', position='dodge') +
            (p9.geom_errorbar(
                p9.aes(ymin='ymin', ymax='ymax'),
                width=0.15,
                size=0.4,
                position=p9.position_dodge(width=0.9)
            ) if 'ymin' in data.columns else p9.theme()) +
            p9.scale_fill_manual(
                values={k: color_map_combined[k] for k in combination_order}, 
                limits=combination_order,
                labels=combination_display_map,
                name='Window Sets'
            ) +
            p9.scale_y_continuous(breaks=[0, 0.5, 1.0], limits=(0.0, 1.0)) +
            p9.labs(
                title=f'Absolute {metric.capitalize()} Values — Keypoints (top) vs Segmentation (bottom)',
                x='', y=f'{metric.capitalize()}'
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
            )
        )
        out_path = os.path.join(output_dir, f'behavior_faceted_absolute_filterset_rows_same_layout_{metric}.svg')
        plot.save(out_path, width=8, height=7.5)
    except Exception as e:
        import traceback
        print(f"Error while plotting behavior-faceted absolute values (rows by filter set, same layout) for metric {metric}: {e}")
        print(f"Traceback: {traceback.format_exc()}")


# Statistical analysis functions
def dunns_test(groups_dict, p_adjust='bonferroni'):
    """
    Perform Dunn's test for pairwise comparisons after Kruskal-Wallis.
    Uses scikit-posthocs implementation.
    
    Args:
        groups_dict: dict mapping group names to arrays of values
        p_adjust: method for p-value adjustment (passed to scikit-posthocs)
    
    Returns:
        dict: {(group1, group2): {'p_adj': adjusted_p, 'significant': bool}}
    """
    if not HAS_SCIKIT_POSTHOCS:
        raise ImportError("scikit-posthocs is required for Dunn's test")
    
    # Prepare data in long format for scikit-posthocs
    dunn_data = []
    for group_name, values in groups_dict.items():
        for val in values:
            dunn_data.append({'group': group_name, 'value': val})
    dunn_df = pd.DataFrame(dunn_data)
    
    # Run Dunn's test using scikit-posthocs
    dunn_result = sp.posthoc_dunn(
        dunn_df,
        val_col='value',
        group_col='group',
        p_adjust=p_adjust
    )
    
    # Extract pairwise comparisons
    results = {}
    sorted_groups = sorted(groups_dict.keys())
    
    for i, group1 in enumerate(sorted_groups):
        for group2 in sorted_groups[i+1:]:
            # Try both directions in case matrix isn't symmetric
            p_adj = dunn_result.loc[group1, group2]
            if pd.isna(p_adj):
                p_adj = dunn_result.loc[group2, group1]
            
            if not pd.isna(p_adj):
                results[(group1, group2)] = {
                    'p_adj': float(p_adj),
                    'significant': p_adj < 0.05
                }
    
    return results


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




def detect_replicate_id(data):
    """
    Detect if there's a column that identifies replicates across window sets.
    Common names: 'replicate', 'instance', 'seed', 'run', 'fold', 'cv_fold', etc.
    
    Returns:
        str or None: Name of replicate ID column if found, None otherwise
    """
    # Check for common replicate ID column names (case-insensitive)
    possible_ids = ['replicate', 'instance', 'seed', 'run', 'fold', 'cv_fold', 'id', 'replicate_id', 
                     'fold_id', 'cross_validation_fold', 'cv_fold_id', 'split', 'train_split']
    
    # First try exact matches (case-sensitive)
    for col in possible_ids:
        if col in data.columns:
            return col
    
    # Then try case-insensitive matches
    data_cols_lower = {col.lower(): col for col in data.columns}
    for possible_id in possible_ids:
        if possible_id.lower() in data_cols_lower:
            return data_cols_lower[possible_id.lower()]
    
    return None


def check_repeated_measures_structure(data, behavior, filter_set, replicate_id_col, window_sets):
    """
    Check if data has repeated measures structure (same replicates across window sets).
    
    Returns:
        bool: True if repeated measures structure detected, False otherwise
    """
    behavior_data = data[
        (data['Behavior'] == behavior) & 
        (data['filter_set'] == filter_set)
    ].copy()
    
    if behavior_data.empty or replicate_id_col is None:
        return False
    
    # Check if same replicate IDs appear in multiple window sets
    replicate_ids_by_window = {}
    for ws in window_sets:
        ws_data = behavior_data[behavior_data['window_set'] == ws]
        if not ws_data.empty and replicate_id_col in ws_data.columns:
            replicate_ids_by_window[ws] = set(ws_data[replicate_id_col].dropna().unique())
    
    if len(replicate_ids_by_window) < 2:
        return False
    
    # Check for overlap: if any replicate ID appears in multiple window sets, it's repeated measures
    all_ids = set()
    for ids in replicate_ids_by_window.values():
        if all_ids:
            if ids & all_ids:  # Intersection found
                return True
        all_ids.update(ids)
    
    return False


def friedman_per_condition(data, metric_col='f1', replicate_id_col=None, posthoc_control_only=False):
    """
    Run Friedman test for each behavior/filter_set combination.
    Friedman test is appropriate for repeated measures (same replicates across window sets).
    
    Returns:
        tuple: (friedman_df, posthoc_df) DataFrames with results
    """
    results = []
    posthoc_results_list = []
    
    window_sets_all = [BASE_WINDOW_SET] + WINDOW_SETS
    
    for behavior in data['Behavior'].unique():
        for filter_set in data['filter_set'].unique():
            behavior_data = data[
                (data['Behavior'] == behavior) & 
                (data['filter_set'] == filter_set)
            ].copy()
            
            if behavior_data.empty:
                continue
            
            # Always assume paired data (same folds across window sets)
            # If no replicate ID found, create temporary one based on row order
            if replicate_id_col is None or replicate_id_col not in behavior_data.columns:
                behavior_data['_temp_replicate_id'] = behavior_data.groupby('window_set').cumcount()
                replicate_id_col = '_temp_replicate_id'
            
            # Prepare data for Friedman test: need wide format with replicates as rows
            # and window sets as columns
            try:
                # Pivot to wide format: replicate_id x window_set
                if replicate_id_col:
                    pivot_data = behavior_data.pivot_table(
                        index=replicate_id_col,
                        columns='window_set',
                        values=metric_col,
                        aggfunc='mean'  # In case of duplicates
                    )
                else:
                    # If no replicate ID, create one from index
                    behavior_data['_temp_replicate_id'] = behavior_data.groupby('window_set').cumcount()
                    pivot_data = behavior_data.pivot_table(
                        index='_temp_replicate_id',
                        columns='window_set',
                        values=metric_col,
                        aggfunc='mean'
                    )
                
                # Filter to only include window sets we want to test
                pivot_data = pivot_data[[ws for ws in window_sets_all if ws in pivot_data.columns]]
                
                # Remove rows with any missing values (Friedman requires complete cases)
                pivot_data = pivot_data.dropna()
                
                if len(pivot_data) < 2 or len(pivot_data.columns) < 2:
                    continue
                
                # Run Friedman test
                groups = [pivot_data[col].values for col in pivot_data.columns]
                stat, p_val = friedmanchisquare(*groups)
                
                # Calculate summary statistics
                summary_stats = {}
                for ws in pivot_data.columns:
                    values = pivot_data[ws].dropna()
                    if len(values) > 0:
                        summary_stats[ws] = {
                            'mean': float(np.mean(values)),
                            'std': float(np.std(values, ddof=1)),
                            'n': len(values),
                            'sem': float(np.std(values, ddof=1) / np.sqrt(len(values)))
                        }
                
                # Post-hoc: Nemenyi test (standard post-hoc for Friedman test)
                # Tests ALL pairwise comparisons (base vs jabs, base vs jaaba, base vs fft,
                # jabs vs jaaba, jabs vs fft, jaaba vs fft)
                significant_pairs = []
                
                if HAS_SCIKIT_POSTHOCS and len(pivot_data.columns) > 1:
                    try:
                        # Nemenyi test expects wide-format DataFrame (replicates as rows, groups as columns)
                        # pivot_data is already in the correct format
                        # Run Nemenyi test using scikit-posthocs
                        # The function expects a DataFrame with groups as columns and blocks/replicates as rows
                        nemenyi_result = sp.posthoc_nemenyi_friedman(pivot_data)
                        
                        # Extract ALL pairwise comparisons (only upper triangle to avoid duplicates)
                        group_names = list(nemenyi_result.index)
                        for i, group1 in enumerate(group_names):
                            for j, group2 in enumerate(group_names):
                                if i < j:  # Only upper triangle (excludes diagonal)
                                    p_adj = nemenyi_result.loc[group1, group2]
                                    # Handle potential NaN or asymmetry
                                    if pd.isna(p_adj):
                                        p_adj = nemenyi_result.loc[group2, group1]
                                    
                                    if not pd.isna(p_adj):
                                        p_adj = float(p_adj)
                                        
                                        # Ensure p-value is between 0 and 1 (safety check)
                                        if p_adj > 1.0:
                                            p_adj = 1.0
                                        elif p_adj < 0.0:
                                            p_adj = 0.0
                                        
                                        is_sig = p_adj < 0.05
                                        
                                        # Calculate mean difference
                                        mean1 = summary_stats.get(group1, {}).get('mean', 0)
                                        mean2 = summary_stats.get(group2, {}).get('mean', 0)
                                        meandiff = mean2 - mean1
                                        
                                        posthoc_results_list.append({
                                            'Behavior': behavior,
                                            'Filter Set': filter_set,
                                            'Group 1': group1,
                                            'Group 2': group2,
                                            'Mean Difference': meandiff,
                                            'P Value (Nemenyi)': p_adj,
                                            'Test': 'Nemenyi',
                                            'Significant': is_sig
                                        })
                                        
                                        if is_sig:
                                            significant_pairs.append((group1, group2))
                    except Exception as e:
                        # Print error for debugging
                        import traceback
                        print(f"Warning: Nemenyi test failed for {behavior}/{filter_set}: {e}")
                        print(f"  Traceback: {traceback.format_exc()}")
                        pass
                
                # Determine significance marker
                sig_marker = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
                
                results.append({
                    'Behavior': behavior,
                    'Filter Set': filter_set,
                    'Test': 'Friedman',
                    'Statistic': float(stat),
                    'P Value': float(p_val),
                    'Significant': p_val < 0.05,
                    'Significance Marker': sig_marker,
                    'N Replicates': len(pivot_data),
                    'N Groups': len(pivot_data.columns),
                    'Groups': ', '.join(sorted(pivot_data.columns)),
                    'N Significant Pairs': len(significant_pairs),
                    'Significant Pairs': str(significant_pairs) if significant_pairs else 'None',
                    'Base Mean': summary_stats.get(BASE_WINDOW_SET, {}).get('mean', np.nan),
                    'Base Std': summary_stats.get(BASE_WINDOW_SET, {}).get('std', np.nan),
                    'Base N': summary_stats.get(BASE_WINDOW_SET, {}).get('n', 0),
                })
            except Exception:
                # Skip if Friedman test fails (e.g., insufficient data)
                continue
    
    friedman_df = pd.DataFrame(results)
    posthoc_df = pd.DataFrame(posthoc_results_list) if posthoc_results_list else pd.DataFrame()
    
    # Also return summary stats for CLD computation
    # We'll extract means from the results DataFrame
    return friedman_df, posthoc_df


def kruskal_wallis_per_condition(data, metric_col='f1'):
    """
    Run Kruskal-Wallis test for each behavior/filter_set combination.
    Kruskal-Wallis is appropriate for independent samples (non-parametric alternative to ANOVA).
    
    Returns:
        tuple: (kw_df, posthoc_df) DataFrames with results
    """
    results = []
    posthoc_results_list = []
    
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
                    groups[ws] = ws_data.values
            
            if len(groups) < 2:
                continue
            
            # Run Kruskal-Wallis test
            group_arrays = list(groups.values())
            stat, p_val = kruskal(*group_arrays)
            
            # Calculate summary statistics
            summary_stats = {}
            for ws, values in groups.items():
                summary_stats[ws] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values, ddof=1)),
                    'n': len(values),
                    'sem': float(np.std(values, ddof=1) / np.sqrt(len(values)))
                }
            
            # Post-hoc Dunn's test
            significant_pairs = []
            
            # Prepare groups dict for Dunn's test (convert to arrays)
            groups_dict = {ws: np.array(values) for ws, values in groups.items()}
            
            if len(groups_dict) > 1:
                try:
                    dunn_results = dunns_test(groups_dict, p_adjust='bonferroni')
                    
                    # Extract pairwise comparisons
                    for (group1, group2), result in dunn_results.items():
                        p_adj = result['p_adj']
                        is_sig = result['significant']
                        
                        # Calculate mean difference
                        mean1 = summary_stats.get(group1, {}).get('mean', 0)
                        mean2 = summary_stats.get(group2, {}).get('mean', 0)
                        meandiff = mean1 - mean2
                        
                        posthoc_results_list.append({
                            'Behavior': behavior,
                            'Filter Set': filter_set,
                            'Group 1': group1,
                            'Group 2': group2,
                            'Mean Difference': meandiff,
                            'P Value (Dunn)': p_adj,
                            'Significant': is_sig
                        })
                        
                        if is_sig:
                            significant_pairs.append((group1, group2))
                except Exception:
                    pass  # Skip post-hoc if it fails
            
            # Determine significance marker
            sig_marker = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
            
            results.append({
                'Behavior': behavior,
                'Filter Set': filter_set,
                'Test': 'Kruskal-Wallis',
                'Statistic': float(stat),
                'P Value': float(p_val),
                'Significant': p_val < 0.05,
                'Significance Marker': sig_marker,
                'N Groups': len(groups),
                'Groups': ', '.join(sorted(groups.keys())),
                'N Significant Pairs': len(significant_pairs),
                'Significant Pairs': str(significant_pairs) if significant_pairs else 'None',
                'Base Mean': summary_stats.get(BASE_WINDOW_SET, {}).get('mean', np.nan),
                'Base Std': summary_stats.get(BASE_WINDOW_SET, {}).get('std', np.nan),
                'Base N': summary_stats.get(BASE_WINDOW_SET, {}).get('n', 0),
            })
    
    kw_df = pd.DataFrame(results)
    posthoc_df = pd.DataFrame(posthoc_results_list) if posthoc_results_list else pd.DataFrame()
    
    return kw_df, posthoc_df


def nonparametric_tests_per_condition(data, metric_col='f1'):
    """
    Run Friedman test for all conditions (assumes paired/repeated measures data).
    Tests are run separately for each behavior and filter_set combination.
    
    Args:
        data: DataFrame with the data
        metric_col: column name for the metric to test
    
    Returns:
        tuple: (test_df, posthoc_df) DataFrames with results
    """
    # Detect replicate ID column
    replicate_id_col = detect_replicate_id(data)
    
    # If no replicate ID found, create one based on row order
    # This assumes rows are in the same order across window sets for the same behavior/filter_set
    if replicate_id_col is None:
        print("Warning: No replicate ID column found. Creating replicate IDs based on row order.")
        print("  This assumes rows are matched across window sets (same fold order).")
        data = data.copy()
        # Create replicate IDs by grouping by behavior, filter_set, and window_set, then counting
        # This assumes the same fold order across window sets
        data['_temp_replicate_id'] = data.groupby(['Behavior', 'filter_set', 'window_set']).cumcount()
        replicate_id_col = '_temp_replicate_id'
    
    # Always use Friedman test (assumes paired data)
    friedman_df, friedman_posthoc = friedman_per_condition(data, metric_col, replicate_id_col)
    
    return friedman_df, friedman_posthoc


def compute_cld_from_posthoc(groups, significant_pairs):
    """
    Compute Compact Letter Display (CLD) for post-hoc test results.
    
    Groups that share a letter are NOT significantly different from each other.
    Groups with NO shared letters ARE significantly different.
    
    Args:
        groups: list of group names
        significant_pairs: list of tuples (group1, group2) that are significantly different
    
    Returns:
        dict mapping group name to CLD string (e.g., 'a', 'ab', 'b', 'bc', etc.)
    """
    if not groups:
        return {}
    
    import string
    groups = list(groups)
    
    # Build set of significant pairs for fast lookup (normalized to sorted tuples)
    sig_set = set()
    for g1, g2 in significant_pairs:
        sig_set.add(tuple(sorted([g1, g2])))
    
    # Helper function to check if two groups are NOT significantly different
    def not_significantly_different(g1, g2):
        return tuple(sorted([g1, g2])) not in sig_set
    
    # Generate letter labels: a, b, c, ..., z, aa, ab, ...
    letters_base = string.ascii_lowercase
    
    def get_letter(idx):
        """Get letter at index idx, supporting unlimited letters."""
        if idx < len(letters_base):
            return letters_base[idx]
        # For indices beyond 'z', use combinations: aa, ab, ac, ...
        n_base = len(letters_base)
        result = ''
        n = idx
        while True:
            result = letters_base[n % n_base] + result
            n = n // n_base - 1
            if n < 0:
                break
        return result
    
    # Initialize: each group starts with empty set of letters
    group_letters = {g: set() for g in groups}
    
    # Strategy: For each letter, assign it to a maximal set of groups that are
    # pairwise NOT significantly different from each other
    letter_idx = 0
    unassigned_groups = set(groups)
    
    while unassigned_groups:
        current_letter = get_letter(letter_idx)
        
        # Find a maximal set of groups that can share this letter
        candidates = list(unassigned_groups)
        
        if not candidates:
            break
        
        # Greedy approach: start with first candidate and add compatible groups
        current_group_set = [candidates[0]]
        
        for candidate in candidates[1:]:
            # Check if candidate is compatible with all groups in current_group_set
            compatible = True
            for existing_group in current_group_set:
                if not not_significantly_different(candidate, existing_group):
                    compatible = False
                    break
            
            if compatible:
                current_group_set.append(candidate)
        
        # Assign this letter to all groups in current_group_set
        for g in current_group_set:
            group_letters[g].add(current_letter)
            unassigned_groups.discard(g)
        
        letter_idx += 1
    
    # Also need to ensure that groups that ARE NOT significantly different DO share at least one letter
    # The above algorithm handles unassigned groups, but we need to verify all pairs
    max_iterations = len(groups) * 5
    iteration = 0
    
    while iteration < max_iterations:
        iteration += 1
        needs_fix = False
        
        # Check all pairs of groups that should share a letter but don't
        for i, g1 in enumerate(groups):
            for g2 in groups[i+1:]:
                if not_significantly_different(g1, g2):
                    # These groups should share at least one letter
                    if not group_letters[g1].intersection(group_letters[g2]):
                        # They don't share any letters - we need to fix this
                        needs_fix = True
                        
                        # Find a letter that g1 has and check if g2 can have it
                        assigned = False
                        for letter in group_letters[g1]:
                            # Check if g2 can have this letter
                            can_assign = True
                            for other_group in groups:
                                if other_group == g2:
                                    continue
                                if letter in group_letters[other_group]:
                                    # Check if g2 and other_group are significantly different
                                    if not not_significantly_different(g2, other_group):
                                        can_assign = False
                                        break
                            
                            if can_assign:
                                group_letters[g2].add(letter)
                                assigned = True
                                break
                        
                        # If we couldn't assign any of g1's letters to g2, try g2's letters for g1
                        if not assigned:
                            for letter in group_letters[g2]:
                                can_assign = True
                                for other_group in groups:
                                    if other_group == g1:
                                        continue
                                    if letter in group_letters[other_group]:
                                        if not not_significantly_different(g1, other_group):
                                            can_assign = False
                                            break
                                
                                if can_assign:
                                    group_letters[g1].add(letter)
                                    assigned = True
                                    break
                        
                        # If still not assigned, create a new letter for both
                        if not assigned:
                            new_letter = get_letter(letter_idx)
                            group_letters[g1].add(new_letter)
                            group_letters[g2].add(new_letter)
                            letter_idx += 1
        
        if not needs_fix:
            break
    
    # Convert sets to sorted strings (e.g., {'a', 'b'} -> 'ab')
    cld_dict = {}
    for g in groups:
        sorted_letters = sorted(group_letters[g])
        cld_dict[g] = ''.join(sorted_letters) if sorted_letters else ''
    
    return cld_dict


def save_nonparametric_results(nonparam_results, posthoc_results, output_dir, raw_data=None, metric_col='f1'):
    """Save Friedman test results to CSV and text files."""
    os.makedirs(output_dir, exist_ok=True)
    
    if nonparam_results.empty:
        print("No non-parametric test results to save.")
        return
    
    # Save test results
    test_path = os.path.join(output_dir, 'nonparametric_test_results_per_behavior.csv')
    nonparam_results.to_csv(test_path, index=False)
    print(f"Saved non-parametric test results to {test_path}")
    
    # Save post-hoc Nemenyi test results
    if not posthoc_results.empty:
        posthoc_path = os.path.join(output_dir, 'nemenyi_posthoc_comparisons.csv')
        posthoc_results.to_csv(posthoc_path, index=False)
        print(f"Saved post-hoc Nemenyi test results to {posthoc_path}")
        
        # Save only significant comparisons
        sig_posthoc = posthoc_results[posthoc_results['Significant']]
        if not sig_posthoc.empty:
            sig_posthoc_path = os.path.join(output_dir, 'nemenyi_posthoc_significant_only.csv')
            sig_posthoc.to_csv(sig_posthoc_path, index=False)
            print(f"Saved significant post-hoc Nemenyi comparisons to {sig_posthoc_path}")
        
        # Compute and save CLD (Compact Letter Display) for each behavior/filter_set
        cld_results = []
        for behavior in posthoc_results['Behavior'].unique():
            for filter_set in posthoc_results['Filter Set'].unique():
                behavior_posthoc = posthoc_results[
                    (posthoc_results['Behavior'] == behavior) & 
                    (posthoc_results['Filter Set'] == filter_set)
                ]
                
                if behavior_posthoc.empty:
                    continue
                
                # Get all unique groups (window sets) for this behavior/filter_set
                all_groups = set(behavior_posthoc['Group 1'].unique()) | set(behavior_posthoc['Group 2'].unique())
                
                # Get significant pairs
                sig_pairs = []
                for _, row in behavior_posthoc.iterrows():
                    if row['Significant']:
                        sig_pairs.append((row['Group 1'], row['Group 2']))
                
                # Compute CLD
                cld_dict = compute_cld_from_posthoc(all_groups, sig_pairs)
                
                # Get means for each window set from raw data if available
                group_means = {}
                if raw_data is not None:
                    behavior_data = raw_data[
                        (raw_data['Behavior'] == behavior) & 
                        (raw_data['filter_set'] == filter_set)
                    ]
                    for group in all_groups:
                        group_data = behavior_data[behavior_data['window_set'] == group]
                        if not group_data.empty and metric_col in group_data.columns:
                            group_means[group] = group_data[metric_col].mean()
                
                # Add CLD for each group
                for group in sorted(all_groups):
                    cld_results.append({
                        'Behavior': behavior,
                        'Filter Set': filter_set,
                        'Window Set': group,
                        'CLD': cld_dict.get(group, ''),
                        'Mean': group_means.get(group, np.nan),
                        'N Significant Pairs': len([p for p in sig_pairs if group in p])
                    })
        
        if cld_results:
            cld_df = pd.DataFrame(cld_results)
            cld_path = os.path.join(output_dir, 'nemenyi_cld_per_group.csv')
            cld_df.to_csv(cld_path, index=False)
            print(f"Saved CLD (Compact Letter Display) to {cld_path}")
    
    # Save summary
    summary_path = os.path.join(output_dir, 'nonparametric_test_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("FRIEDMAN TEST: Window Sets Comparison (base vs jabs vs fft vs jaaba)\n")
        f.write("=" * 80 + "\n\n")
        f.write("Test used: Friedman test (assumes paired/repeated measures data)\n")
        f.write("  - Same training folds/annotations across all window sets\n")
        f.write("  - Tests run separately for each behavior and filter_set (keypoints vs segmentation)\n")
        f.write("  - Post-hoc: Nemenyi test (standard post-hoc for Friedman, tests all pairwise comparisons)\n")
        f.write("    Note: Tests all pairs including base vs each window set AND window sets vs each other\n\n")
        
        f.write("TEST RESULTS SUMMARY\n")
        f.write("-" * 80 + "\n")
        total_tests = len(nonparam_results)
        sig_count = nonparam_results['Significant'].sum()
        f.write(f"Total tests: {total_tests}\n")
        f.write(f"Significant tests (p < 0.05): {sig_count} ({100*sig_count/total_tests:.1f}%)\n")
        f.write(f"Significance markers: *** p<0.001, ** p<0.01, * p<0.05, ns=not significant\n\n")
        
        
        # By filter set
        f.write("BY FILTER SET:\n")
        for fs in FILTER_SETS:
            fs_data = nonparam_results[nonparam_results['Filter Set'] == fs]
            if len(fs_data) > 0:
                sig_count_fs = fs_data['Significant'].sum()
                f.write(f"  {fs.capitalize()}: {sig_count_fs}/{len(fs_data)} significant tests "
                       f"({100*sig_count_fs/len(fs_data):.1f}%)\n")
        f.write("\n")
        
        f.write("DETAILED TEST RESULTS (per behavior/filter_set)\n")
        f.write("-" * 80 + "\n")
        f.write("Format: Test type, statistic, p-value [sig_marker], significant pairs from Nemenyi test\n\n")
        for _, row in nonparam_results.iterrows():
            behavior_display = BEHAVIOR_DISPLAY_NAMES.get(row['Behavior'], row['Behavior'])
            test_name = row.get('Test', 'Unknown')
            stat_name = 'Statistic' if 'Statistic' in row else 'F Statistic'
            f.write(f"{behavior_display} | {row['Filter Set']} | {test_name}: ")
            f.write(f"{stat_name}={row[stat_name]:.4f}, p={row['P Value']:.6f} [{row['Significance Marker']}]\n")
            f.write(f"  Groups compared: {row['Groups']}\n")
            if 'Base Mean' in row:
                f.write(f"  Base mean: {row['Base Mean']:.4f} ± {row.get('Base Std', np.nan):.4f} (n={row.get('Base N', 0)})\n")
            if row.get('N Significant Pairs', 0) > 0:
                f.write(f"  Significant pairs (Nemenyi test): {row['Significant Pairs']}\n")
            else:
                f.write(f"  No significant pairwise differences (Nemenyi test)\n")
            f.write("\n")
        
        if not posthoc_results.empty:
            f.write("\n\n")
            f.write("DETAILED POST-HOC NEMENYI TEST COMPARISONS\n")
            f.write("-" * 80 + "\n")
            f.write("All pairwise comparisons with Nemenyi test (standard post-hoc for Friedman)\n\n")
            
            # Show significant comparisons first, grouped by behavior
            sig_posthoc = posthoc_results[posthoc_results['Significant']]
            if not sig_posthoc.empty:
                f.write("SIGNIFICANT PAIRWISE COMPARISONS (p < 0.05):\n")
                f.write("-" * 80 + "\n")
                # Sort by behavior, then filter set, then p-value
                sig_posthoc_sorted = sig_posthoc.sort_values(
                    by=['Behavior', 'Filter Set', 'P Value (Nemenyi)' if 'P Value (Nemenyi)' in sig_posthoc.columns else 'P Value (Wilcoxon)'],
                    ascending=[True, True, True]
                )
                for _, row in sig_posthoc_sorted.iterrows():
                    behavior_display = BEHAVIOR_DISPLAY_NAMES.get(row['Behavior'], row['Behavior'])
                    p_val_col = 'P Value (Nemenyi)' if 'P Value (Nemenyi)' in row else ('P Value (Wilcoxon)' if 'P Value (Wilcoxon)' in row else 'P Value (Dunn)')
                    p_val = row[p_val_col]
                    sig_marker = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*"
                    f.write(f"{behavior_display} | {row['Filter Set']}: {row['Group 1']} vs {row['Group 2']}: "
                           f"Δ={row['Mean Difference']:.4f}, "
                           f"p={p_val:.6f} [{sig_marker}]\n")
                f.write("\n")
            else:
                f.write("No significant pairwise comparisons found.\n\n")
            
            # Show all comparisons (including non-significant)
            f.write("ALL PAIRWISE COMPARISONS:\n")
            f.write("-" * 80 + "\n")
            for _, row in posthoc_results.iterrows():
                behavior_display = BEHAVIOR_DISPLAY_NAMES.get(row['Behavior'], row['Behavior'])
                p_val_col = 'P Value (Nemenyi)' if 'P Value (Nemenyi)' in row else ('P Value (Wilcoxon)' if 'P Value (Wilcoxon)' in row else 'P Value (Dunn)')
                p_val = row[p_val_col]
                sig_marker = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if row['Significant'] else "ns"
                f.write(f"{behavior_display} | {row['Filter Set']}: {row['Group 1']} vs {row['Group 2']}: "
                       f"Δ={row['Mean Difference']:.4f}, "
                       f"p={p_val:.6f} [{sig_marker}]\n")
    
    print(f"Saved non-parametric test summary to {summary_path}")


def save_metric_summary_table(output_dir):
    """
    Save a summary table of metrics (mean, std, sem, etc.) per behavior,
    filter set, window set, and metric (all metrics defined in plotting_config.METRICS),
    then pivot it into a manuscript-friendly wide table with one row per
    behavior × filter-set × window-set and columns:
      Behavior, Window Feature Type, Acc, Pr, Re, F1, ROC AUC
    """
    # Load all metrics for both keypoints and segmentation without
    # disturbing the globally loaded metric_df used for plotting.
    all_metric_df = load_behavior_metrics(
        DATA_FOLDER,
        METRICS,
        [KEYPOINT_SET, SEGMENTATION_SET],
        TRAINING_DATA_COUNTS,
    )

    # Keep only metrics we care about for the manuscript table
    wanted_metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    metric_df_filtered = all_metric_df[all_metric_df['Metric'].isin(wanted_metrics)].copy()

    # Use Std when available, otherwise fall back to Sem, to match the error bars
    metric_df_filtered['Err'] = metric_df_filtered['Std'].fillna(metric_df_filtered['Sem'])

    # Pivot to wide format for means: one row per Behavior × Filter Set × Window Set
    value_wide = (
        metric_df_filtered
        .pivot_table(
            index=['Behavior', 'Filter Set', 'Window Set'],
            columns='Metric',
            values='Value'
        )
        .reset_index()
    )
    value_wide.columns.name = None

    # Pivot to wide format for errors (Std/Sem)
    err_wide = (
        metric_df_filtered
        .pivot_table(
            index=['Behavior', 'Filter Set', 'Window Set'],
            columns='Metric',
            values='Err'
        )
        .reset_index()
    )
    err_wide.columns.name = None

    # Rename error columns so we can distinguish them after merge
    for m in wanted_metrics:
        if m in err_wide.columns:
            err_wide.rename(columns={m: f'{m}_Err'}, inplace=True)

    # Merge means and errors
    metric_wide = value_wide.merge(
        err_wide,
        on=['Behavior', 'Filter Set', 'Window Set'],
        how='left'
    )

    # Preserve raw behavior IDs for ordering using BEHAVIOR_ORDER
    metric_wide['Behavior_Key'] = metric_wide['Behavior']

    # Map raw behavior IDs to display names for manuscript-friendly labels
    metric_wide['Behavior'] = metric_wide['Behavior'].map(
        BEHAVIOR_DISPLAY_NAMES
    ).fillna(metric_wide['Behavior'])

    # Remove dataset prefixes from rearing behavior names (citations will distinguish them)
    rearing_rename_map = {
        'JABS Supported Rearing': 'Supported Rearing',
        'JABS Unsupported Rearing': 'Unsupported Rearing',
        'Sturman Supported Rearing': 'Supported Rearing',
        'Sturman Unsupported Rearing': 'Unsupported Rearing',
    }
    metric_wide['Behavior'] = metric_wide['Behavior'].map(rearing_rename_map).fillna(metric_wide['Behavior'])

    # Append behavior-specific citations to the behavior label for LaTeX, based on raw IDs
    behavior_citation_map_by_key = {
        'rearing_supported': r'\cite{choudhary2025jax}',
        'rearing_unsupported': r'\cite{choudhary2025jax}',
        'scratch': r'\cite{choudhary2025jax}',
        'left_turn': r'\cite{choudhary2025jax}',
        'right_turn': r'\cite{choudhary2025jax}',
        'Supported': r'\cite{sturman2020deep}',
        'Unsupported': r'\cite{sturman2020deep}',
    }
    metric_wide['Behavior'] = metric_wide.apply(
        lambda row: f"{row['Behavior']} {behavior_citation_map_by_key[row['Behavior_Key']]}"
        if row['Behavior_Key'] in behavior_citation_map_by_key else row['Behavior'],
        axis=1
    )

    # Build formatted mean ± std strings rounded to 2 decimal places
    display_map = {
        'accuracy': 'Acc',
        'precision': 'Pr',
        'recall': 'Re',
        'f1': 'F1',
        'roc_auc': 'ROC AUC',
    }

    # Compute "best" flags per behavior/filter-set group (before string formatting).
    # IMPORTANT: These are computed using the same rounded values that appear in the CSV:
    #   - Compare means after rounding to 2 decimals
    #   - If tied, compare errors after rounding to 2 decimals (smaller is better)
    # This ensures the "is_best_*" flags match what you'd bold in the manuscript table.
    best_flag_map = {
        'accuracy': 'is_best_acc',
        'precision': 'is_best_pr',
        'recall': 'is_best_re',
        'f1': 'is_best_f1',
        'roc_auc': 'is_best_auc',
    }
    for metric_name, flag_col in best_flag_map.items():
        if metric_name not in metric_wide.columns:
            continue
        err_col_name = f'{metric_name}_Err'

        def _mark_best(group: pd.DataFrame, _metric_name=metric_name, _err_col_name=err_col_name) -> pd.Series:
            # Handle groups with all-NaN gracefully
            if group[_metric_name].notna().sum() == 0:
                return pd.Series(0, index=group.index)

            mean_r = group[_metric_name].round(2)
            max_mean_r = mean_r.max()
            best_mask = mean_r == max_mean_r

            # If multiple share the same best mean and we have error estimates,
            # choose those with the smallest error.
            if _err_col_name in group.columns and best_mask.sum() > 1:
                err_r = group[_err_col_name].round(2)
                candidate_errs = err_r[best_mask]
                # If all candidate errors are NaN, keep all; otherwise pick min error
                if candidate_errs.notna().any():
                    min_err = candidate_errs.min()
                    best_mask = best_mask & (err_r == min_err)

            return best_mask.astype(int)

        metric_wide[flag_col] = (
            metric_wide
            .groupby(['Behavior_Key', 'Filter Set'], group_keys=False)
            .apply(_mark_best)
        )

    for metric_name, out_col in display_map.items():
        if metric_name not in metric_wide.columns:
            continue
        mean_col = metric_name
        err_col = f'{metric_name}_Err'

        means = metric_wide[mean_col]
        errs = metric_wide[err_col] if err_col in metric_wide.columns else None

        # Start with just the rounded mean
        formatted = means.round(2).map(lambda v: f'{v:.2f}' if pd.notna(v) else '')

        # If we have error values, append " ± err" only when error is not NaN and not zero
        if errs is not None:
            # Only add "± err" where we have valid non-zero error values
            mask = errs.notna() & (errs > 0)
            formatted_err = errs.round(2).map(lambda v: f'{v:.2f}' if pd.notna(v) else '')
            # Only add "± err" where mask is True and formatted_err is non-empty
            formatted = formatted.where(
                ~mask,
                formatted + ' ± ' + formatted_err
            )

        metric_wide[out_col] = formatted

    # Create separate columns for feature-set icon path and citation
    icon_map = {
        KEYPOINT_SET: r'JABS_Skeleton.png',
        SEGMENTATION_SET: r'Segmentation.png',
    }
    citation_map = {
        KEYPOINT_SET: r'\cite{choudhary2025jax}',
        SEGMENTATION_SET: r'\cite{geuther2022high}',
    }
    metric_wide['Icon'] = metric_wide['Filter Set'].map(icon_map).fillna('')
    metric_wide['Citation'] = metric_wide['Filter Set'].map(citation_map).fillna('')

    # Rename window set column for clarity
    metric_wide = metric_wide.rename(columns={'Window Set': 'Window Feature Set'})
    
    # Replace underscores with spaces, then apply manuscript-friendly capitalization
    # (preserves the same sort order logic defined below).
    metric_wide['Window Feature Set'] = metric_wide['Window Feature Set'].str.replace('_', ' ', regex=False)
    window_display_map = {
        'base': 'Base',
        'jabs': 'JABS',
        'jaaba': 'JAABA',
        'fft': 'FFT',
        'jabs and fft': 'JABS and FFT',
    }
    metric_wide['Window Feature Set'] = metric_wide['Window Feature Set'].map(
        window_display_map
    ).fillna(metric_wide['Window Feature Set'])

    # Apply desired behavior ordering from plotting_config.BEHAVIOR_ORDER
    behavior_order = BEHAVIOR_ORDER
    metric_wide['Behavior_Sort'] = pd.Categorical(
        metric_wide['Behavior_Key'],
        categories=behavior_order,
        ordered=True,
    )

    # Desired window feature order within each behavior/filter set
    window_order = ['Base', 'JABS', 'JAABA', 'FFT', 'JABS and FFT']
    metric_wide['Window_Sort'] = pd.Categorical(
        metric_wide['Window Feature Set'],
        categories=window_order,
        ordered=True,
    )

    # Ensure keypoints rows come before segmentation rows
    filter_order = [KEYPOINT_SET, SEGMENTATION_SET]
    metric_wide['Filter_Sort'] = pd.Categorical(
        metric_wide['Filter Set'],
        categories=filter_order,
        ordered=True,
    )

    metric_wide_for_table = metric_wide[[
        'Icon',
        'Citation',
        'Behavior',
        'Window Feature Set',
        'Acc',
        'Pr',
        'Re',
        'F1',
        'ROC AUC',
        'is_best_acc',
        'is_best_pr',
        'is_best_re',
        'is_best_f1',
        'is_best_auc',
        'Behavior_Sort',
        'Filter_Sort',
        'Window_Sort',
    ]].sort_values(
        ['Behavior_Sort', 'Filter_Sort', 'Window_Sort']
    ).drop(columns=['Behavior_Sort', 'Filter_Sort', 'Window_Sort'])

    out_path = os.path.join(output_dir, 'metric_summary_pivot_for_table.csv')
    metric_wide_for_table.to_csv(out_path, index=False)
    print(f"Saved pivoted metric summary table (for manuscript) to {out_path}")

def run_statistical_analysis(output_dir):
    """Run Friedman test to compare window sets vs base (assumes paired/repeated measures data)."""
    print("\n" + "=" * 80)
    print("RUNNING FRIEDMAN TEST: Window Sets Comparison (assumes paired data)")
    print("=" * 80 + "\n")
    print("NOTE: Assumes same training folds/annotations across window sets (paired design)")
    print("      Tests are run separately for each behavior and filter_set (keypoints vs segmentation)\n")
    
    print("Loading raw data...")
    raw_data = load_raw_data_for_stats(DATA_FOLDER, FILTER_SETS, METRIC)
    print(f"Loaded {len(raw_data)} rows of data")
    print(f"Behaviors: {raw_data['Behavior'].nunique()}")
    print(f"Filter sets: {raw_data['filter_set'].nunique()}")
    print(f"Window sets: {raw_data['window_set'].nunique()}\n")
    
    # Check for replicate ID
    replicate_id_col = detect_replicate_id(raw_data)
    if replicate_id_col:
        print(f"Detected replicate ID column: {replicate_id_col}")
    else:
        print("No replicate ID column detected.")
        print(f"  Available columns: {', '.join(sorted(raw_data.columns))}")
        print("  Will create replicate IDs based on row order (assumes same fold order across window sets)")
    print()
    
    # Remove missing values
    raw_data = raw_data.dropna(subset=[METRIC])
    
    print("Running Friedman tests per behavior/filter_set...")
    print("  (Assumes paired data: same folds evaluated with different window features)")
    nonparam_results, nonparam_posthoc = nonparametric_tests_per_condition(raw_data, METRIC)
    print(f"Completed {len(nonparam_results)} non-parametric tests")
    if not nonparam_posthoc.empty:
        print(f"Completed {len(nonparam_posthoc)} post-hoc Nemenyi test comparisons\n")
    else:
        print("No post-hoc comparisons available\n")
    
    print("Saving non-parametric test results...")
    save_nonparametric_results(nonparam_results, nonparam_posthoc, output_dir, raw_data=raw_data, metric_col=METRIC)
    
    print("\n" + "=" * 80)
    print("STATISTICAL ANALYSIS COMPLETE")
    print("=" * 80)
    if not nonparam_results.empty:
        print(f"\nSignificant Friedman tests: {nonparam_results['Significant'].sum()}/{len(nonparam_results)} "
              f"({100*nonparam_results['Significant'].sum()/len(nonparam_results):.1f}%)")
        
        # Show breakdown by filter set
        for fs in FILTER_SETS:
            fs_data = nonparam_results[nonparam_results['Filter Set'] == fs]
            if len(fs_data) > 0:
                sig_count = fs_data['Significant'].sum()
                print(f"  - {fs.capitalize()}: {sig_count}/{len(fs_data)} significant "
                      f"({100*sig_count/len(fs_data):.1f}%)")
        
        if not nonparam_posthoc.empty:
            print(f"\nSignificant post-hoc comparisons (Nemenyi test): {nonparam_posthoc['Significant'].sum()}/{len(nonparam_posthoc)} "
                  f"({100*nonparam_posthoc['Significant'].sum()/len(nonparam_posthoc):.1f}%)")
    print("\nNOTE: Friedman test assumes paired/repeated measures (same training folds across window sets).")
    print("      Post-hoc: Nemenyi test (standard post-hoc for Friedman, tests all pairwise comparisons).")
    print()

# function for the plots
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot separate offsets and absolute values for keypoint and segmentation sets.")
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Directory to save output plots')
    parser.add_argument('--run_stats', action='store_true',
                        help='Run Friedman test (assumes paired data: same folds across window sets) with Nemenyi post-hoc (all pairwise comparisons)')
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

    # Generate absolute value plots with filter sets stacked as rows but only for keypoints
    create_behavior_faceted_absolute_plots_filterset_rows_keypoints_only(output_dir, BEHAVIOR_ORDER)
    
    # Generate offset plots with filter sets stacked as rows (Keypoints top, Segmentation bottom)
    create_behavior_faceted_offset_plots_filterset_rows(output_dir, BEHAVIOR_ORDER)

    # Generate absolute value plots with same layout as offset plot (Keypoints top, Segmentation bottom)
    create_behavior_faceted_absolute_plots_filterset_rows_same_layout(output_dir, BEHAVIOR_ORDER)

    # Add ranked dot plots for absolute values only
    create_behavior_faceted_absolute_dotplots_separate_sets(output_dir, BEHAVIOR_ORDER)

    # Save table of per-behavior/filter-set/window-set metrics (mean, std, sem, etc.)
    save_metric_summary_table(output_dir)
    
    # Run statistical analysis if requested
    if args.run_stats:
        run_statistical_analysis(output_dir)