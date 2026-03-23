import os
import pandas as pd
import plotnine as p9
import numpy as np


def load_behavior_metrics(data_folder, metrics, filter_sets, training_data_counts):
    """
    Loads and processes all behavior results CSVs in the given folder.
    For each behavior (CSV file), computes metric values and offsets from the 'base' window_set for each filter set and window set.

    Args:
        data_folder (str): Path to the folder containing CSVs (one per behavior).
        metrics (list of str): List of metric names to extract.
        filter_sets (list of str): List of filter sets to process.
        training_data_counts (dict): Mapping from behavior name to training data count.

    Returns:
        pd.DataFrame: DataFrame with columns:
            - Behavior
            - Filter Set
            - Window Set
            - Metric
            - Value (mean over replicates)
            - Std (std over replicates)
            - N (replicate count)
            - Sem (Std / sqrt(N))
            - Offset (from 'base' window_set for that filter set)
            - Training Data Count
    """
    metric_data = []
    for filename in os.listdir(data_folder):
        if filename.endswith(".csv"):
            behavior = filename.replace(".csv", "")
            file_path = os.path.join(data_folder, filename)
            df = pd.read_csv(file_path)
            for filter_set in filter_sets:
                df_filter = df[df['filter_set'] == filter_set]
                # Calculate baseline values for 'base' window_set for this filter_set
                baseline_df = df_filter[df_filter['window_set'] == 'base']
                baseline_values = {metric: baseline_df[metric].mean() for metric in metrics if not baseline_df.empty}
                # Loop over all unique window_set values for this filter_set
                for ws in df_filter['window_set'].unique():
                    window_df = df_filter[df_filter['window_set'] == ws]
                    if not window_df.empty:
                        for metric in metrics:
                            values = window_df[metric].dropna()
                            n = int(values.shape[0])
                            metric_value = float(values.mean()) if n > 0 else float('nan')
                            std = float(values.std(ddof=1)) if n > 1 else float('nan')
                            sem = float(std / np.sqrt(n)) if n > 1 else (0.0 if n == 1 else float('nan'))
                            baseline_value = baseline_values.get(metric, 0)
                            metric_data.append({
                                'Behavior': behavior,
                                'Filter Set': filter_set,
                                'Window Set': ws,
                                'Metric': metric,
                                'Value': metric_value,
                                'Std': std,
                                'N': n,
                                'Sem': sem,
                                'Offset': metric_value - baseline_value,
                                'Training Data Count': training_data_counts.get(behavior, 0)
                            })
    return pd.DataFrame(metric_data)

def get_color_map(filter_set):
    """
    Get the color mapping for a given filter set.
    
    Args:
        filter_set (str): Either 'keypoints' or 'segmentation'
        
    Returns:
        dict: Color mapping for window sets (hard-coded to match subsets script with a simple gradient per set)
    """
    if filter_set == 'keypoints':
        return {
            'keypoints_base': '#808080',  # gray
            'keypoints_jabs': '#A0C5DE',  # lighter
            'keypoints_jaaba': '#80B1D3', # anchor
            'keypoints_fft': '#60859E'    # darker
        }
    else:
        return {
            'segmentation_base': '#808080',  # gray
            'segmentation_jabs': '#FCA095',  # lighter
            'segmentation_jaaba': '#FB8072', # anchor
            'segmentation_fft': '#BC6056'    # darker
        }

def filter_and_prepare_data(metric_df, filter_set, behavior_order=None, exclude_window_sets=None, include_only_window_sets=None):
    """
    Filter and prepare data for plotting.
    
    Args:
        metric_df (pd.DataFrame): The metrics dataframe
        filter_set (str): Filter set to use ('keypoints' or 'segmentation')
        behavior_order (list, optional): Order of behaviors for plotting
        exclude_window_sets (list, optional): Window sets to exclude
        include_only_window_sets (list, optional): Only include these window sets
        
    Returns:
        pd.DataFrame: Filtered and prepared dataframe
    """
    # Filter by filter set
    filtered_df = metric_df[metric_df['Filter Set'] == filter_set].copy()
    
    # Apply window set filters
    if exclude_window_sets:
        for ws in exclude_window_sets:
            filtered_df = filtered_df[filtered_df['Window Set'] != ws]
    
    if include_only_window_sets:
        filtered_df = filtered_df[filtered_df['Window Set'].isin(include_only_window_sets)]
    
    # Set behavior order
    if behavior_order:
        filtered_df['Behavior'] = pd.Categorical(filtered_df['Behavior'], categories=behavior_order, ordered=True)
    
    # Create combination column for coloring
    filtered_df['Combination'] = filtered_df['Filter Set'] + "_" + filtered_df['Window Set']
    
    return filtered_df

def create_base_plot(data, x_col, y_col, fill_col, color_map, title, y_label, y_limits, y_breaks, add_hline=False):
    """
    Create a base plotnine plot with common styling.
    
    Args:
        data (pd.DataFrame): Data to plot
        x_col (str): Column for x-axis
        y_col (str): Column for y-axis
        fill_col (str): Column for fill aesthetic
        color_map (dict): Color mapping
        title (str): Plot title
        y_label (str): Y-axis label
        y_limits (tuple): Y-axis limits
        y_breaks (np.array): Y-axis breaks
        add_hline (bool): Whether to add horizontal line at y=0
        
    Returns:
        plotnine plot object
    """
    plot = (
        p9.ggplot(data, p9.aes(x=x_col, y=y_col, fill=fill_col)) +
        p9.geom_bar(stat='identity', position='dodge') +
        p9.scale_fill_manual(values=color_map) +
        p9.scale_y_continuous(breaks=y_breaks) +
        p9.labs(title=title, x='Behavior', y=y_label) +
        p9.ylim(y_limits[0], y_limits[1]) +
        p9.theme_bw() +
        p9.theme(legend_position="right", axis_text_x=p9.element_text(size=12, angle=90, hjust=1), 
                axis_text_y=p9.element_text(size=12))
    )
    
    if add_hline:
        plot += p9.geom_hline(yintercept=0, color='blue', linetype='dashed')
    
    return plot

def create_faceted_plot(data, x_col, y_col, fill_col, color_map, title, y_label, y_limits, y_breaks, add_hline=False):
    """
    Create a faceted plotnine plot with common styling.
    
    Args:
        data (pd.DataFrame): Data to plot
        x_col (str): Column for x-axis
        y_col (str): Column for y-axis
        fill_col (str): Column for fill aesthetic
        color_map (dict): Color mapping
        title (str): Plot title
        y_label (str): Y-axis label
        y_limits (tuple): Y-axis limits
        y_breaks (np.array): Y-axis breaks
        add_hline (bool): Whether to add horizontal line at y=0
        
    Returns:
        plotnine plot object
    """
    plot = (
        p9.ggplot(data, p9.aes(x=x_col, y=y_col, fill=fill_col)) +
        p9.geom_bar(stat='identity', position='dodge') +
        p9.scale_fill_manual(values=color_map) +
        p9.scale_y_continuous(breaks=y_breaks) +
        p9.labs(title=title, x='Behavior', y=y_label) +
        p9.ylim(y_limits[0], y_limits[1]) +
        p9.facet_wrap('~Metric', scales='free_y') +
        p9.theme_bw() +
        p9.theme(legend_position="right", axis_text_x=p9.element_text(size=10, angle=90, hjust=1), 
                axis_text_y=p9.element_text(size=10), strip_text=p9.element_text(size=12))
    )
    
    if add_hline:
        plot += p9.geom_hline(yintercept=0, color='blue', linetype='dashed')

    return plot


# Shared base theme. Scripts extend this with their own overrides (e.g. grid lines, font sizes).
BASE_THEME = (
    p9.theme_bw() +
    p9.theme(
        panel_border=p9.element_rect(color='black', size=1),
        panel_grid_minor=p9.element_blank(),
        text=p9.element_text(family='sans-serif'),
    )
)


def split_behavior_label_3lines(label: str) -> str:
    r"""Split a behavior display name into exactly 3 centered lines for facet labels.

    Examples:
        "JABS Supported Rearing" -> "JABS\nSupported\nRearing"
        "Scratch"                -> "\nScratch\n"
        "Left Turn"              -> "\nLeft Turn\n"  (kept on one line)
    """
    if not label:
        return '\n\n'
    if label in ['Left Turn', 'Right Turn']:
        return f'\n{label}\n'
    words = label.split()
    if len(words) == 1:
        return f'\n{words[0]}\n'
    elif len(words) == 2:
        return f'{words[0]}\n{words[1]}\n'
    elif len(words) == 3:
        return f'{words[0]}\n{words[1]}\n{words[2]}'
    else:
        first = words[0]
        last = words[-1]
        middle = ' '.join(words[1:-1])
        return f'{first}\n{middle}\n{last}'


def create_behavior_sort_key(behavior_order):
    """Map behavior names to zero-padded sort keys (e.g. 'scratch' -> '02_scratch').

    Returns an empty dict if behavior_order is None.
    """
    if behavior_order is None:
        return {}
    n_digits = len(str(len(behavior_order)))
    return {b: f"{i+1:0{n_digits}d}_{b}" for i, b in enumerate(behavior_order)}


def get_sorted_behavior_key(behavior, sort_key_map):
    """Return the sort key for a behavior, falling back to the behavior name itself."""
    return sort_key_map.get(behavior, behavior)


def strip_sort_prefix(label):
    """Strip the numeric sort prefix from a behavior label (e.g. '02_scratch' -> 'scratch')."""
    if label and '_' in label:
        parts = label.split('_', 1)
        if len(parts) == 2 and parts[0].isdigit():
            return parts[1]
    return label


def create_facet_labeller(behavior_display_names):
    """Return a labeller function that strips sort prefix, applies display name mapping, and formats into 3 lines."""
    def labeller(label):
        clean_label = strip_sort_prefix(label)
        display_name = behavior_display_names.get(clean_label, clean_label)
        return split_behavior_label_3lines(display_name)
    return labeller