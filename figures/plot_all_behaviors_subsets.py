"""
Plots all behaviors for keypoint/segmentation subsets. Absolute values and offsets from baseline.

This script uses jabs_and_fft as the window set.

You can use any container that has plotnine installed.
"""

import argparse
import math
import os
import warnings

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

warnings.filterwarnings('ignore')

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


def create_behavior_sort_key(behavior_order):
    """
    Create a mapping from behavior names to sort keys that will enforce ordering.
    
    Returns a dict mapping behavior -> "01_behavior", "02_behavior", etc.
    Uses 1-based indexing with leading zeros to ensure proper alphabetical sorting.
    """
    if behavior_order is None:
        return {}
    # Use 1-based indexing and ensure we have enough digits
    n_digits = len(str(len(behavior_order)))
    return {b: f"{i+1:0{n_digits}d}_{b}" for i, b in enumerate(behavior_order)}


def get_sorted_behavior_key(behavior, sort_key_map):
    """Get the sort key for a behavior, or return the behavior itself if not in map."""
    return sort_key_map.get(behavior, behavior)


def strip_sort_prefix(label):
    """Strip the numeric sort prefix from a behavior label (e.g., '00_scratch' -> 'scratch')."""
    if label and '_' in label:
        parts = label.split('_', 1)
        if len(parts) == 2 and parts[0].isdigit():
            return parts[1]
    return label


def create_facet_labeller(behavior_display_names):
    """Create a labeller function that strips sort prefix and applies display name mapping."""
    def labeller(label):
        # Strip the sort prefix first
        clean_label = strip_sort_prefix(label)
        # Get display name
        display_name = behavior_display_names.get(clean_label, clean_label)
        # Apply 3-line formatting
        return split_behavior_label_3lines(display_name)
    return labeller


def create_improved_bar_plots(metric_df, filter_sets, group_name, output_dir, behavior_order=None, 
                             include_segmentation=False, highlight_segmentation=False):
    """
    Create improved bar plots with publication-quality formatting.
    
    Args:
        metric_df: DataFrame with metrics
        filter_sets: List of filter sets to include
        group_name: Name for output files (e.g., 'named', 'other')
        output_dir: Directory to save plots
        behavior_order: Optional list specifying behavior order
        include_segmentation: If True, include segmentation in plots
        highlight_segmentation: If True, use blue shades for keypoints and red for segmentation
    """
    # Filter for keypoint sets or include segmentation
    if include_segmentation:
        selected_filter_sets = filter_sets
    else:
        selected_filter_sets = [fs for fs in filter_sets if fs != 'segmentation']
    
    if len(selected_filter_sets) == 0:
        return

    def color_values_for(order_list, mapping):
        return [mapping[n] for n in order_list if n in mapping]

    # Only plot F1 metric
    metric = 'f1'
    df = metric_df[(metric_df['Metric'] == metric) & (metric_df['Filter Set'].isin(selected_filter_sets))].copy()
    if df.empty:
        return

    # Remove rows with missing values
    df = df.dropna(subset=['Value'])

    # Add display names
    df['Filter Set Display'] = df['Filter Set'].map(FILTER_SET_DISPLAY_NAMES)

    # Create sort key mapping and apply to behaviors
    sort_key_map = create_behavior_sort_key(behavior_order)
    df['BehaviorSorted'] = df['Behavior'].map(lambda x: get_sorted_behavior_key(x, sort_key_map))

    # Order filter sets
    preferred_display_order = [FILTER_SET_DISPLAY_NAMES.get(fs, fs) for fs in selected_filter_sets]
    df['Filter Set Display'] = pd.Categorical(
        df['Filter Set Display'], categories=preferred_display_order, ordered=True
    )

    # Aggregate for bars
    agg_dict = {'Value': 'mean'}
    if 'Std' in df.columns:
        agg_dict['Std'] = 'mean'
    elif 'Sem' in df.columns:
        agg_dict['Sem'] = 'mean'
    
    df_agg = (
        df.groupby(['BehaviorSorted', 'Behavior', 'Filter Set', 'Filter Set Display'], observed=True)
          .agg(agg_dict)
          .reset_index()
    )
    
    # Sort by BehaviorSorted to ensure correct order
    df_agg = df_agg.sort_values('BehaviorSorted').reset_index(drop=True)

    # Compute error bars if available
    err_col = 'Std' if 'Std' in df_agg.columns else ('Sem' if 'Sem' in df_agg.columns else None)
    if err_col:
        df_agg['ymin'] = (df_agg['Value'] - df_agg[err_col]).clip(lower=0, upper=1)
        df_agg['ymax'] = (df_agg['Value'] + df_agg[err_col]).clip(lower=0, upper=1)

    # Choose color scheme
    if highlight_segmentation and include_segmentation:
        # Blue shades for keypoints, red for segmentation (dark to light)
        blues_palette = ['#08306B', '#08519C', '#2171B5', '#4292C6', '#6BAED6', '#9ECAE1', '#C6DBEF', '#DEEBF7']
        keypoint_sets = [name for name in preferred_display_order if name != 'Segmentation']
        highlight_map = {}
        for name in preferred_display_order:
            if name == 'Segmentation':
                highlight_map[name] = '#DC143C'  # Red for segmentation
            else:
                keypoint_idx = keypoint_sets.index(name)
                blue_idx = keypoint_idx % len(blues_palette)
                highlight_map[name] = blues_palette[blue_idx]
        color_vals = color_values_for(preferred_display_order, highlight_map)
    else:
        # Use normal color scheme
        color_vals = color_values_for(preferred_display_order, COLOR_MAP)

    # Calculate number of unique behaviors and adjust layout
    n_behaviors = df_agg['BehaviorSorted'].nunique()
    n_rows = 1 if n_behaviors <= 5 else 2
    n_cols = math.ceil(n_behaviors / n_rows)
    
    # Publication-friendly sizing: target half-page width (~10 inches)
    plot_width = min(max(9.0, n_cols * 2.2), 11.0)
    plot_height = max(2.8, 2.5 * n_rows)

    # Create facet labeller
    facet_labeller = create_facet_labeller(BEHAVIOR_DISPLAY_NAMES)
    
    # Determine title and filename suffix
    if highlight_segmentation and include_segmentation:
        title_suffix = "Segmentation Highlighted"
        file_suffix = "seg_highlighted"
        legend_name = "Representation Sets"
    elif include_segmentation:
        title_suffix = "with Segmentation"
        file_suffix = "with_seg"
        legend_name = "Representation Sets"
    else:
        title_suffix = "Keypoint Sets Only"
        file_suffix = "keypoints_only"
        legend_name = "Keypoint Sets"

    # Create the plot with improved aesthetics
    plot = (
        p9.ggplot(df_agg, p9.aes(x='Filter Set Display', y='Value', fill='Filter Set Display')) +
        p9.geom_bar(stat='identity', width=0.7) +
        (p9.geom_errorbar(p9.aes(ymin='ymin', ymax='ymax'), width=0.2, size=0.5)
         if 'ymin' in df_agg.columns else p9.theme()) +
        p9.scale_fill_manual(values=color_vals, limits=preferred_display_order, name=legend_name) +
        p9.labs(
            title=f'{metric.capitalize()} Values by Behavior ({title_suffix}) - {group_name.capitalize()}',
            x='',
            y=f'{metric.capitalize()} Value'
        ) +
        p9.facet_wrap(
            '~ BehaviorSorted',
            scales='free_x',
            nrow=n_rows,
            labeller=p9.labeller(BehaviorSorted=facet_labeller)
        ) +
        p9.ylim(0, 1) +
        COMMON_THEME +
        p9.theme(
            figure_size=(plot_width, plot_height),
            axis_text_x=p9.element_blank(),
            axis_text_y=p9.element_text(size=13),
            axis_title_y=p9.element_text(size=15),
            strip_text=p9.element_text(size=12, face='bold', margin={'t': 2, 'b': 2}, hjust=0.5),
            legend_title=p9.element_text(size=16, face='bold'),
            legend_text=p9.element_text(size=14),
            legend_position='bottom',
            plot_title=p9.element_text(size=18, face='bold', margin={'b': 6}),
            panel_spacing=0.04,
            panel_grid_major=p9.element_blank(),
            panel_grid_minor=p9.element_blank()
        )
    )

    out_name = f'{metric}_values_by_behavior_{group_name}_{file_suffix}.svg'
    plot.save(os.path.join(output_dir, out_name), width=plot_width, height=plot_height)
    print(f"  Saved plot: {out_name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot all behaviors for keypoint/segmentation subsets.")
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Directory to save output plots')
    parser.add_argument('--run-friedman', action='store_true',
                        help='Run Friedman test with Nemenyi post-hoc and save results to output directory')
    parser.add_argument('--include-seg', action='store_true',
                        help='Include segmentation in Friedman test analysis (default: segmentation is excluded)')
    parser.add_argument('--compare-2kp', action='store_true',
                        help='When running Friedman test, compare with/without 2-keypoint set for "other" group')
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
    
    metrics_csv_path = os.path.join(output_dir, 'metric_df_jabs_and_fft.csv')
    if not os.path.exists(metrics_csv_path):
        df_to_save = metric_df.drop(columns=['Offset', 'Window Set'], errors='ignore')
        df_to_save.to_csv(metrics_csv_path, index=False)
    
    # Run Friedman test if requested
    if args.run_friedman:
        seg_suffix = "_with_seg" if args.include_seg else ""
        seg_label = " (including segmentation)" if args.include_seg else ""
        print("\n" + "=" * 80)
        print(f"RUNNING FRIEDMAN TEST WITH NEMENYI POST-HOC{seg_label}")
        print("=" * 80)
        try:
            from run_anova_f1_other_no_seg import run_analysis_for_group, save_comprehensive_friedman_results
            
            # Run Friedman test for named group
            print(f"\nRunning Friedman test for named keypoint sets{seg_label}...")
            friedman_results_named = run_analysis_for_group(
                NAMED_KEYPOINT_SETS,
                'named',
                run_mixed=False,
                compare_with_without_2kp=False,
                include_seg=args.include_seg,
                run_friedman=True
            )
            if friedman_results_named:
                # Results structure: {'friedman': ...} (when run_friedman=True)
                if isinstance(friedman_results_named, dict) and 'friedman' in friedman_results_named:
                    save_comprehensive_friedman_results(friedman_results_named['friedman'], f"named{seg_suffix}", output_dir)
                else:
                    # Fallback: assume it's already friedman results
                    save_comprehensive_friedman_results(friedman_results_named, f"named{seg_suffix}", output_dir)
            
            # Run Friedman test for other group
            print(f"\nRunning Friedman test for other keypoint sets{seg_label}...")
            friedman_results_other = run_analysis_for_group(
                OTHER_KEYPOINT_SETS,
                'other',
                run_mixed=False,
                compare_with_without_2kp=args.compare_2kp,
                include_seg=args.include_seg,
                run_friedman=True
            )
            
            # Handle results (may be dict with 'with_2kp'/'without_2kp' if compare_2kp is True)
            if isinstance(friedman_results_other, dict) and 'with_2kp' in friedman_results_other:
                if friedman_results_other['with_2kp']:
                    # Extract friedman results from nested structure
                    if isinstance(friedman_results_other['with_2kp'], dict) and 'friedman' in friedman_results_other['with_2kp']:
                        save_comprehensive_friedman_results(friedman_results_other['with_2kp']['friedman'], f"other_with_2kp{seg_suffix}", output_dir)
                    else:
                        save_comprehensive_friedman_results(friedman_results_other['with_2kp'], f"other_with_2kp{seg_suffix}", output_dir)
                if friedman_results_other['without_2kp']:
                    if isinstance(friedman_results_other['without_2kp'], dict) and 'friedman' in friedman_results_other['without_2kp']:
                        save_comprehensive_friedman_results(friedman_results_other['without_2kp']['friedman'], f"other_without_2kp{seg_suffix}", output_dir)
                    else:
                        save_comprehensive_friedman_results(friedman_results_other['without_2kp'], f"other_without_2kp{seg_suffix}", output_dir)
            elif friedman_results_other:
                if isinstance(friedman_results_other, dict) and 'friedman' in friedman_results_other:
                    save_comprehensive_friedman_results(friedman_results_other['friedman'], f"other{seg_suffix}", output_dir)
                else:
                    save_comprehensive_friedman_results(friedman_results_other, f"other{seg_suffix}", output_dir)
            
            print("\nFriedman test analysis complete!")
        except ImportError as e:
            print(f"\nWarning: Could not import Friedman test functions: {e}")
            print("Friedman test analysis skipped. Run 'run_anova_f1_other_no_seg.py --friedman' separately if needed.")
        except Exception as e:
            print(f"\nWarning: Error running Friedman test: {e}")
            print("Continuing with plotting only...")
    
    # Process named keypoint sets
    print("\nProcessing named keypoint sets...")
    print("  Creating plots...")
    # Keypoints only
    create_improved_bar_plots(
        metric_df, NAMED_KEYPOINT_SETS, "named", output_dir, 
        BEHAVIOR_ORDER, include_segmentation=False
    )
    # With segmentation (normal colors)
    all_sets_named = [fs for fs in NAMED_KEYPOINT_SETS if fs != 'segmentation'] + ['segmentation']
    create_improved_bar_plots(
        metric_df, all_sets_named, "named", output_dir, 
        BEHAVIOR_ORDER, include_segmentation=True, highlight_segmentation=False
    )
    # With segmentation highlighted
    create_improved_bar_plots(
        metric_df, all_sets_named, "named", output_dir, 
        BEHAVIOR_ORDER, include_segmentation=True, highlight_segmentation=True
    )
    
    # Process other keypoint sets
    print("\nProcessing other keypoint sets...")
    print("  Creating plots...")
    # Keypoints only
    create_improved_bar_plots(
        metric_df, OTHER_KEYPOINT_SETS, "other", output_dir, 
        BEHAVIOR_ORDER, include_segmentation=False
    )
    # With segmentation (normal colors)
    all_sets_other = [fs for fs in OTHER_KEYPOINT_SETS if fs != 'segmentation'] + ['segmentation']
    create_improved_bar_plots(
        metric_df, all_sets_other, "other", output_dir, 
        BEHAVIOR_ORDER, include_segmentation=True, highlight_segmentation=False
    )
    # With segmentation highlighted
    create_improved_bar_plots(
        metric_df, all_sets_other, "other", output_dir, 
        BEHAVIOR_ORDER, include_segmentation=True, highlight_segmentation=True
    )
    
    print("\nDone! All plots saved to:", output_dir)