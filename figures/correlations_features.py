"""Correlation analysis using plotnine to perfectly match existing paper plots.

Shows impact of 2-keypoint configuration on correlations.
"""

import numpy as np
import pandas as pd
import plotnine as p9
from numpy.polynomial import Polynomial
from scipy.stats import pearsonr

from plotting_config import (
    BEHAVIOR_DISPLAY_NAMES,
    BEHAVIOR_ORDER,
    FILTER_SET_DISPLAY_NAMES,
    NAMED_KEYPOINT_SETS,
    OTHER_KEYPOINT_SETS,
)

# Build COLOR_MAP matching plot_all_behaviors_subsets.py
PASTEL_PALETTE = [
    '#8DD3C7', '#FDD49E', '#BEBADA', '#FB8072', '#80B1D3', '#FDB462', '#B3DE69', '#FCCDE5', '#D9D9D9', '#BC80BD', '#CCEBC5', '#FDAE6B',
    '#66C2A5', '#FC8D62', '#8DA0CB', '#E78AC3', '#A6D854', '#FFD92F', '#E5C494', '#B3B3B3'
]
_all_filter_set_keys = list(dict.fromkeys(NAMED_KEYPOINT_SETS + OTHER_KEYPOINT_SETS))
_all_filter_set_displays = [FILTER_SET_DISPLAY_NAMES.get(fs, fs) for fs in _all_filter_set_keys]
_reserved_colors = {
    'All Keypoints': '#80B1D3',  # Set3 blue
    'Segmentation': '#FB8072',   # Set3 coral/pink
}
COLOR_MAP = {}
for name, color in _reserved_colors.items():
    if name in _all_filter_set_displays:
        COLOR_MAP[name] = color
_remaining_colors = [c for c in PASTEL_PALETTE if c not in _reserved_colors.values()]
_color_idx = 0
for name in _all_filter_set_displays:
    if name not in COLOR_MAP:
        if _color_idx < len(_remaining_colors):
            COLOR_MAP[name] = _remaining_colors[_color_idx]
            _color_idx += 1
        else:
            COLOR_MAP[name] = '#CCCCCC'  # neutral fallback

# Load data
metric_df = pd.read_csv('./plots/metric_df_jabs_and_fft.csv')

# Keypoint counts
KEYPOINT_COUNTS = {
    'keypoints': 12,
    'mars_no_front_paws_no_center_spine': 9,
    'moseq_no_paws_no_tail': 6,
    'sun_wang_paper_mars_no_tail': 5,
    'no_tail': 10,
    'no_ears': 10,
    'no_nose_no_tail': 9,
    'no_paws': 8,
    'paws_and_nose': 6,
    'nose_butt': 2,
}

# Feature counts (total number of features for each filter set)
FEATURE_COUNTS = {
    'keypoints': 1947,
    'mars_no_front_paws_no_center_spine': 1113,
    'moseq_no_paws_no_tail': 594,
    'sun_wang_paper_mars_no_tail': 462,
    'no_tail': 1446,
    'no_ears': 1350,
    'no_nose_no_tail': 987,
    'no_paws': 921,
    'paws_and_nose': 501,
    'nose_butt': 153,
}

# Prepare data
f1_data = metric_df[metric_df['Metric'] == 'f1'].copy()
f1_data['Num_Keypoints'] = f1_data['Filter Set'].map(KEYPOINT_COUNTS)
# Map feature counts for correlation analyses with feature count on x-axis
f1_data['Num_Features'] = f1_data['Filter Set'].map(FEATURE_COUNTS)

# Use BEHAVIOR_ORDER from config
behaviors = BEHAVIOR_ORDER if BEHAVIOR_ORDER else sorted(f1_data['Behavior'].unique())

# Filter sets - use config order to ensure color matching
named_filter_sets = [fs for fs in NAMED_KEYPOINT_SETS if fs != 'segmentation']
other_filter_sets = [fs for fs in OTHER_KEYPOINT_SETS if fs != 'segmentation']

named_data = f1_data[f1_data['Filter Set'].isin(named_filter_sets)]
other_data = f1_data[f1_data['Filter Set'].isin(other_filter_sets)]

# Common theme from your plots
COMMON_THEME = p9.theme_bw() + p9.theme(
    panel_border=p9.element_rect(color='black', size=1),
    # Turn off grid lines for a cleaner look
    panel_grid_major=p9.element_blank(),
    panel_grid_minor=p9.element_blank(),
    text=p9.element_text(family='sans-serif'),
    strip_text=p9.element_text(size=9, face='bold', margin={'t': 2, 'b': 2}),
    axis_text=p9.element_text(size=8),
    axis_title=p9.element_text(size=9),
)


def split_behavior_label_3lines(label: str) -> str:
    """Split behavior label into 3 centered lines."""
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
    """Create sort keys for behaviors."""
    if behavior_order is None:
        return {}
    n_digits = len(str(len(behavior_order)))
    return {b: f"{i+1:0{n_digits}d}_{b}" for i, b in enumerate(behavior_order)}


def create_facet_labeller(behavior_display_names):
    """Create labeller for facets."""
    def labeller(label):
        # Strip sort prefix
        if label and '_' in label:
            parts = label.split('_', 1)
            if len(parts) == 2 and parts[0].isdigit():
                label = parts[1]
        # Get display name
        display_name = behavior_display_names.get(label, label)
        # Apply 3-line formatting
        return split_behavior_label_3lines(display_name)
    return labeller


print("=" * 80)
print("GENERATING PLOTNINE CORRELATION FIGURES")
print("=" * 80)

# Create sort keys for consistent ordering
sort_key_map = create_behavior_sort_key(BEHAVIOR_ORDER)
facet_labeller = create_facet_labeller(BEHAVIOR_DISPLAY_NAMES)


# ============================================================================
# Calculate correlations and prepare regression lines
# ============================================================================

def prepare_plot_data_with_regressions(data, filter_sets, group_name):
    """Prepare data with regression lines for plotting."""
    # Add sorted behavior column
    plot_data = data.copy()
    plot_data['BehaviorSorted'] = plot_data['Behavior'].map(
        lambda x: sort_key_map.get(x, x)
    )
    
    # Calculate correlations and create regression data
    regression_data = []
    annotation_slope_data = []  # Top annotations for slopes
    annotation_r2_data = []  # Bottom annotations for R²
    
    for behavior in behaviors:
        if behavior not in plot_data['Behavior'].values:
            continue
            
        behavior_data = plot_data[plot_data['Behavior'] == behavior].dropna(
            subset=['Num_Keypoints', 'Value']
        )
        
        if len(behavior_data) < 3:
            continue
        
        behavior_sorted = sort_key_map.get(behavior, behavior)
        
        # Calculate correlations WITH all data
        r_with, _ = pearsonr(behavior_data['Num_Keypoints'], behavior_data['Value'])
        r2_with = r_with ** 2
        
        # Regression line WITH all data
        x = behavior_data['Num_Keypoints'].values
        y = behavior_data['Value'].values
        p_fit = Polynomial.fit(x, y, 1)
        # Extract slope and intercept
        coeffs = p_fit.convert().coef
        slope_with = float(coeffs[1]) if len(coeffs) > 1 else 0.0
        
        x_line = np.linspace(x.min(), x.max(), 50)
        y_line = p_fit(x_line)
        
        for xi, yi in zip(x_line, y_line, strict=False):
            regression_data.append({
                'BehaviorSorted': behavior_sorted,
                'Behavior': behavior,
                'Num_Keypoints': xi,
                'Value': yi,
                'Line_Type': 'With 2-kp'
            })
        
        # For "other" group, also calculate WITHOUT 2-kp
        if group_name == 'other' and 'nose_butt' in filter_sets:
            data_no2kp = behavior_data[behavior_data['Filter Set'] != 'nose_butt']
            
            if len(data_no2kp) >= 3:
                r_without, _ = pearsonr(data_no2kp['Num_Keypoints'], data_no2kp['Value'])
                r2_without = r_without ** 2
                
                # Regression line WITHOUT 2-kp
                x_no2kp = data_no2kp['Num_Keypoints'].values
                y_no2kp = data_no2kp['Value'].values
                p_fit_no2kp = Polynomial.fit(x_no2kp, y_no2kp, 1)
                # Extract slope
                coeffs_no2kp = p_fit_no2kp.convert().coef
                slope_without = float(coeffs_no2kp[1]) if len(coeffs_no2kp) > 1 else 0.0
                
                x_line_no2kp = np.linspace(x_no2kp.min(), x_no2kp.max(), 50)
                y_line_no2kp = p_fit_no2kp(x_line_no2kp)
                
                for xi, yi in zip(x_line_no2kp, y_line_no2kp, strict=False):
                    regression_data.append({
                        'BehaviorSorted': behavior_sorted,
                        'Behavior': behavior,
                        'Num_Keypoints': xi,
                        'Value': yi,
                        'Line_Type': 'W/o 2-kp'
                    })
                
                # Slope annotation - top-left
                annotation_slope_data.append({
                    'BehaviorSorted': behavior_sorted,
                    'Behavior': behavior,
                    'Num_Keypoints': 0.5,  # Left side (x-axis starts around 0-2)
                    'Value': 0.95,  # Top of plot (y-axis goes to 1.05)
                    'label': f"m={slope_with:.3f}  |  m={slope_without:.3f}"
                })
                # R² annotation - bottom center
                annotation_r2_data.append({
                    'BehaviorSorted': behavior_sorted,
                    'Behavior': behavior,
                    'Num_Keypoints': 6,  # Center horizontally (x-axis goes to 12)
                    'Value': 0.02,  # Just above x-axis, inside plot area
                    'label': f"With: R² = {r2_with:.2f}  |  W/o: R² = {r2_without:.2f}"
                })
            else:
                r2_without = np.nan
        else:
            # For named group - slope at top, R² at bottom
            # Slope annotation - top-left
            annotation_slope_data.append({
                'BehaviorSorted': behavior_sorted,
                'Behavior': behavior,
                'Num_Keypoints': 4.5,  # Left side (x-axis starts around 4-5)
                'Value': 0.95,  # Top of plot (y-axis goes to 1.05)
                'label': f"m={slope_with:.3f}"
            })
            # R² annotation - bottom center
            annotation_r2_data.append({
                'BehaviorSorted': behavior_sorted,
                'Behavior': behavior,
                'Num_Keypoints': 8.5,  # Center horizontally (x-axis goes to 13)
                'Value': 0.02,  # Just above x-axis, inside plot area
                'label': f"R² = {r2_with:.2f}"
            })
    
    regression_df = pd.DataFrame(regression_data)
    annotation_slope_df = pd.DataFrame(annotation_slope_data)
    annotation_r2_df = pd.DataFrame(annotation_r2_data)
    
    return plot_data, regression_df, annotation_slope_df, annotation_r2_df


def prepare_regression_lines_generic_x(data: pd.DataFrame, x_col: str) -> pd.DataFrame:
    """
    Prepare regression line data for an arbitrary x-column (e.g., Num_Features).

    This mirrors the logic of prepare_plot_data_with_regressions but only returns
    the regression line coordinates and does not compute annotations or stats.
    """
    regression_data = []

    for behavior in behaviors:
        if behavior not in data['Behavior'].values:
            continue

        behavior_data = data[data['Behavior'] == behavior].dropna(
            subset=[x_col, 'Value']
        )
        if len(behavior_data) < 3:
            continue

        behavior_sorted = sort_key_map.get(behavior, behavior)

        x = behavior_data[x_col].values
        y = behavior_data['Value'].values
        p_fit = Polynomial.fit(x, y, 1)

        x_line = np.linspace(x.min(), x.max(), 50)
        y_line = p_fit(x_line)

        for xi, yi in zip(x_line, y_line, strict=False):
            regression_data.append({
                'BehaviorSorted': behavior_sorted,
                'Behavior': behavior,
                x_col: xi,
                'Value': yi,
            })

    return pd.DataFrame(regression_data)


# ============================================================================
# FIGURE 1: Named Keypoint Sets
# ============================================================================

print("\nGenerating Panel A: Named Keypoint Sets...")

plot_data, regression_df, annotation_slope_df, annotation_r2_df = prepare_plot_data_with_regressions(
    named_data, named_filter_sets, 'named'
)

# Add display names for color mapping
plot_data['Filter Set Display'] = plot_data['Filter Set'].map(FILTER_SET_DISPLAY_NAMES)

# Shape mapping (by filter set key)
shape_mapping = {
    'keypoints': 'o',  # circle
    'mars_no_front_paws_no_center_spine': 's',  # square
    'moseq_no_paws_no_tail': '^',  # triangle up
    'sun_wang_paper_mars_no_tail': 'D',  # diamond
}

# Color mapping using display names (matching plot_all_behaviors_subsets.py)
# Build in the same order as the bar plots use
preferred_display_order_named = [FILTER_SET_DISPLAY_NAMES.get(fs, fs) for fs in named_filter_sets]
color_mapping_display = {name: COLOR_MAP.get(name, '#CCCCCC') for name in preferred_display_order_named}

# Use aesthetic mappings for proper legend support
plot = (
    p9.ggplot() +
    # Regression lines first (behind points) - thinner
    p9.geom_line(
        data=regression_df,
        mapping=p9.aes(x='Num_Keypoints', y='Value'),
        color='#999999', alpha=0.5, size=0.8
    ) +
    # Points with aesthetic mappings for legend
    # Map both shape and fill to Filter Set Display so plotnine can merge the legends
    p9.geom_point(
        data=plot_data,
        mapping=p9.aes(x='Num_Keypoints', y='Value', shape='Filter Set Display', fill='Filter Set Display'),
        color='black', size=2.5, alpha=0.8, stroke=0.5
    ) +
    p9.scale_shape_manual(values={FILTER_SET_DISPLAY_NAMES.get(fs, fs): shape_mapping[fs] for fs in named_filter_sets}, guide=False) +
    p9.scale_fill_manual(values=color_mapping_display, limits=preferred_display_order_named, guide=False) +
    # Annotations removed - see correlation_summary_named.csv for slope and R² values
    p9.facet_wrap(
        '~ BehaviorSorted',
        scales='free_x',
        nrow=2,
        labeller=p9.labeller(BehaviorSorted=facet_labeller)
    ) +
    p9.scale_x_continuous(limits=(4, 13)) +
    p9.scale_y_continuous(limits=(0, 1.05)) +
    p9.labs(
        title='Named keypoint sets',
        x='Number of Keypoints',
        y='F1 Value'
    ) +
    COMMON_THEME +
    p9.theme(
        figure_size=(8, 4),  # Match plot_all_behaviors_subsets.py sizing
        panel_spacing=0.04,
        legend_position='none'  # Remove legend
    )
)

plot.save('./plots/correlation_named_plotnine.png', dpi=300, verbose=False)
plot.save('./plots/correlation_named_plotnine.svg', verbose=False)

# Legend-enabled version for named sets
shape_labels_named = {fs: FILTER_SET_DISPLAY_NAMES.get(fs, fs) for fs in named_filter_sets}

plot_with_legend = (
    plot
    # Update scales with labels - both shape and fill are now mapped to Filter Set Display
    # Use limits to enforce order matching NAMED_KEYPOINT_SETS from plotting_config.py
    + p9.scale_shape_manual(
        values={FILTER_SET_DISPLAY_NAMES.get(fs, fs): shape_mapping[fs] for fs in named_filter_sets},
        limits=preferred_display_order_named,
        name='Keypoint Set',
        guide=p9.guide_legend(nrow=1)
    )
    + p9.scale_fill_manual(
        values=color_mapping_display,
        limits=preferred_display_order_named,
        name='Keypoint Set',
        guide=p9.guide_legend(nrow=1)
    )  # Same name to merge with shape legend
    + p9.theme(legend_position='bottom', legend_box='horizontal')
)

plot_with_legend.save('./plots/correlation_named_plotnine_legend.png', dpi=300, verbose=False)
plot_with_legend.save('./plots/correlation_named_plotnine_legend.svg', verbose=False)

print("  Saved: correlation_named_plotnine.png/svg")


# ============================================================================
# FIGURE 1b: Named Keypoint Sets - Feature Count on X-axis
# ============================================================================

print("\nGenerating Panel A (features): Named Keypoint Sets vs. Feature Count...")

named_features_data = named_data.copy()
named_features_data['BehaviorSorted'] = named_features_data['Behavior'].map(
    lambda x: sort_key_map.get(x, x)
)
named_features_data['Filter Set Display'] = named_features_data['Filter Set'].map(FILTER_SET_DISPLAY_NAMES)

regression_features_named = prepare_regression_lines_generic_x(named_features_data, 'Num_Features')

named_feature_counts = [FEATURE_COUNTS[fs] for fs in named_filter_sets if fs in FEATURE_COUNTS]
if len(named_feature_counts) > 0:
    min_named_features = min(named_feature_counts)
    max_named_features = max(named_feature_counts)
else:
    min_named_features, max_named_features = 0, 1

plot_features_named = (
    p9.ggplot() +
    p9.geom_line(
        data=regression_features_named,
        mapping=p9.aes(x='Num_Features', y='Value'),
        color='#999999', alpha=0.5, size=0.8
    ) +
    p9.geom_point(
        data=named_features_data,
        mapping=p9.aes(x='Num_Features', y='Value', shape='Filter Set Display', fill='Filter Set Display'),
        color='black', size=2.5, alpha=0.8, stroke=0.5
    ) +
    p9.scale_shape_manual(values={FILTER_SET_DISPLAY_NAMES.get(fs, fs): shape_mapping[fs] for fs in named_filter_sets}, guide=False) +
    p9.scale_fill_manual(values=color_mapping_display, limits=preferred_display_order_named, guide=False) +
    p9.facet_wrap(
        '~ BehaviorSorted',
        scales='free_x',
        nrow=2,
        labeller=p9.labeller(BehaviorSorted=facet_labeller)
    ) +
    p9.scale_x_continuous(
        limits=(min_named_features * 0.9, max_named_features * 1.05)
    ) +
    p9.scale_y_continuous(limits=(0, 1.05)) +
    p9.labs(
        title='Named keypoint sets (Feature Count)',
        x='Number of Features',
        y='F1 Value'
    ) +
    COMMON_THEME +
    p9.theme(
        figure_size=(8, 4),
        panel_spacing=0.04,
        legend_position='none'
    )
)

plot_features_named.save('./plots/correlation_named_features_plotnine.png', dpi=300, verbose=False)
plot_features_named.save('./plots/correlation_named_features_plotnine.svg', verbose=False)

print("  Saved: correlation_named_features_plotnine.png/svg")

# ============================================================================
# FIGURE 2: Other Sets - Sensitivity Analysis
# ============================================================================

print("\nGenerating Panel B: Systematic Ablations...")

plot_data, regression_df, annotation_slope_df, annotation_r2_df = prepare_plot_data_with_regressions(
    other_data, other_filter_sets, 'other'
)

# Mark 2-kp points
plot_data['is_2kp'] = plot_data['Filter Set'] == 'nose_butt'
plot_data['Point_Type'] = plot_data['is_2kp'].map({True: '2 keypoints', False: '6-12 keypoints'})

# Add display names for color mapping
plot_data['Filter Set Display'] = plot_data['Filter Set'].map(FILTER_SET_DISPLAY_NAMES)

# Shape mapping (by filter set key)
other_shape_mapping = {
    'keypoints': 'o',  # circle
    'no_tail': 's',  # square
    'no_ears': '^',  # triangle up
    'no_nose_no_tail': 'v',  # triangle down
    'no_paws': 'D',  # diamond
    'paws_and_nose': 'h',  # hexagon (filled, shows color well)
    'nose_butt': 'X',  # X
}

# Color mapping using display names (matching plot_all_behaviors_subsets.py)
# Build in the same order as the bar plots use
preferred_display_order_other = [FILTER_SET_DISPLAY_NAMES.get(fs, fs) for fs in other_filter_sets]
other_color_mapping_display = {name: COLOR_MAP.get(name, '#CCCCCC') for name in preferred_display_order_other}

# Separate data for different point types
data_2kp = plot_data[plot_data['is_2kp']]
data_rest = plot_data[~plot_data['is_2kp']]

# Separate regression lines
regression_with = regression_df[regression_df['Line_Type'] == 'With 2-kp']
regression_without = regression_df[regression_df['Line_Type'] == 'W/o 2-kp']

# Color mapping already set above with plot_color_mapping_display

# For the plot, use aesthetic mappings on all data
plot = (
    p9.ggplot() +
    # Regression line WITH 2-kp (light gray, dashed, thinner - in background)
    p9.geom_line(
        data=regression_with,
        mapping=p9.aes(x='Num_Keypoints', y='Value'),
        color='#CCCCCC', alpha=0.7, size=0.8, linetype='dashed'
    ) +
    # Regression line WITHOUT 2-kp (dark blue, solid, thinner but still prominent)
    p9.geom_line(
        data=regression_without,
        mapping=p9.aes(x='Num_Keypoints', y='Value'),
        color='#2166AC', alpha=0.8, size=1.8
    ) +
    # Points with aesthetic mappings - map both shape and fill to Filter Set Display for legend merging
    p9.geom_point(
        data=plot_data[~plot_data['is_2kp']],
        mapping=p9.aes(x='Num_Keypoints', y='Value', shape='Filter Set Display', fill='Filter Set Display'),
        color='black', size=2.5, alpha=0.8, stroke=0.5
    ) +
    # 2-kp points with original color (smaller size to distinguish)
    # Note: X shape doesn't support fill, but we use fill aesthetic so legend merges properly
    # The fill won't show on the X shape itself, but we'll use color to set the stroke color
    p9.geom_point(
        data=plot_data[plot_data['is_2kp']],
        mapping=p9.aes(x='Num_Keypoints', y='Value', shape='Filter Set Display', fill='Filter Set Display', color='Filter Set Display'),
        size=3, alpha=0.9, stroke=1.2  # Larger size and thicker stroke for better visibility
    ) +
    p9.scale_color_manual(values=other_color_mapping_display, guide=False) +
    p9.scale_shape_manual(values={FILTER_SET_DISPLAY_NAMES.get(fs, fs): other_shape_mapping[fs] for fs in other_filter_sets}, guide=False) +
    p9.scale_fill_manual(values=other_color_mapping_display, limits=preferred_display_order_other, guide=False) +
    # Annotations removed - see correlation_summary_other.csv for slope and R² values
    p9.facet_wrap(
        '~ BehaviorSorted',
        scales='free_x',
        nrow=2,
        labeller=p9.labeller(BehaviorSorted=facet_labeller)
    ) +
    p9.scale_x_continuous(limits=(0, 12), breaks=[0, 2, 4, 6, 8, 10, 12]) +
    p9.scale_y_continuous(limits=(0, 1.05)) +
    p9.labs(
        title='Other keypoint sets',
        x='Number of Keypoints',
        y='F1 Value'
    ) +
    COMMON_THEME +
    p9.theme(
        figure_size=(8, 4),  # Match plot_all_behaviors_subsets.py sizing
        panel_spacing=0.04,
        legend_position='none'  # Remove legend
    )
)

plot.save('./plots/correlation_other_plotnine.png', dpi=300, verbose=False)
plot.save('./plots/correlation_other_plotnine.svg', verbose=False)

# Legend-enabled version for other sets
plot_other_with_legend = (
    plot
    # Update scales with labels - only show shape legend, hide color/fill legends
    # Use limits to enforce order matching OTHER_KEYPOINT_SETS from plotting_config.py
    + p9.scale_shape_manual(
        values={FILTER_SET_DISPLAY_NAMES.get(fs, fs): other_shape_mapping[fs] for fs in other_filter_sets},
        limits=preferred_display_order_other,
        name='Keypoint Set',
        guide=p9.guide_legend(nrow=1)
    )
    + p9.scale_fill_manual(values=other_color_mapping_display, limits=preferred_display_order_other, guide=False)  # Hide fill legend
    + p9.scale_color_manual(values=other_color_mapping_display, limits=preferred_display_order_other, guide=False)  # Hide color legend
    + p9.theme(legend_position='bottom', legend_box='horizontal')
)

plot_other_with_legend.save('./plots/correlation_other_plotnine_legend.png', dpi=300, verbose=False)
plot_other_with_legend.save('./plots/correlation_other_plotnine_legend.svg', verbose=False)

print("  Saved: correlation_other_plotnine.png/svg")


# ============================================================================
# FIGURE 2b: Other Sets - Feature Count on X-axis
# ============================================================================

print("\nGenerating Panel B (features): Systematic Ablations vs. Feature Count...")

other_features_data = other_data.copy()
other_features_data['BehaviorSorted'] = other_features_data['Behavior'].map(
    lambda x: sort_key_map.get(x, x)
)
other_features_data['is_2kp'] = other_features_data['Filter Set'] == 'nose_butt'
other_features_data['Filter Set Display'] = other_features_data['Filter Set'].map(FILTER_SET_DISPLAY_NAMES)

regression_features_other = prepare_regression_lines_generic_x(other_features_data, 'Num_Features')

other_feature_counts = [FEATURE_COUNTS[fs] for fs in other_filter_sets if fs in FEATURE_COUNTS]
if len(other_feature_counts) > 0:
    min_other_features = min(other_feature_counts)
    max_other_features = max(other_feature_counts)
else:
    min_other_features, max_other_features = 0, 1

plot_features_other = (
    p9.ggplot() +
    p9.geom_line(
        data=regression_features_other,
        mapping=p9.aes(x='Num_Features', y='Value'),
        color='#2166AC', alpha=0.8, size=1.5
    ) +
    p9.geom_point(
        data=other_features_data[~other_features_data['is_2kp']],
        mapping=p9.aes(x='Num_Features', y='Value', shape='Filter Set Display', fill='Filter Set Display'),
        color='black', size=2.5, alpha=0.8, stroke=0.5
    ) +
    p9.geom_point(
        data=other_features_data[other_features_data['is_2kp']],
        mapping=p9.aes(x='Num_Features', y='Value', shape='Filter Set Display', fill='Filter Set Display', color='Filter Set Display'),
        size=3, alpha=0.9, stroke=1.2
    ) +
    p9.scale_color_manual(values=other_color_mapping_display, guide=False) +
    p9.scale_shape_manual(values={FILTER_SET_DISPLAY_NAMES.get(fs, fs): other_shape_mapping[fs] for fs in other_filter_sets}, guide=False) +
    p9.scale_fill_manual(values=other_color_mapping_display, limits=preferred_display_order_other, guide=False) +
    p9.facet_wrap(
        '~ BehaviorSorted',
        scales='free_x',
        nrow=2,
        labeller=p9.labeller(BehaviorSorted=facet_labeller)
    ) +
    p9.scale_x_continuous(
        limits=(min_other_features * 0.9, max_other_features * 1.05)
    ) +
    p9.scale_y_continuous(limits=(0, 1.05)) +
    p9.labs(
        title='Other keypoint sets (Feature Count)',
        x='Number of Features',
        y='F1 Value'
    ) +
    COMMON_THEME +
    p9.theme(
        figure_size=(8, 4),
        panel_spacing=0.04,
        legend_position='none'
    )
)

plot_features_other.save('./plots/correlation_other_features_plotnine.png', dpi=300, verbose=False)
plot_features_other.save('./plots/correlation_other_features_plotnine.svg', verbose=False)

print("  Saved: correlation_other_features_plotnine.png/svg")

# ============================================================================
# Save statistics
# ============================================================================

print("\nSaving statistics...")

# Statistics for "other" group (with sensitivity analysis)
results_other = []
for behavior in behaviors:
    behavior_data = other_data[other_data['Behavior'] == behavior].dropna(
        subset=['Num_Keypoints', 'Value']
    )
    
    if len(behavior_data) < 3:
        continue
    
    behavior_display = BEHAVIOR_DISPLAY_NAMES.get(behavior, behavior)
    
    # WITH 2-kp
    r_with, p_with = pearsonr(behavior_data['Num_Keypoints'], behavior_data['Value'])
    r2_with = r_with ** 2
    
    # Fit regression to get slope and intercept
    x = behavior_data['Num_Keypoints'].values
    y = behavior_data['Value'].values
    p_fit = Polynomial.fit(x, y, 1)
    coeffs = p_fit.convert().coef
    slope_with = float(coeffs[1]) if len(coeffs) > 1 else 0.0
    intercept_with = float(coeffs[0]) if len(coeffs) > 0 else 0.0
    
    # WITHOUT 2-kp
    data_no2kp = behavior_data[behavior_data['Filter Set'] != 'nose_butt']
    
    if len(data_no2kp) >= 3:
        r_without, p_without = pearsonr(data_no2kp['Num_Keypoints'], data_no2kp['Value'])
        r2_without = r_without ** 2
        
        # Fit regression to get slope and intercept
        x_no2kp = data_no2kp['Num_Keypoints'].values
        y_no2kp = data_no2kp['Value'].values
        p_fit_no2kp = Polynomial.fit(x_no2kp, y_no2kp, 1)
        coeffs_no2kp = p_fit_no2kp.convert().coef
        slope_without = float(coeffs_no2kp[1]) if len(coeffs_no2kp) > 1 else 0.0
        intercept_without = float(coeffs_no2kp[0]) if len(coeffs_no2kp) > 0 else 0.0
        
        delta_r2 = r2_with - r2_without
        delta_slope = slope_with - slope_without
    else:
        r_without = np.nan
        r2_without = np.nan
        p_without = np.nan
        slope_without = np.nan
        intercept_without = np.nan
        delta_r2 = np.nan
        delta_slope = np.nan
    
    results_other.append({
        'Behavior': behavior_display,
        # With 2-kp metrics
        'Slope_with_2kp': slope_with,
        'Intercept_with_2kp': intercept_with,
        'R2_with_2kp': r2_with,
        'p_with_2kp': p_with,
        # Without 2-kp metrics
        'Slope_without_2kp': slope_without,
        'Intercept_without_2kp': intercept_without,
        'R2_without_2kp': r2_without,
        'p_without_2kp': p_without,
        # Differences
        'Delta_Slope': delta_slope,
        'Delta_R2': delta_r2,
        'Percent_Reduction_R2': (delta_r2 / r2_with * 100) if r2_with > 0 else np.nan
    })

results_other_df = pd.DataFrame(results_other)
results_other_df.to_csv('./plots/correlation_sensitivity_plotnine.csv', index=False)
print(f"  Saved: correlation_sensitivity_plotnine.csv ({len(results_other_df)} behaviors)")

# Statistics for "other" group - feature-count x-axis (with sensitivity analysis)
results_other_features = []
for behavior in behaviors:
    behavior_data = other_data[other_data['Behavior'] == behavior].dropna(
        subset=['Num_Features', 'Value']
    )

    if len(behavior_data) < 3:
        continue

    behavior_display = BEHAVIOR_DISPLAY_NAMES.get(behavior, behavior)

    # WITH 2-kp
    r_with, p_with = pearsonr(behavior_data['Num_Features'], behavior_data['Value'])
    r2_with = r_with ** 2

    # Fit regression to get slope and intercept
    x = behavior_data['Num_Features'].values
    y = behavior_data['Value'].values
    p_fit = Polynomial.fit(x, y, 1)
    coeffs = p_fit.convert().coef
    slope_with = float(coeffs[1]) if len(coeffs) > 1 else 0.0
    intercept_with = float(coeffs[0]) if len(coeffs) > 0 else 0.0

    # WITHOUT 2-kp
    data_no2kp = behavior_data[behavior_data['Filter Set'] != 'nose_butt']

    if len(data_no2kp) >= 3:
        r_without, p_without = pearsonr(data_no2kp['Num_Features'], data_no2kp['Value'])
        r2_without = r_without ** 2

        x_no2kp = data_no2kp['Num_Features'].values
        y_no2kp = data_no2kp['Value'].values
        p_fit_no2kp = Polynomial.fit(x_no2kp, y_no2kp, 1)
        coeffs_no2kp = p_fit_no2kp.convert().coef
        slope_without = float(coeffs_no2kp[1]) if len(coeffs_no2kp) > 1 else 0.0
        intercept_without = float(coeffs_no2kp[0]) if len(coeffs_no2kp) > 0 else 0.0

        delta_r2 = r2_with - r2_without
        delta_slope = slope_with - slope_without
    else:
        r2_without = np.nan
        p_without = np.nan
        slope_without = np.nan
        intercept_without = np.nan
        delta_r2 = np.nan
        delta_slope = np.nan

    results_other_features.append({
        'Behavior': behavior_display,
        # With 2-kp metrics
        'Slope_with_2kp': slope_with,
        'Intercept_with_2kp': intercept_with,
        'R2_with_2kp': r2_with,
        'p_with_2kp': p_with,
        # Without 2-kp metrics
        'Slope_without_2kp': slope_without,
        'Intercept_without_2kp': intercept_without,
        'R2_without_2kp': r2_without,
        'p_without_2kp': p_without,
        # Differences
        'Delta_Slope': delta_slope,
        'Delta_R2': delta_r2,
        'Percent_Reduction_R2': (delta_r2 / r2_with * 100) if r2_with > 0 else np.nan
    })

results_other_features_df = pd.DataFrame(results_other_features)
results_other_features_df.to_csv('./plots/correlation_sensitivity_features_plotnine.csv', index=False)
print(f"  Saved: correlation_sensitivity_features_plotnine.csv ({len(results_other_features_df)} behaviors)")

# Statistics for "named" group
results_named = []
for behavior in behaviors:
    behavior_data = named_data[named_data['Behavior'] == behavior].dropna(
        subset=['Num_Keypoints', 'Value']
    )
    
    if len(behavior_data) < 3:
        continue
    
    behavior_display = BEHAVIOR_DISPLAY_NAMES.get(behavior, behavior)
    
    # Calculate correlation and regression
    r, p = pearsonr(behavior_data['Num_Keypoints'], behavior_data['Value'])
    r2 = r ** 2
    
    # Fit regression to get slope and intercept
    x = behavior_data['Num_Keypoints'].values
    y = behavior_data['Value'].values
    p_fit = Polynomial.fit(x, y, 1)
    coeffs = p_fit.convert().coef
    slope = float(coeffs[1]) if len(coeffs) > 1 else 0.0
    intercept = float(coeffs[0]) if len(coeffs) > 0 else 0.0
    
    results_named.append({
        'Behavior': behavior_display,
        'Slope': slope,
        'Intercept': intercept,
        'R2': r2,
        'p_value': p
    })

results_named_df = pd.DataFrame(results_named)
results_named_df.to_csv('./plots/correlation_named_plotnine.csv', index=False)
print(f"  Saved: correlation_named_plotnine.csv ({len(results_named_df)} behaviors)")

# Statistics for "named" group - feature-count x-axis
results_named_features = []
for behavior in behaviors:
    behavior_data = named_data[named_data['Behavior'] == behavior].dropna(
        subset=['Num_Features', 'Value']
    )

    if len(behavior_data) < 3:
        continue

    behavior_display = BEHAVIOR_DISPLAY_NAMES.get(behavior, behavior)

    r, p = pearsonr(behavior_data['Num_Features'], behavior_data['Value'])
    r2 = r ** 2

    x = behavior_data['Num_Features'].values
    y = behavior_data['Value'].values
    p_fit = Polynomial.fit(x, y, 1)
    coeffs = p_fit.convert().coef
    slope = float(coeffs[1]) if len(coeffs) > 1 else 0.0
    intercept = float(coeffs[0]) if len(coeffs) > 0 else 0.0

    results_named_features.append({
        'Behavior': behavior_display,
        'Slope': slope,
        'Intercept': intercept,
        'R2': r2,
        'p_value': p
    })

results_named_features_df = pd.DataFrame(results_named_features)
results_named_features_df.to_csv('./plots/correlation_named_features_plotnine.csv', index=False)
print(f"  Saved: correlation_named_features_plotnine.csv ({len(results_named_features_df)} behaviors)")

# ============================================================================
# Create formatted summary tables for publication
# ============================================================================

print("\nCreating formatted summary tables...")

# Named group - clean summary table
if len(results_named_df) > 0:
    # Sort by behavior order
    if BEHAVIOR_ORDER:
        behavior_to_idx = {BEHAVIOR_DISPLAY_NAMES.get(b, b): i for i, b in enumerate(BEHAVIOR_ORDER)}
        results_named_df['_sort_key'] = results_named_df['Behavior'].map(
            lambda x: behavior_to_idx.get(x, 999)
        )
        results_named_df = results_named_df.sort_values('_sort_key').drop(columns=['_sort_key'])
    
    # Create formatted table
    summary_named = results_named_df[['Behavior', 'Slope', 'R2', 'p_value']].copy()
    summary_named['Slope'] = summary_named['Slope'].apply(lambda x: f"{x:.4f}")
    summary_named['R2'] = summary_named['R2'].apply(lambda x: f"{x:.3f}")
    summary_named['p_value'] = summary_named['p_value'].apply(
        lambda x: f"{x:.4f}" if x >= 0.0001 else "<0.0001"
    )
    summary_named.columns = ['Behavior', 'Slope (m)', 'R²', 'p-value']
    
    summary_named.to_csv('./plots/correlation_summary_named.csv', index=False)
    print("  Saved: correlation_summary_named.csv")
    
    # Also save as formatted text table
    with open('./plots/correlation_summary_named.txt', 'w') as f:
        f.write("Correlation Analysis Summary - Named Keypoint Sets\n")
        f.write("=" * 80 + "\n\n")
        f.write("Slope (m): Change in F1 per additional keypoint\n")
        f.write("R²: Coefficient of determination\n")
        f.write("p-value: Statistical significance of correlation\n\n")
        f.write(summary_named.to_string(index=False))
        f.write("\n")
    print("  Saved: correlation_summary_named.txt")

# Named group (features) - clean summary table
if 'results_named_features_df' in locals() and len(results_named_features_df) > 0:
    if BEHAVIOR_ORDER:
        behavior_to_idx = {BEHAVIOR_DISPLAY_NAMES.get(b, b): i for i, b in enumerate(BEHAVIOR_ORDER)}
        results_named_features_df['_sort_key'] = results_named_features_df['Behavior'].map(
            lambda x: behavior_to_idx.get(x, 999)
        )
        results_named_features_df = results_named_features_df.sort_values('_sort_key').drop(columns=['_sort_key'])

    summary_named_features = results_named_features_df[['Behavior', 'Slope', 'R2', 'p_value']].copy()
    summary_named_features['Slope'] = summary_named_features['Slope'].apply(lambda x: f"{x:.4f}")
    summary_named_features['R2'] = summary_named_features['R2'].apply(lambda x: f"{x:.3f}")
    summary_named_features['p_value'] = summary_named_features['p_value'].apply(
        lambda x: f"{x:.4f}" if x >= 0.0001 else "<0.0001"
    )
    summary_named_features.columns = ['Behavior', 'Slope (m)', 'R²', 'p-value']

    summary_named_features.to_csv('./plots/correlation_summary_named_features.csv', index=False)
    print("  Saved: correlation_summary_named_features.csv")

    with open('./plots/correlation_summary_named_features.txt', 'w') as f:
        f.write("Correlation Analysis Summary - Named Keypoint Sets (Feature Count)\n")
        f.write("=" * 80 + "\n\n")
        f.write("Slope (m): Change in F1 per additional feature\n")
        f.write("R²: Coefficient of determination\n")
        f.write("p-value: Statistical significance of correlation\n\n")
        f.write(summary_named_features.to_string(index=False))
        f.write("\n")
    print("  Saved: correlation_summary_named_features.txt")

# Other group - summary table with both conditions
if len(results_other_df) > 0:
    # Sort by behavior order
    if BEHAVIOR_ORDER:
        behavior_to_idx = {BEHAVIOR_DISPLAY_NAMES.get(b, b): i for i, b in enumerate(BEHAVIOR_ORDER)}
        results_other_df['_sort_key'] = results_other_df['Behavior'].map(
            lambda x: behavior_to_idx.get(x, 999)
        )
        results_other_df = results_other_df.sort_values('_sort_key').drop(columns=['_sort_key'])
    
    # Create formatted table
    summary_other = pd.DataFrame({
        'Behavior': results_other_df['Behavior'],
        'Slope_with_2kp': results_other_df['Slope_with_2kp'].apply(
            lambda x: f"{x:.4f}" if not np.isnan(x) else "N/A"
        ),
        'R2_with_2kp': results_other_df['R2_with_2kp'].apply(
            lambda x: f"{x:.3f}" if not np.isnan(x) else "N/A"
        ),
        'p_with_2kp': results_other_df['p_with_2kp'].apply(
            lambda x: f"{x:.4f}" if not np.isnan(x) and x >= 0.0001 else ("<0.0001" if not np.isnan(x) else "N/A")
        ),
        'Slope_without_2kp': results_other_df['Slope_without_2kp'].apply(
            lambda x: f"{x:.4f}" if not np.isnan(x) else "N/A"
        ),
        'R2_without_2kp': results_other_df['R2_without_2kp'].apply(
            lambda x: f"{x:.3f}" if not np.isnan(x) else "N/A"
        ),
        'p_without_2kp': results_other_df['p_without_2kp'].apply(
            lambda x: f"{x:.4f}" if not np.isnan(x) and x >= 0.0001 else ("<0.0001" if not np.isnan(x) else "N/A")
        ),
        'Delta_Slope': results_other_df['Delta_Slope'].apply(
            lambda x: f"{x:.4f}" if not np.isnan(x) else "N/A"
        ),
        'Delta_R2': results_other_df['Delta_R2'].apply(
            lambda x: f"{x:.3f}" if not np.isnan(x) else "N/A"
        ),
    })
    summary_other.columns = [
        'Behavior', 
        'Slope (m) - With 2-kp', 'R² - With 2-kp', 'p-value - With 2-kp',
        'Slope (m) - Without 2-kp', 'R² - Without 2-kp', 'p-value - Without 2-kp',
        'Δ Slope', 'Δ R²'
    ]
    
    summary_other.to_csv('./plots/correlation_summary_other.csv', index=False)
    print("  Saved: correlation_summary_other.csv")
    
    # Also save as formatted text table
    with open('./plots/correlation_summary_other.txt', 'w') as f:
        f.write("Correlation Analysis Summary - Other Keypoint Sets\n")
        f.write("=" * 100 + "\n\n")
        f.write("Slope (m): Change in F1 per additional keypoint\n")
        f.write("R²: Coefficient of determination\n")
        f.write("p-value: Statistical significance of correlation\n")
        f.write("Δ Slope: Change in slope when removing 2-kp configuration\n")
        f.write("Δ R²: Change in R² when removing 2-kp configuration\n\n")
        f.write(summary_other.to_string(index=False))
        f.write("\n")
    print("  Saved: correlation_summary_other.txt")

# Other group (features) - summary table with both conditions
if 'results_other_features_df' in locals() and len(results_other_features_df) > 0:
    if BEHAVIOR_ORDER:
        behavior_to_idx = {BEHAVIOR_DISPLAY_NAMES.get(b, b): i for i, b in enumerate(BEHAVIOR_ORDER)}
        results_other_features_df['_sort_key'] = results_other_features_df['Behavior'].map(
            lambda x: behavior_to_idx.get(x, 999)
        )
        results_other_features_df = results_other_features_df.sort_values('_sort_key').drop(columns=['_sort_key'])

    summary_other_features = pd.DataFrame({
        'Behavior': results_other_features_df['Behavior'],
        'Slope_with_2kp': results_other_features_df['Slope_with_2kp'].apply(
            lambda x: f"{x:.4f}" if not np.isnan(x) else "N/A"
        ),
        'R2_with_2kp': results_other_features_df['R2_with_2kp'].apply(
            lambda x: f"{x:.3f}" if not np.isnan(x) else "N/A"
        ),
        'p_with_2kp': results_other_features_df['p_with_2kp'].apply(
            lambda x: f"{x:.4f}" if not np.isnan(x) and x >= 0.0001 else ("<0.0001" if not np.isnan(x) else "N/A")
        ),
        'Slope_without_2kp': results_other_features_df['Slope_without_2kp'].apply(
            lambda x: f"{x:.4f}" if not np.isnan(x) else "N/A"
        ),
        'R2_without_2kp': results_other_features_df['R2_without_2kp'].apply(
            lambda x: f"{x:.3f}" if not np.isnan(x) else "N/A"
        ),
        'p_without_2kp': results_other_features_df['p_without_2kp'].apply(
            lambda x: f"{x:.4f}" if not np.isnan(x) and x >= 0.0001 else ("<0.0001" if not np.isnan(x) else "N/A")
        ),
        'Delta_Slope': results_other_features_df['Delta_Slope'].apply(
            lambda x: f"{x:.4f}" if not np.isnan(x) else "N/A"
        ),
        'Delta_R2': results_other_features_df['Delta_R2'].apply(
            lambda x: f"{x:.3f}" if not np.isnan(x) else "N/A"
        ),
    })
    summary_other_features.columns = [
        'Behavior',
        'Slope (m) - With 2-kp', 'R² - With 2-kp', 'p-value - With 2-kp',
        'Slope (m) - Without 2-kp', 'R² - Without 2-kp', 'p-value - Without 2-kp',
        'Δ Slope', 'Δ R²'
    ]

    summary_other_features.to_csv('./plots/correlation_summary_other_features.csv', index=False)
    print("  Saved: correlation_summary_other_features.csv")

    with open('./plots/correlation_summary_other_features.txt', 'w') as f:
        f.write("Correlation Analysis Summary - Other Keypoint Sets (Feature Count)\n")
        f.write("=" * 100 + "\n\n")
        f.write("Slope (m): Change in F1 per additional feature\n")
        f.write("R²: Coefficient of determination\n")
        f.write("p-value: Statistical significance of correlation\n")
        f.write("Δ Slope: Change in slope when removing 2-kp configuration\n")
        f.write("Δ R²: Change in R² when removing 2-kp configuration\n\n")
        f.write(summary_other_features.to_string(index=False))
        f.write("\n")
    print("  Saved: correlation_summary_other_features.txt")
