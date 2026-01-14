import colorsys
from itertools import chain

import matplotlib.colors as mc
import pandas as pd
import plotnine as p9
import numpy as np

# Adopted from colorbrewer2.org - original color scheme
colors = {
    'cnn': '#000000',
    'base': '#b3b3b3',
    'keypoints': '#984ea3',
    'segmentation': '#4daf4a',
    'moseq_no_paws_no_tail': '#2b8cbe',
    'mars_no_front_paws_no_center_spine': '#ff7f00',
    'sun_wang_paper_mars_no_tail': '#f781bf',
    'no_ears': '#2b8cbe',
    'no_nose_no_tail': '#ff7f00',
    'no_paws': '#f781bf',
    'no_tail': '#e41a1c',
    'nose_butt': '#888888',
    'paws_and_nose': '#ffff33',
}

# Adopted from https://stackoverflow.com/a/49601444
def adjust_lightness(color, amount=0.5):
    """Lightens a color given a matplotlib name.

    Args:
        color: input color to adjust
        amount: multiplier to adjust color. < 1 lightens and > 1 darkens
    """
    try:
        c = mc.cnames[color]
    except KeyError:
        c = color
    c = colorsys.rgb_to_hls(*mc.to_rgb(c))
    return mc.to_hex(colorsys.hls_to_rgb(c[0], max(0, min(1, amount * c[1])), c[2]))

plot_translation = {
    # Metrics
    'accuracy': 'Accuracy',
    'f1': 'F1-score',
    'roc_auc': 'ROC AUC',
    'precision': 'Precision',
    'recall': 'Recall',
    # Feature sets
    'cnn': 'CNN',
    'base': 'Baseline',
    'keypoints': 'All Keypoints',
    'segmentation': 'Segmentation',
    'mars_no_front_paws_no_center_spine': 'MARS Keypoints',
    'moseq_no_paws_no_tail': 'MoSeq Keypoints',
    'sun_wang_paper_mars_no_tail': 'Mouse Resource',
    'no_ears': 'No Ears',
    'no_tail': 'No Tail',
    'no_paws': 'No Paws',
    'no_nose_no_tail': 'No Nose or Tail',
    'paws_and_nose': 'Nose and Paws',
    'nose_butt': 'Nose and Base Tail',
    # Window sets
    'none': '',
    'fft': 'FFT Window',
    'jaaba': 'JAABA Window',
    'jabs': 'JABS Window',
}

# Build color combinations with window sets using original logic
for color_key, color_val in colors.copy().items():
    fft_scale, jabs_scale, jaaba_scale = 0.6, 1.5, 1.0
    colors[plot_translation[color_key]] = color_val
    colors[color_key + ' fft'] = adjust_lightness(color_val, fft_scale)
    colors[plot_translation[color_key] + ' ' + plot_translation['fft']] = adjust_lightness(color_val, fft_scale)
    colors[color_key + ' jabs'] = adjust_lightness(color_val, jabs_scale)
    colors[plot_translation[color_key] + ' ' + plot_translation['jabs']] = adjust_lightness(color_val, jabs_scale)
    colors[color_key + ' jaaba'] = adjust_lightness(color_val, jaaba_scale)
    colors[plot_translation[color_key] + ' ' + plot_translation['jaaba']] = adjust_lightness(color_val, jaaba_scale)


result_files = ['../scaling_results_cnn.csv', '../scaling_results_2023-10-31.csv', '../scaling_results_FULL.csv', '../scaling_results_gumbel.csv']
scaling_results = pd.concat([pd.read_csv(x, header=0) for x in result_files])
scaling_results['feature_set'] = scaling_results['filter_set'] + ' ' + scaling_results['window_set']
# Only include precision, recall, and f1-score
melted_df = pd.melt(scaling_results, id_vars=['instance', 'train_label_size', 'train_not_behavior', 'train_behavior', 'seed', 'feature_file', 'filter_set', 'window_set', 'feature_set', 'feature_count', 'video_list', 'num_videos_used'], value_vars=['precision', 'recall', 'f1'])

# Do some manual ordering such that items show up as expected (only precision, recall, f1)
melted_df['variable'] = pd.Categorical([plot_translation[x] for x in melted_df['variable']], categories=[plot_translation[x] for x in ['precision', 'recall', 'f1']])
melted_df['filter_set'] = pd.Categorical([plot_translation[x] for x in melted_df['filter_set']], categories=[plot_translation[x] for x in ['cnn', 'base', 'keypoints', 'mars_no_front_paws_no_center_spine', 'moseq_no_paws_no_tail', 'sun_wang_paper_mars_no_tail', 'segmentation', 'no_ears', 'no_tail', 'no_paws', 'no_nose_no_tail', 'paws_and_nose', 'nose_butt']])
melted_df['window_set'] = pd.Categorical([plot_translation[x] for x in melted_df['window_set']], categories=[plot_translation[x] for x in ['none', 'fft', 'jaaba', 'jabs']])
melted_df['feature_set'] = melted_df['filter_set'].astype(str) + ' ' + melted_df['window_set'].astype(str)

original_performance = melted_df[melted_df['feature_set'].astype(str)==plot_translation['cnn'] + ' ']
# Also only include the final model
original_performance = original_performance[original_performance['feature_file'] == '4ModelConsensusDatasetTrainInfer_meancons.csv']

# Prepare data for each plot row
# Row 1: segmentation and keypoints with all window sets
feature_sets_1 = ['segmentation', 'keypoints']
window_sets_1 = ['fft', 'jaaba', 'jabs']
selected_features_1 = list(chain.from_iterable([[plot_translation[x] + ' ' + plot_translation[y] for x in feature_sets_1] for y in window_sets_1])) 
subset_1 = melted_df['feature_set'].isin(selected_features_1)
df_1 = melted_df[subset_1].copy()
df_1['plot_group'] = 'Windows'
df_1['color_var'] = df_1['feature_set']  # Use feature_set for coloring

# Row 2: named keypoint sets with fft window
feature_sets_2 = ['mars_no_front_paws_no_center_spine', 'moseq_no_paws_no_tail', 'sun_wang_paper_mars_no_tail', 'keypoints']
window_sets_2 = ['fft']
selected_features_2 = list(chain.from_iterable([[plot_translation[x] + ' ' + plot_translation[y] for x in feature_sets_2] for y in window_sets_2])) 
subset_2 = melted_df['feature_set'].isin(selected_features_2)
df_2 = melted_df[subset_2].copy()
df_2['plot_group'] = 'Named Keypoints'
df_2['color_var'] = df_2['filter_set']  # Use filter_set for coloring

# Row 3: other keypoint sets with fft window
feature_sets_3 = ['keypoints', 'nose_butt', 'paws_and_nose', 'no_ears', 'no_paws', 'no_nose_no_tail', 'no_tail']
window_sets_3 = ['fft']
selected_features_3 = list(chain.from_iterable([[plot_translation[x] + ' ' + plot_translation[y] for x in feature_sets_3] for y in window_sets_3])) 
subset_3 = melted_df['feature_set'].isin(selected_features_3)
df_3 = melted_df[subset_3].copy()
df_3['plot_group'] = 'Other Keypoints'
df_3['color_var'] = df_3['filter_set']  # Use filter_set for coloring

# Combine all dataframes
combined_df = pd.concat([df_1, df_2, df_3], ignore_index=True)
combined_df['plot_group'] = pd.Categorical(
    combined_df['plot_group'],
    categories=['Windows', 'Named Keypoints', 'Other Keypoints'],
    ordered=True
)

# Prepare original_performance for all groups
original_perf_1 = original_performance.copy()
original_perf_1['plot_group'] = 'Windows'
original_perf_2 = original_performance.copy()
original_perf_2['plot_group'] = 'Named Keypoints'
original_perf_3 = original_performance.copy()
original_perf_3['plot_group'] = 'Other Keypoints'
original_perf_combined = pd.concat([original_perf_1, original_perf_2, original_perf_3], ignore_index=True)
original_perf_combined['plot_group'] = pd.Categorical(
    original_perf_combined['plot_group'],
    categories=['Windows', 'Named Keypoints', 'Other Keypoints'],
    ordered=True
)

# Get all unique color_var values across all groups for unified color mapping
all_color_vars = sorted([cv for cv in combined_df['color_var'].unique() if pd.notna(cv)])
all_plot_colors = {cv: colors.get(cv, '#CCCCCC') for cv in all_color_vars if cv is not None}

combined_df.to_csv('combined_df.csv')

# Create combined plot
plot = (
    p9.ggplot(combined_df, p9.aes(x='train_label_size', y='value', color='color_var'))
    + p9.geom_smooth(alpha=0, method='auto', se=False)
    + p9.geom_point(original_perf_combined, p9.aes(x='train_label_size', y='value'), shape='*', color='black', size=3, fill='#ffffff00')
    + p9.facet_grid('plot_group ~ variable', scales='free_y')
    + p9.scale_y_continuous(breaks=np.arange(0.4, 1.2, 0.2), limits=(0.4, 1.0))
    + p9.theme_bw()
    + p9.theme(
        panel_border=p9.element_rect(color='black', size=1),
        panel_grid_major=p9.element_line(color='grey', alpha=0.3),
        panel_grid_minor=p9.element_blank(),
        strip_background=p9.element_blank(),
        strip_text_y=p9.element_text(size=11, angle=90, ha='left'),
        legend_position='none',
    )
    + p9.guides(color=p9.guide_legend(override_aes={'size': 0, 'alpha': 0}))
    + p9.scale_color_manual(values=all_plot_colors, limits=all_color_vars)
    + p9.scale_x_log10()
    + p9.labs(x='Annotation Dataset Size', y='', color='Feature Set')
)

# print(plot)
scale = 0.7
plot.save('fig_combined.svg', width=4.5 * scale, height=7 * scale)
