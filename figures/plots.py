import pandas as pd
import plotnine as p9
import numpy as np
import colorsys
import matplotlib.colors as mc
from itertools import chain

# Adopted from colorbrewer2.org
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
melted_df = pd.melt(scaling_results, id_vars=['instance', 'train_label_size', 'train_not_behavior', 'train_behavior', 'seed', 'feature_file', 'filter_set', 'window_set', 'feature_set', 'feature_count', 'video_list', 'num_videos_used'], value_vars=['accuracy', 'precision', 'recall', 'f1', 'roc_auc'])

# Do some manual ordering such that items show up as expected
melted_df['variable'] = pd.Categorical([plot_translation[x] for x in melted_df['variable']], categories=[plot_translation[x] for x in ['accuracy', 'f1', 'roc_auc', 'precision', 'recall']])
melted_df['filter_set'] = pd.Categorical([plot_translation[x] for x in melted_df['filter_set']], categories=[plot_translation[x] for x in ['cnn', 'base', 'keypoints', 'mars_no_front_paws_no_center_spine', 'moseq_no_paws_no_tail', 'sun_wang_paper_mars_no_tail', 'segmentation', 'no_ears', 'no_tail', 'no_paws', 'no_nose_no_tail', 'paws_and_nose', 'nose_butt']])
melted_df['window_set'] = pd.Categorical([plot_translation[x] for x in melted_df['window_set']], categories=[plot_translation[x] for x in ['none', 'fft', 'jaaba', 'jabs']])
melted_df['feature_set'] = melted_df['filter_set'].astype(str) + ' ' + melted_df['window_set'].astype(str)

original_performance = melted_df[melted_df['feature_set'].astype(str)==plot_translation['cnn'] + ' ']
# Also only include the final model
original_performance = original_performance[original_performance['feature_file'] == '4ModelConsensusDatasetTrainInfer_meancons.csv']

feature_sets = ['segmentation', 'keypoints']
window_sets = ['fft', 'jaaba', 'jabs']
selected_features = list(chain.from_iterable([[plot_translation[x] + ' ' + plot_translation[y] for x in feature_sets] for y in window_sets])) 
subset = melted_df['feature_set'].isin(selected_features)

plot = (
    p9.ggplot(melted_df[subset], p9.aes(x='train_label_size', y='value', color='feature_set'))
    # + p9.geom_point(p9.aes(shape='window_set', fill='feature_set'), color='black', alpha=0.3)
    + p9.geom_smooth(alpha=0, method='auto', se=False)
    + p9.geom_point(original_performance, shape='*', color='black', size=3, fill='#ffffff00')
    + p9.facet_wrap('~variable')
    + p9.theme_bw()
    + p9.scale_color_manual(values=colors)
    + p9.scale_fill_manual(values=colors)
    + p9.scale_x_log10()
    + p9.theme(strip_background=p9.element_blank())
    + p9.labs(x='Annotation Dataset Size, examples', y='', color='Feature Set')
)

# print(plot)
scale = 0.7
plot.save('fig_1.pdf', width=10.0 * scale, height=6.5 * scale)

feature_sets = ['mars_no_front_paws_no_center_spine', 'moseq_no_paws_no_tail', 'sun_wang_paper_mars_no_tail', 'keypoints', 'segmentation']
window_sets = ['fft']
selected_features = list(chain.from_iterable([[plot_translation[x] + ' ' + plot_translation[y] for x in feature_sets] for y in window_sets])) 
subset = melted_df['feature_set'].isin(selected_features)

plot = (
    p9.ggplot(melted_df[subset], p9.aes(x='train_label_size', y='value', color='filter_set'))
    # + p9.geom_point(p9.aes(shape='window_set', fill='feature_set'), color='black', alpha=0.3)
    + p9.geom_smooth(alpha=0, method='auto', se=False)
    + p9.geom_point(original_performance, p9.aes(x='train_label_size', y='value'), shape='*', color='black', size=3, fill='#ffffff00')
    + p9.facet_wrap('~variable')
    + p9.theme_bw()
    + p9.scale_color_manual(values=colors)
    + p9.scale_fill_manual(values=colors)
    + p9.scale_x_log10()
    + p9.theme(strip_background=p9.element_blank())
    + p9.labs(x='Annotation Dataset Size, examples', y='', color='Feature Set')
)
# print(plot)
plot.save('fig_2a.pdf', width=10.0 * scale, height=6.5 * scale)


feature_sets = ['segmentation', 'keypoints', 'nose_butt', 'paws_and_nose', 'no_ears', 'no_paws', 'no_nose_no_tail', 'no_tail']
window_sets = ['fft']
selected_features = list(chain.from_iterable([[plot_translation[x] + ' ' + plot_translation[y] for x in feature_sets] for y in window_sets])) 
subset = melted_df['feature_set'].isin(selected_features)

plot = (
    p9.ggplot(melted_df[subset], p9.aes(x='train_label_size', y='value', color='filter_set'))
    # + p9.geom_point(p9.aes(shape='window_set', fill='feature_set'), color='black', alpha=0.3)
    + p9.geom_smooth(alpha=0, method='auto', se=False)
    + p9.geom_point(original_performance, shape='*', color='black', size=3, fill='#ffffff00')
    + p9.facet_wrap('~variable')
    + p9.theme_bw()
    + p9.scale_color_manual(values=colors)
    + p9.scale_fill_manual(values=colors)
    + p9.scale_x_log10()
    + p9.theme(strip_background=p9.element_blank())
    + p9.labs(x='Annotation Dataset Size, examples', y='', color='Feature Set')
)
# print(plot)
plot.save('fig_2b.pdf', width=10.0 * scale, height=6.5 * scale)
