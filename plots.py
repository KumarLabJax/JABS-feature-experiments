import pandas as pd
import plotnine as p9
import colorsys
import matplotlib.colors as mc

# Adopted from colorbrewer2.org
colors = {
    'base': '#b3b3b3',
    'keypoints': '#984ea3',
    'segmentation': '#4daf4a',
    'moseq_no_paws_no_tail': '#e41a1c',
    'mars_no_front_paws_no_center_spine': '#ff7f00',
    'sun_wang_paper_mars_no_tail': '#f781bf',
    'no_ears': '#e41a1c',
    'no_nose_no_tail': '#e41a1c',
    'no_paws': '#e41a1c',
    'no_tail': '#e41a1c',
    'nose_butt': '#ffff33',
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


for color_key, color_val in colors.copy().items():
    colors[color_key + ' fft'] = adjust_lightness(color_val, 0.6)
    colors[color_key + ' jabs'] = adjust_lightness(color_val, 1.5)
    colors[color_key + ' jaaba'] = adjust_lightness(color_val, 1.0)


scaling_results = pd.read_csv('../scaling_results_2023-10-31.csv', header=0)
scaling_results_2 = pd.read_csv('../scaling_experiment_results.csv', header=0)
scaling_results = pd.concat([scaling_results, scaling_results_2])
scaling_results['feature_set'] = scaling_results['filter_set'] + ' ' + scaling_results['window_set']
melted_df = pd.melt(scaling_results, id_vars=['instance', 'train_label_size', 'train_not_behavior', 'train_behavior', 'seed', 'filter_set', 'window_set', 'feature_set', 'feature_count', 'video_list', 'num_videos_used'], value_vars=['accuracy', 'precision', 'recall', 'f1', 'roc_auc'])

subset = melted_df['feature_set'].isin(['segmentation fft', 'segmentation jabs', 'segmentation jaaba', 'keypoints jabs', 'keypoints fft', 'keypoints jaaba'])
# subset = melted_df['feature_set'].isin(['nose_butt fft', 'nose_butt jabs', 'nose_butt jaaba', 'keypoints jabs'])
window_choice = 'jaaba'
subset = melted_df['feature_set'].isin(['nose_butt ' + window_choice, 'paws_and_nose ' + window_choice, 'no_paws ' + window_choice, 'no_nose_no_tail ' + window_choice, 'no_tail ' + window_choice, 'mars_no_front_paws_no_center_spine ' + window_choice, 'moseq_no_paws_no_tail ' + window_choice, 'sun_wang_paper_mars_no_tail ' + window_choice, 'keypoints ' + window_choice, 'segmentation ' + window_choice])

plot = (
    p9.ggplot(melted_df[subset], p9.aes(x='train_label_size', y='value', color='feature_set'))
    # p9.ggplot(melted_df, p9.aes(x='train_label_size', y='value', group='feature_set', color='feature_set'))
    + p9.geom_point()
    + p9.geom_smooth(alpha=0, method='auto', se=False)
    + p9.facet_wrap('~variable')
    + p9.theme_bw()
    + p9.scale_color_manual(values=colors)
    # + p9.scale_x_log10()
)

print(plot)
