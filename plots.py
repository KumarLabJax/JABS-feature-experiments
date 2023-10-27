import pandas as pd
import plotnine as p9

scaling_results = pd.read_csv('scaling_experiment_results.csv', header=0)
melted_df = pd.melt(scaling_results, id_vars=['instance', 'train_label_size', 'train_not_behavior', 'train_behavior', 'seed', 'filter_set', 'video_list', 'num_videos_used'], value_vars=['accuracy', 'precision', 'recall', 'f1', 'roc_auc'])

plot = (
	p9.ggplot(melted_df, p9.aes(x='train_label_size', y='value', color='filter_set'))
	+ p9.geom_point()
	+ p9.geom_smooth(alpha=0)
	+ p9.facet_wrap('~variable')
	+ p9.theme_bw()
	# + p9.scale_x_log10()
)

print(plot)
