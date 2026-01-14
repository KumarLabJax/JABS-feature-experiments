"""
Example: How to add ANOVA significance annotations to your plots.

This shows how to modify the save_bar function in plot_all_behaviors_subsets.py
to include significance indicators.
"""

# Example modification to the save_bar function:
"""
def save_bar(df_in, order_list, values_list, title, out_name, anova_results=None):
    df_loc = df_in.copy()
    df_loc['Filter Set Display'] = pd.Categorical(df_loc['Filter Set Display'], categories=order_list, ordered=True)
    err_col = 'Std' if 'Std' in df_loc.columns else ('Sem' if 'Sem' in df_loc.columns else None)
    if err_col:
        df_loc['ymin'] = (df_loc['Value'] - df_loc[err_col]).clip(lower=0, upper=1)
        df_loc['ymax'] = (df_loc['Value'] + df_loc[err_col]).clip(lower=0, upper=1)
    
    # ... existing plot code ...
    plot = (
        p9.ggplot(df_loc, p9.aes(x='Filter Set Display', y='Value', fill='Filter Set Display')) +
        p9.geom_bar(stat='identity', width=0.7) +
        (p9.geom_errorbar(p9.aes(ymin='ymin', ymax='ymax'), width=0.2, size=0.5)
         if 'ymin' in df_loc.columns else p9.theme()) +
        # ... rest of plot ...
    )
    
    # Add significance annotations if ANOVA results provided
    if anova_results:
        from anova_plotting_utils import add_significance_to_plot
        plot = add_significance_to_plot(
            plot, anova_results, df_loc,
            behavior_col='Behavior',
            x_col='Filter Set Display',
            y_col='Value'
        )
    
    plot.save(os.path.join(output_dir, out_name), width=plot_width, height=plot_height)
"""

# To use:
# 1. Run ANOVA and save results:
#    python run_anova_f1_other_no_seg.py --group other --save-results anova_results.json
#
# 2. In your plotting script, load and use:
#    from anova_plotting_utils import load_anova_results
#    anova_results = load_anova_results('anova_results_other.json')
#    # Then pass anova_results to save_bar function

