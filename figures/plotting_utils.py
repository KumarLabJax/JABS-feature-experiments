import os
import pandas as pd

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
            - Value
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
                            metric_value = window_df[metric].mean()
                            baseline_value = baseline_values.get(metric, 0)
                            metric_data.append({
                                'Behavior': behavior,
                                'Filter Set': filter_set,
                                'Window Set': ws,
                                'Metric': metric,
                                'Value': metric_value,
                                'Offset': metric_value - baseline_value,
                                'Training Data Count': training_data_counts.get(behavior, 0)
                            })
    return pd.DataFrame(metric_data) 