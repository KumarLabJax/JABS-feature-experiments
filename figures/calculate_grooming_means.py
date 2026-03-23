"""
Calculate mean metrics for grooming behavior across all filter_set and window_set combinations.

This script reads the grooming.csv file and calculates mean values for:
- accuracy
- precision
- recall
- f1
- roc_auc

Outputs a table with means grouped by filter_set and window_set.
"""

import argparse
import os
import pandas as pd


def calculate_grooming_means(csv_path, output_dir):
    """
    Calculate mean metrics for grooming across all filter_set and window_set combinations.
    
    Args:
        csv_path: Path to the grooming.csv file
        output_dir: Directory to save output tables
    """
    # Read the CSV file
    print(f"Reading grooming data from: {csv_path}")
    df = pd.read_csv(csv_path)
    
    print(f"Loaded {len(df)} rows")
    print(f"Filter sets: {df['filter_set'].unique()}")
    print(f"Window sets: {df['window_set'].unique()}")
    print()
    
    # Metrics to calculate means for
    metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    
    # Group by filter_set and window_set and calculate means
    print("Calculating means grouped by filter_set and window_set...")
    grouped = df.groupby(['filter_set', 'window_set'])[metrics].mean().reset_index()
    
    # Round to 4 decimal places for readability
    for metric in metrics:
        grouped[metric] = grouped[metric].round(4)
    
    # Sort by filter_set, then window_set for consistent ordering
    grouped = grouped.sort_values(['filter_set', 'window_set']).reset_index(drop=True)
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Save as CSV
    csv_output_path = os.path.join(output_dir, 'grooming_means_table.csv')
    grouped.to_csv(csv_output_path, index=False)
    print(f"Saved CSV table to: {csv_output_path}")
    
    # Also save as a formatted text table
    txt_output_path = os.path.join(output_dir, 'grooming_means_table.txt')
    with open(txt_output_path, 'w') as f:
        f.write("Grooming Behavior - Mean Metrics by Filter Set and Window Set\n")
        f.write("=" * 120 + "\n\n")
        f.write("Metrics: accuracy, precision, recall, f1, roc_auc\n")
        f.write("All values are means across all replicates.\n\n")
        f.write(grouped.to_string(index=False))
        f.write("\n\n")
        f.write(f"Total combinations: {len(grouped)}\n")
    print(f"Saved formatted text table to: {txt_output_path}")
    
    # Print summary
    print("\n" + "=" * 120)
    print("SUMMARY TABLE")
    print("=" * 120)
    print(grouped.to_string(index=False))
    print()
    print(f"Total filter_set × window_set combinations: {len(grouped)}")
    
    # Also create a summary by filter_set only (averaging across window_sets)
    print("\n" + "=" * 120)
    print("SUMMARY BY FILTER SET (averaged across all window sets)")
    print("=" * 120)
    filter_set_summary = df.groupby('filter_set')[metrics].mean().reset_index()
    for metric in metrics:
        filter_set_summary[metric] = filter_set_summary[metric].round(4)
    filter_set_summary = filter_set_summary.sort_values('filter_set').reset_index(drop=True)
    print(filter_set_summary.to_string(index=False))
    
    # Save filter_set summary
    filter_set_csv_path = os.path.join(output_dir, 'grooming_means_by_filter_set.csv')
    filter_set_summary.to_csv(filter_set_csv_path, index=False)
    print(f"\nSaved filter_set summary to: {filter_set_csv_path}")
    
    # Also create a summary by window_set only (averaging across filter_sets)
    print("\n" + "=" * 120)
    print("SUMMARY BY WINDOW SET (averaged across all filter sets)")
    print("=" * 120)
    window_set_summary = df.groupby('window_set')[metrics].mean().reset_index()
    for metric in metrics:
        window_set_summary[metric] = window_set_summary[metric].round(4)
    window_set_summary = window_set_summary.sort_values('window_set').reset_index(drop=True)
    print(window_set_summary.to_string(index=False))
    
    # Save window_set summary
    window_set_csv_path = os.path.join(output_dir, 'grooming_means_by_window_set.csv')
    window_set_summary.to_csv(window_set_csv_path, index=False)
    print(f"\nSaved window_set summary to: {window_set_csv_path}")
    
    print("\nDone!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Calculate mean metrics for grooming behavior across all filter_set and window_set combinations."
    )
    parser.add_argument(
        '--csv_path',
        type=str,
        default='/projects/kumar-lab/choij/cvpr_2024/behavior_exported_classifiers/outfiles/grooming.csv',
        help='Path to the grooming.csv file'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help='Directory to save output tables'
    )
    
    args = parser.parse_args()
    
    calculate_grooming_means(args.csv_path, args.output_dir)
