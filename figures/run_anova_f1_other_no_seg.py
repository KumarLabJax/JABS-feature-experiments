"""
Statistical analysis script for F1 values by keypoint subset.

This script runs ANOVA to test if there are significant differences between keypoint subsets
for F1 scores. It can analyze either Named or Other keypoint sets (or both).

The script analyzes the same data that generates plots like:
- f1_values_by_keypoint_subset_other_no_seg.svg
- f1_values_by_keypoint_subset_named_no_seg.svg

Options:
1. One-way ANOVA per behavior (tests differences between keypoint subsets within each behavior)
2. Mixed-effects ANOVA across all behaviors (optional, tests differences while accounting for behavior)
3. Post-hoc Tukey HSD tests (only run when ANOVA is significant, p < 0.05)
4. Friedman test with Nemenyi post-hoc (use --friedman flag, assumes paired/repeated measures data)

The script also provides:
- Assumption checking (normality, homogeneity of variance)
- Post-hoc tests (Tukey HSD) for all pairwise comparisons
- Friedman test with Nemenyi post-hoc for paired/repeated measures data (use --friedman flag)
- Summary statistics (mean, std, sem, n)

Usage:
    python run_anova_f1_other_no_seg.py --group both
    python run_anova_f1_other_no_seg.py --group named
    python run_anova_f1_other_no_seg.py --group other --mixed
    python run_anova_f1_other_no_seg.py --group both --friedman
"""

import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import f_oneway, levene, normaltest, shapiro, friedmanchisquare
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multicomp import pairwise_tukeyhsd

# Try to import scikit-posthocs for post-hoc tests (non-parametric)
try:
    import scikit_posthocs as sp
    HAS_SCIKIT_POSTHOCS = True
except ImportError:
    HAS_SCIKIT_POSTHOCS = False
    print("Warning: scikit-posthocs not available. Post-hoc tests will use manual implementation.")

from plotting_config import (
    BEHAVIOR_DISPLAY_NAMES,
    BEHAVIOR_ORDER,
    DATA_FOLDER,
    FILTER_SET_DISPLAY_NAMES,
    NAMED_KEYPOINT_SETS,
    OTHER_KEYPOINT_SETS,
)
from anova_plotting_utils import save_anova_results

warnings.filterwarnings('ignore')

# Window set to analyze (matching the plot)
WINDOW_SET = 'jabs_and_fft'
METRIC = 'f1'

def load_raw_data(data_folder, filter_sets, window_set, metric):
    """
    Load raw replicate-level data from CSV files.
    
    Returns:
        pd.DataFrame with columns: Behavior, filter_set, window_set, f1 (and other metrics)
    """
    all_data = []
    
    for filename in os.listdir(data_folder):
        if filename.endswith(".csv"):
            behavior = filename.replace(".csv", "")
            file_path = os.path.join(data_folder, filename)
            df = pd.read_csv(file_path)
            
            # Filter for desired filter sets and window set
            df_filtered = df[
                (df['filter_set'].isin(filter_sets)) & 
                (df['window_set'] == window_set)
            ].copy()
            
            if not df_filtered.empty:
                df_filtered['Behavior'] = behavior
                all_data.append(df_filtered)
    
    if not all_data:
        raise ValueError(f"No data found for filter_sets {filter_sets} and window_set {window_set}")
    
    combined_df = pd.concat(all_data, ignore_index=True)
    return combined_df

def check_assumptions(data, group_col, value_col):
    """
    Check ANOVA assumptions: normality and homogeneity of variance.
    
    Returns:
        dict with test results
    """
    results = {}
    groups = data[group_col].unique()
    
    # Normality test (Shapiro-Wilk for each group, if n <= 50, else D'Agostino)
    normality_results = {}
    for group in groups:
        group_data = data[data[group_col] == group][value_col].dropna()
        if len(group_data) < 3:
            normality_results[group] = {'test': 'insufficient_data', 'p': np.nan}
        elif len(group_data) <= 50:
            stat, p = shapiro(group_data)
            normality_results[group] = {'test': 'shapiro', 'statistic': stat, 'p': p}
        else:
            stat, p = normaltest(group_data)
            normality_results[group] = {'test': 'dagostino', 'statistic': stat, 'p': p}
    
    results['normality'] = normality_results
    
    # Homogeneity of variance (Levene's test)
    group_data_list = [data[data[group_col] == g][value_col].dropna().values for g in groups]
    if all(len(g) > 0 for g in group_data_list):
        levene_stat, levene_p = levene(*group_data_list)
        results['homogeneity'] = {'test': 'levene', 'statistic': levene_stat, 'p': levene_p}
    else:
        results['homogeneity'] = {'test': 'insufficient_data', 'p': np.nan}
    
    return results



def run_oneway_anova_per_behavior(data, behavior_col='Behavior', group_col='Filter Set Display', value_col='f1'):
    """
    Run one-way ANOVA separately for each behavior.

    Includes post-hoc Tukey HSD tests.
    
    Returns:
        dict with results per behavior
    """
    results = {}
    behaviors = data[behavior_col].unique()
    
    for behavior in behaviors:
        behavior_data = data[data[behavior_col] == behavior].copy()
        
        if behavior_data.empty:
            continue
        
        # Get groups and values
        groups = behavior_data[group_col].unique()
        if len(groups) < 2:
            results[behavior] = {
                'error': 'Insufficient groups for ANOVA (need at least 2)',
                'n_groups': len(groups)
            }
            continue
        
        group_data_list = [behavior_data[behavior_data[group_col] == g][value_col].dropna().values 
                          for g in groups]
        
        # Remove empty groups
        valid_groups = [g for g, d in zip(groups, group_data_list, strict=False) if len(d) > 0]
        valid_data = [d for d in group_data_list if len(d) > 0]
        
        if len(valid_groups) < 2:
            results[behavior] = {
                'error': 'Insufficient valid groups for ANOVA',
                'n_groups': len(valid_groups)
            }
            continue
        
        # Check assumptions
        behavior_subset = behavior_data[behavior_data[group_col].isin(valid_groups)]
        assumptions = check_assumptions(behavior_subset, group_col, value_col)
        
        # Run ANOVA
        f_stat, p_value = f_oneway(*valid_data)
        is_significant = p_value < 0.05
        
        # Calculate summary statistics
        summary_stats = {}
        for group, group_vals in zip(valid_groups, valid_data, strict=False):
            sem = np.std(group_vals, ddof=1) / np.sqrt(len(group_vals)) if len(group_vals) > 1 else 0
            summary_stats[group] = {
                'n': len(group_vals),
                'mean': np.mean(group_vals),
                'std': np.std(group_vals, ddof=1),
                'sem': sem
            }
        
        # Post-hoc tests (Tukey HSD) - only run if ANOVA is significant
        posthoc_results = None
        significant_pairs = []
        pairwise_pvalues = {}
        
        if is_significant:
            try:
                # Prepare data for Tukey HSD
                tukey_data = behavior_subset[[group_col, value_col]].dropna()
                if len(tukey_data) > 0 and len(tukey_data[group_col].unique()) > 1:
                    tukey = pairwise_tukeyhsd(
                        endog=tukey_data[value_col],
                        groups=tukey_data[group_col],
                        alpha=0.05
                    )
                    posthoc_results = {
                        'summary': str(tukey),
                        'reject': tukey.reject.tolist() if hasattr(tukey, 'reject') else None,
                        'pvalues': tukey.pvalues.tolist() if hasattr(tukey, 'pvalues') else None
                    }
                    
                    # Extract significant pairs and p-values from Tukey summary data
                    # Method 1: Use _results_table if available (most reliable)
                    if hasattr(tukey, '_results_table') and tukey._results_table is not None:
                        for row in tukey._results_table.data[1:]:  # Skip header row
                            group1, group2 = row[0], row[1]
                            p_adj = float(row[3])  # Adjusted p-value is typically in column 3
                            reject = row[-1]  # Last column is reject
                            
                            # Store p-value for all pairs
                            pair_key = tuple(sorted([group1, group2]))
                            pairwise_pvalues[pair_key] = p_adj
                            
                            # Check significance: use p-value directly (most reliable) OR reject flag
                            is_significant_pair = p_adj < 0.05
                            # Also check reject flag in case it's stored differently
                            if not is_significant_pair:
                                # Try to parse reject flag in various formats
                                if isinstance(reject, bool):
                                    is_significant_pair = reject
                                elif isinstance(reject, (str, np.bool_)):
                                    is_significant_pair = str(reject).lower() in ['true', '1', 'yes']
                                elif isinstance(reject, (int, np.integer)):
                                    is_significant_pair = bool(reject)
                            
                            if is_significant_pair:
                                significant_pairs.append((group1, group2))
                    
                    # Method 2: Use reject and pvalues arrays directly
                    elif hasattr(tukey, 'reject') and tukey.reject is not None:
                        sorted_groups = sorted(tukey_data[group_col].unique())
                        idx = 0
                        for i in range(len(sorted_groups)):
                            for j in range(i + 1, len(sorted_groups)):
                                pair_key = tuple(sorted([sorted_groups[i], sorted_groups[j]]))
                                
                                # Get p-value
                                if hasattr(tukey, 'pvalues') and idx < len(tukey.pvalues):
                                    p_adj = float(tukey.pvalues[idx])
                                    pairwise_pvalues[pair_key] = p_adj
                                    
                                    # Check significance: p-value < 0.05 OR reject flag
                                    is_significant_pair = p_adj < 0.05
                                    if not is_significant_pair and idx < len(tukey.reject):
                                        is_significant_pair = bool(tukey.reject[idx])
                                    
                                    if is_significant_pair:
                                        significant_pairs.append((sorted_groups[i], sorted_groups[j]))
                                elif idx < len(tukey.reject):
                                    # If we only have reject array, use that
                                    if bool(tukey.reject[idx]):
                                        significant_pairs.append((sorted_groups[i], sorted_groups[j]))
                                idx += 1
                    
                    # Method 3: If we have pvalues but no reject, use p-values only
                    elif hasattr(tukey, 'pvalues') and tukey.pvalues is not None:
                        sorted_groups = sorted(tukey_data[group_col].unique())
                        idx = 0
                        for i in range(len(sorted_groups)):
                            for j in range(i + 1, len(sorted_groups)):
                                pair_key = tuple(sorted([sorted_groups[i], sorted_groups[j]]))
                                if idx < len(tukey.pvalues):
                                    p_adj = float(tukey.pvalues[idx])
                                    pairwise_pvalues[pair_key] = p_adj
                                    if p_adj < 0.05:
                                        significant_pairs.append((sorted_groups[i], sorted_groups[j]))
                                idx += 1
            except Exception as e:
                posthoc_results = {'error': str(e)}
        else:
            # ANOVA not significant, skip post-hoc tests
            posthoc_results = {
                'summary': 'Post-hoc tests not performed (ANOVA p-value >= 0.05)',
                'skipped': True,
                'reason': f'ANOVA p-value = {p_value:.4f} >= 0.05'
            }
        
        results[behavior] = {
            'f_statistic': float(f_stat),
            'p_value': float(p_value),
            'significant': is_significant,
            'n_groups': len(valid_groups),
            'groups': list(valid_groups),
            'summary_stats': summary_stats,
            'assumptions': assumptions,
            'posthoc': posthoc_results,
            'significant_pairs': significant_pairs,
            'pairwise_pvalues': pairwise_pvalues
        }
    
    return results

def detect_replicate_id(data):
    """
    Detect if there's a column that identifies replicates across groups.
    Common names: 'replicate', 'instance', 'seed', 'run', 'fold', 'cv_fold', etc.
    
    Returns:
        str or None: Name of replicate ID column if found, None otherwise
    """
    # Check for common replicate ID column names (case-insensitive)
    possible_ids = ['replicate', 'instance', 'seed', 'run', 'fold', 'cv_fold', 'id', 'replicate_id', 
                     'fold_id', 'cross_validation_fold', 'cv_fold_id', 'split', 'train_split']
    
    # First try exact matches (case-sensitive)
    for col in possible_ids:
        if col in data.columns:
            return col
    
    # Then try case-insensitive matches
    data_cols_lower = {col.lower(): col for col in data.columns}
    for possible_id in possible_ids:
        if possible_id.lower() in data_cols_lower:
            return data_cols_lower[possible_id.lower()]
    
    return None


def run_friedman_per_behavior(data, behavior_col='Behavior', group_col='Filter Set Display', value_col='f1'):
    """
    Run Friedman test (non-parametric alternative to ANOVA) separately for each behavior.
    
    The Friedman test is appropriate for paired/repeated measures data (same replicates across groups).
    Includes post-hoc Nemenyi test (standard post-hoc for Friedman).
    
    Returns:
        dict with results per behavior
    """
    results = {}
    behaviors = data[behavior_col].unique()
    
    # Detect replicate ID column (for paired data)
    replicate_id_col = detect_replicate_id(data)
    
    for behavior in behaviors:
        behavior_data = data[data[behavior_col] == behavior].copy()
        
        if behavior_data.empty:
            continue
        
        # Get groups (keypoint sets/filter sets)
        groups = behavior_data[group_col].unique()
        if len(groups) < 2:
            results[behavior] = {
                'error': 'Insufficient groups for Friedman test (need at least 2)',
                'n_groups': len(groups)
            }
            continue
        
        # Always assume paired data (same replicates across keypoint sets)
        # If no replicate ID found, create temporary one based on row order
        if replicate_id_col is None or replicate_id_col not in behavior_data.columns:
            behavior_data['_temp_replicate_id'] = behavior_data.groupby(group_col).cumcount()
            replicate_id_col = '_temp_replicate_id'
        
        # Prepare data for Friedman test: need wide format with replicates as rows
        # and groups (keypoint sets) as columns
        try:
            # Pivot to wide format: replicate_id x group (keypoint set)
            pivot_data = behavior_data.pivot_table(
                index=replicate_id_col,
                columns=group_col,
                values=value_col,
                aggfunc='mean'  # In case of duplicates
            )
            
            # Remove rows with any missing values (Friedman requires complete cases)
            pivot_data = pivot_data.dropna()
            
            if len(pivot_data) < 2 or len(pivot_data.columns) < 2:
                results[behavior] = {
                    'error': 'Insufficient data for Friedman test after removing incomplete cases',
                    'n_groups': len(pivot_data.columns),
                    'n_replicates': len(pivot_data)
                }
                continue
            
            # Run Friedman test
            groups_list = [pivot_data[col].values for col in pivot_data.columns]
            stat, p_value = friedmanchisquare(*groups_list)
            is_significant = p_value < 0.05
            
            # Calculate summary statistics
            summary_stats = {}
            valid_groups = list(pivot_data.columns)
            for group in valid_groups:
                values = pivot_data[group].dropna()
                if len(values) > 0:
                    sem = np.std(values, ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0
                    summary_stats[group] = {
                        'n': len(values),
                        'mean': float(np.mean(values)),
                        'std': float(np.std(values, ddof=1)),
                        'sem': sem
                    }
            
            # Post-hoc tests (Nemenyi test) - only run if Friedman is significant
            posthoc_results = None
            significant_pairs = []
            pairwise_pvalues = {}
            
            if is_significant and HAS_SCIKIT_POSTHOCS and len(pivot_data.columns) > 1:
                try:
                    # Nemenyi test expects wide-format DataFrame (replicates as rows, groups as columns)
                    nemenyi_result = sp.posthoc_nemenyi_friedman(pivot_data)
                    
                    # Extract ALL pairwise comparisons (only upper triangle to avoid duplicates)
                    group_names = list(nemenyi_result.index)
                    for i, group1 in enumerate(group_names):
                        for j, group2 in enumerate(group_names):
                            if i < j:  # Only upper triangle (excludes diagonal)
                                p_adj = nemenyi_result.loc[group1, group2]
                                # Handle potential NaN or asymmetry
                                if pd.isna(p_adj):
                                    p_adj = nemenyi_result.loc[group2, group1]
                                
                                if not pd.isna(p_adj):
                                    p_adj = float(p_adj)
                                    
                                    # Ensure p-value is between 0 and 1 (safety check)
                                    if p_adj > 1.0:
                                        p_adj = 1.0
                                    elif p_adj < 0.0:
                                        p_adj = 0.0
                                    
                                    pair_key = tuple(sorted([group1, group2]))
                                    pairwise_pvalues[pair_key] = p_adj
                                    
                                    if p_adj < 0.05:
                                        significant_pairs.append((group1, group2))
                    
                    posthoc_results = {
                        'test': 'nemenyi',
                        'method': 'scikit-posthocs',
                        'summary': f"Nemenyi test (scikit-posthocs) - standard post-hoc for Friedman test"
                    }
                except Exception as e:
                    posthoc_results = {'error': str(e), 'test': 'nemenyi'}
            elif is_significant:
                posthoc_results = {
                    'test': 'nemenyi',
                    'error': 'scikit-posthocs not available for Nemenyi test',
                    'summary': 'Nemenyi test requires scikit-posthocs library'
                }
            else:
                # Friedman not significant, skip post-hoc tests
                posthoc_results = {
                    'test': 'nemenyi',
                    'summary': 'Post-hoc tests not performed (Friedman p-value >= 0.05)',
                    'skipped': True,
                    'reason': f'Friedman p-value = {p_value:.4f} >= 0.05'
                }
            
            results[behavior] = {
                'f_statistic': float(stat),  # Friedman chi-square statistic (stored as f_statistic for compatibility)
                'p_value': float(p_value),
                'significant': is_significant,
                'n_groups': len(valid_groups),
                'n_replicates': len(pivot_data),
                'groups': list(valid_groups),
                'summary_stats': summary_stats,
                'posthoc': posthoc_results,
                'significant_pairs': significant_pairs,
                'pairwise_pvalues': pairwise_pvalues
            }
        except Exception as e:
            results[behavior] = {
                'error': f'Error running Friedman test: {str(e)}',
                'n_groups': len(groups)
            }
            continue
    
    return results

def compute_cld_fixed(groups, significant_pairs):
    """
    Compute Compact Letter Display (CLD) for post-hoc test results.
    
    Groups that share a letter are NOT significantly different from each other.
    Groups with NO shared letters ARE significantly different.
    
    This implementation uses a greedy algorithm to minimize the number of letters needed.
    
    Args:
        groups: list of group names
        significant_pairs: list of tuples (group1, group2) that are significantly different
    
    Returns:
        dict mapping group name to CLD string (e.g., 'a', 'ab', 'b', 'bc', etc.)
    """
    if not groups:
        return {}
    
    # Convert groups to list if needed
    groups = list(groups)
    
    # Build set of significant pairs for fast lookup (normalized to sorted tuples)
    sig_set = set()
    for g1, g2 in significant_pairs:
        sig_set.add(tuple(sorted([g1, g2])))
    
    # Helper function to check if two groups are NOT significantly different
    def not_significantly_different(g1, g2):
        return tuple(sorted([g1, g2])) not in sig_set
    
    # Generate letter labels: a, b, c, ..., z, aa, ab, ...
    import string
    letters_base = string.ascii_lowercase
    
    def get_letter(idx):
        """Get letter at index idx, supporting unlimited letters."""
        if idx < len(letters_base):
            return letters_base[idx]
        # For indices beyond 'z', use combinations: aa, ab, ac, ...
        n_base = len(letters_base)
        result = ''
        n = idx
        while True:
            result = letters_base[n % n_base] + result
            n = n // n_base - 1
            if n < 0:
                break
        return result
    
    # Initialize: each group starts with empty set of letters
    group_letters = {g: set() for g in groups}
    
    # Strategy: For each letter, assign it to a maximal set of groups that are
    # pairwise NOT significantly different from each other
    letter_idx = 0
    unassigned_groups = set(groups)
    
    while unassigned_groups:
        current_letter = get_letter(letter_idx)
        
        # Find a maximal set of groups that can share this letter
        # Start with all unassigned groups and greedily build a clique
        candidates = list(unassigned_groups)
        
        if not candidates:
            break
        
        # Greedy approach: start with first candidate and add compatible groups
        current_group_set = [candidates[0]]
        
        for candidate in candidates[1:]:
            # Check if candidate is compatible with all groups in current_group_set
            compatible = True
            for existing_group in current_group_set:
                if not not_significantly_different(candidate, existing_group):
                    compatible = False
                    break
            
            if compatible:
                current_group_set.append(candidate)
        
        # Assign current letter to all groups in current_group_set
        for group in current_group_set:
            group_letters[group].add(current_letter)
            # Remove from unassigned if this is their first letter
            unassigned_groups.discard(group)
        
        letter_idx += 1
        
        # Safety check: prevent infinite loops
        if letter_idx > len(groups) * 10:
            # Assign unique letters to any remaining unassigned groups
            for group in unassigned_groups:
                group_letters[group].add(get_letter(letter_idx))
                letter_idx += 1
            break
    
    # Also need to ensure that groups that ARE NOT significantly different DO share at least one letter
    # The above algorithm handles unassigned groups, but we need to verify all pairs
    max_iterations = len(groups) * 5
    iteration = 0
    
    while iteration < max_iterations:
        iteration += 1
        needs_fix = False
        
        # Check all pairs of groups that should share a letter but don't
        for i, g1 in enumerate(groups):
            for g2 in groups[i+1:]:
                if not_significantly_different(g1, g2):
                    # These groups should share at least one letter
                    if not group_letters[g1].intersection(group_letters[g2]):
                        # They don't share any letters - we need to fix this
                        needs_fix = True
                        
                        # Find a letter that g1 has and check if g2 can have it
                        assigned = False
                        for letter in group_letters[g1]:
                            # Check if g2 can have this letter
                            can_assign = True
                            for other_group in groups:
                                if other_group == g2:
                                    continue
                                if letter in group_letters[other_group]:
                                    # Check if g2 and other_group are significantly different
                                    if not not_significantly_different(g2, other_group):
                                        can_assign = False
                                        break
                            
                            if can_assign:
                                group_letters[g2].add(letter)
                                assigned = True
                                break
                        
                        # If we couldn't assign any of g1's letters to g2, try g2's letters for g1
                        if not assigned:
                            for letter in group_letters[g2]:
                                can_assign = True
                                for other_group in groups:
                                    if other_group == g1:
                                        continue
                                    if letter in group_letters[other_group]:
                                        if not not_significantly_different(g1, other_group):
                                            can_assign = False
                                            break
                                
                                if can_assign:
                                    group_letters[g1].add(letter)
                                    assigned = True
                                    break
                        
                        # If still not assigned, create a new letter for both
                        if not assigned:
                            new_letter = get_letter(letter_idx)
                            letter_idx += 1
                            group_letters[g1].add(new_letter)
                            group_letters[g2].add(new_letter)
        
        if not needs_fix:
            break
    
    # Convert sets to sorted strings
    result = {}
    for group in groups:
        if group_letters[group]:
            result[group] = ''.join(sorted(group_letters[group]))
        else:
            # Fallback: assign a unique letter
            result[group] = get_letter(groups.index(group))
    
    return result

def run_mixed_anova(data, behavior_col='Behavior', group_col='Filter Set Display', value_col='f1'):
    """
    Run mixed-effects ANOVA across all behaviors.

    Uses OLS with behavior as a factor (fixed effect for now, could be random effect).
    
    Note: This is a simplified version. For true mixed-effects, consider using statsmodels MixedLM.
    """
    # Prepare data
    analysis_data = data[[behavior_col, group_col, value_col]].dropna().copy()
    
    if analysis_data.empty:
        return {'error': 'No data available for analysis'}
    
    # Run ANOVA using OLS (treating behavior as fixed effect)
    # Formula: f1 ~ C(Filter Set Display) + C(Behavior) + C(Filter Set Display):C(Behavior)
    formula = f'{value_col} ~ C("{group_col}") + C("{behavior_col}") + C("{group_col}"):C("{behavior_col}")'
    
    try:
        model = ols(formula, data=analysis_data).fit()
        anova_table = anova_lm(model, typ=2)
        
        return {
            'model': model,
            'anova_table': anova_table,
            'summary': model.summary()
        }
    except Exception as e:
        return {'error': str(e)}

def save_comprehensive_anova_results(anova_results, group_name, output_dir):
    """
    Save comprehensive ANOVA and Tukey post-hoc results to CSV, TXT, and JSON files.
    
    Includes both summary table and detailed pairwise comparisons.
    """
    import os
    
    if not anova_results:
        return
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Create comprehensive results table (summary)
    rows = []
    cld_by_behavior = {}  # Store CLD for later use in detailed tables
    
    for behavior, result in anova_results.items():
        if 'error' in result:
            continue
            
        behavior_display = BEHAVIOR_DISPLAY_NAMES.get(behavior, behavior)
        
        # ANOVA results
        f_stat = result['f_statistic']
        p_val = result['p_value']
        sig = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else 'ns'
        
        # Get all pairwise comparisons from Tukey
        pairwise_pvals = result.get('pairwise_pvalues', {})
        sig_pairs = result.get('significant_pairs', [])
        groups = result.get('groups', [])
        summary_stats = result.get('summary_stats', {})
        
        # Compute Compact Letter Display (CLD)
        posthoc = result.get('posthoc', {})
        if not posthoc.get('skipped', False) and groups:
            # Use fixed CLD implementation
            cld = compute_cld_fixed(groups, sig_pairs)
            cld_by_behavior[behavior] = cld
        else:
            cld_by_behavior[behavior] = {}
        
        # Format significant pairs
        # Check if Tukey was skipped (ANOVA not significant)
        if posthoc.get('skipped', False):
            sig_comp_str = "N/A (ANOVA not significant, post-hoc tests not performed)"
        elif sig_pairs:
            sig_comparisons = []
            for g1, g2 in sig_pairs:
                pair_key = tuple(sorted([g1, g2]))
                p = pairwise_pvals.get(pair_key, np.nan)
                if not np.isnan(p):
                    p_str = f"{p:.4f}" if p >= 0.0001 else "<0.0001"
                    sig_comparisons.append(f"{g1} vs {g2} (p={p_str})")
                else:
                    sig_comparisons.append(f"{g1} vs {g2}")
            sig_comp_str = "; ".join(sig_comparisons)
        else:
            sig_comp_str = "None"
        
        rows.append({
            'Behavior': behavior_display,
            'F-statistic': f"{f_stat:.3f}",
            'ANOVA p-value': f"{p_val:.4f}" if p_val >= 0.0001 else "<0.0001",
            'Significance': sig,
            'Significant Pairwise Comparisons (Tukey HSD)': sig_comp_str
        })
    
    if rows:
        df_table = pd.DataFrame(rows)
        
        # Save summary as CSV
        csv_path = os.path.join(output_dir, f'anova_summary_{group_name}.csv')
        df_table.to_csv(csv_path, index=False)
        print(f"  Saved ANOVA summary table to: {csv_path}")
        
        # Save summary as formatted text table
        txt_path = os.path.join(output_dir, f'anova_summary_{group_name}.txt')
        with open(txt_path, 'w') as f:
            f.write(f"ANOVA Summary - {group_name.capitalize()} Keypoint Sets\n")
            f.write("=" * 120 + "\n\n")
            f.write("Significance codes: *** p<0.001, ** p<0.01, * p<0.05, ns = not significant\n\n")
            f.write(df_table.to_string(index=False))
            f.write("\n\n")
            f.write("Note: Only significant pairwise comparisons (p < 0.05, Tukey HSD) are listed in summary.\n")
            f.write("Post-hoc tests are only performed when ANOVA is significant (p < 0.05).\n")
            f.write("See detailed pairwise comparisons table for all pairs (when ANOVA was significant).\n")
        print(f"  Saved summary formatted table to: {txt_path}")
        
        # Create a table with means and CLD (Compact Letter Display)
        cld_table_rows = []
        for behavior, result in anova_results.items():
            if 'error' in result:
                continue
            
            behavior_display = BEHAVIOR_DISPLAY_NAMES.get(behavior, behavior)
            summary_stats = result.get('summary_stats', {})
            cld = cld_by_behavior.get(behavior, {})
            
            # Create a row for each group
            for kp_set_name, stats in summary_stats.items():
                mean = stats.get('mean', np.nan)
                sem = stats.get('sem', np.nan)
                n = stats.get('n', 0)
                cld_letter = cld.get(kp_set_name, '')
                
                cld_table_rows.append({
                    'Behavior': behavior_display,
                    'Keypoint Set': kp_set_name,
                    'Mean': f"{mean:.4f}" if not np.isnan(mean) else "N/A",
                    'SEM': f"{sem:.4f}" if not np.isnan(sem) else "N/A",
                    'N': n,
                    'CLD': cld_letter
                })
        
        if cld_table_rows:
            df_cld = pd.DataFrame(cld_table_rows)
            
            # Sort by behavior order if available
            if BEHAVIOR_ORDER:
                behavior_to_idx = {BEHAVIOR_DISPLAY_NAMES.get(b, b): i for i, b in enumerate(BEHAVIOR_ORDER)}
                df_cld['_sort_key'] = df_cld['Behavior'].map(lambda x: behavior_to_idx.get(x, 999))
                df_cld = df_cld.sort_values(['_sort_key', 'Keypoint Set']).drop(columns=['_sort_key'])
            
            # Save CLD table as CSV
            cld_csv_path = os.path.join(output_dir, f'means_with_cld_{group_name}.csv')
            df_cld.to_csv(cld_csv_path, index=False)
            print(f"  Saved means with CLD to: {cld_csv_path}")
            
            # Save CLD table as formatted text
            cld_txt_path = os.path.join(output_dir, f'means_with_cld_{group_name}.txt')
            with open(cld_txt_path, 'w') as f:
                f.write(f"Mean F1 Scores with Compact Letter Display (CLD) - {group_name.capitalize()} Keypoint Sets\n")
                f.write("=" * 120 + "\n\n")
                f.write("Groups that share a letter are not significantly different (Tukey HSD, p >= 0.05).\n")
                f.write("Groups with no shared letters are significantly different (p < 0.05).\n")
                f.write("CLD is only shown for behaviors where ANOVA was significant.\n\n")
                f.write(df_cld.to_string(index=False))
                f.write("\n\n")
                f.write("Note: Mean ± SEM (standard error of the mean) are shown.\n")
            print(f"  Saved means with CLD formatted table to: {cld_txt_path}")
        
        # Create detailed pairwise comparisons table (ALL pairs, not just significant)
        pairwise_rows = []
        for behavior, result in anova_results.items():
            if 'error' in result:
                continue
                
            behavior_display = BEHAVIOR_DISPLAY_NAMES.get(behavior, behavior)
            groups = result.get('groups', [])
            pairwise_pvals = result.get('pairwise_pvalues', {})
            sig_pairs = result.get('significant_pairs', [])
            posthoc = result.get('posthoc', {})
            
            # Check if Tukey was skipped
            if posthoc.get('skipped', False):
                # Skip generating pairwise comparisons if Tukey wasn't run
                continue
            
            # Generate all pairwise comparisons
            for i, g1 in enumerate(groups):
                for g2 in groups[i+1:]:
                    pair_key = tuple(sorted([g1, g2]))
                    p_adj = pairwise_pvals.get(pair_key, np.nan)
                    is_sig = pair_key in [tuple(sorted([p1, p2])) for p1, p2 in sig_pairs]
                    
                    pairwise_rows.append({
                        'Behavior': behavior_display,
                        'Group 1': g1,
                        'Group 2': g2,
                        'Adjusted p-value (Tukey HSD)': f"{p_adj:.6f}" if not np.isnan(p_adj) else "N/A",
                        'Significant (p < 0.05)': 'Yes' if is_sig else 'No'
                    })
        
        if pairwise_rows:
            df_pairwise = pd.DataFrame(pairwise_rows)
            
            # Save detailed pairwise comparisons as CSV
            pairwise_csv_path = os.path.join(output_dir, f'tukey_pairwise_comparisons_{group_name}.csv')
            df_pairwise.to_csv(pairwise_csv_path, index=False)
            print(f"  Saved detailed Tukey pairwise comparisons to: {pairwise_csv_path}")
            
            # Save detailed pairwise comparisons as formatted text
            pairwise_txt_path = os.path.join(output_dir, f'tukey_pairwise_comparisons_{group_name}.txt')
            with open(pairwise_txt_path, 'w') as f:
                f.write(f"Tukey HSD Post-hoc Pairwise Comparisons - {group_name.capitalize()} Keypoint Sets\n")
                f.write("=" * 120 + "\n\n")
                f.write("All pairwise comparisons are shown below (only for behaviors where ANOVA was significant).\n")
                f.write("Significant comparisons (p < 0.05) are marked with 'Yes'.\n")
                f.write("Note: Post-hoc tests are only performed when ANOVA p-value < 0.05.\n\n")
                f.write(df_pairwise.to_string(index=False))
                f.write("\n\n")
                f.write("Note: p-values are adjusted for multiple comparisons using Tukey HSD method.\n")
            print(f"  Saved detailed pairwise comparisons formatted table to: {pairwise_txt_path}")
            
            # Create table with ONLY significant pairs
            sig_pairwise_rows = [row for row in pairwise_rows if row['Significant (p < 0.05)'] == 'Yes']
            
            if sig_pairwise_rows:
                df_sig_pairwise = pd.DataFrame(sig_pairwise_rows)
                
                # Sort by behavior order if available
                if BEHAVIOR_ORDER:
                    behavior_to_idx = {BEHAVIOR_DISPLAY_NAMES.get(b, b): i for i, b in enumerate(BEHAVIOR_ORDER)}
                    df_sig_pairwise['_sort_key'] = df_sig_pairwise['Behavior'].map(
                        lambda x: behavior_to_idx.get(x, 999)
                    )
                    df_sig_pairwise = df_sig_pairwise.sort_values('_sort_key').drop(columns=['_sort_key'])
                
                # Save significant pairwise comparisons as CSV
                sig_pairwise_csv_path = os.path.join(output_dir, f'tukey_significant_only_{group_name}.csv')
                df_sig_pairwise.to_csv(sig_pairwise_csv_path, index=False)
                print(f"  Saved significant Tukey pairs only to: {sig_pairwise_csv_path}")
                
                # Save significant pairwise comparisons as formatted text
                sig_pairwise_txt_path = os.path.join(output_dir, f'tukey_significant_only_{group_name}.txt')
                with open(sig_pairwise_txt_path, 'w') as f:
                    f.write(f"Tukey HSD Significant Pairwise Comparisons Only - {group_name.capitalize()} Keypoint Sets\n")
                    f.write("=" * 120 + "\n\n")
                    f.write("Only significantly different pairs (p < 0.05, Tukey HSD) are shown below.\n\n")
                    f.write(df_sig_pairwise.to_string(index=False))
                    f.write("\n\n")
                    f.write("Note: p-values are adjusted for multiple comparisons using Tukey HSD method.\n")
                    f.write("Only pairs with p < 0.05 are included in this table.\n")
                print(f"  Saved significant pairs formatted table to: {sig_pairwise_txt_path}")
                
                # Create publication-ready table (cleaner format for papers)
                pub_rows = []
                for _, row in df_sig_pairwise.iterrows():
                    # Format p-value for publication (use <0.001 for very small values)
                    p_val_str = row['Adjusted p-value (Tukey HSD)']
                    if p_val_str != "N/A":
                        try:
                            p_val = float(p_val_str)
                            if p_val < 0.001:
                                p_val_str = "<0.001"
                            elif p_val < 0.01:
                                p_val_str = f"{p_val:.3f}"
                            else:
                                p_val_str = f"{p_val:.3f}"
                        except (ValueError, TypeError):
                            pass
                    
                    pub_rows.append({
                        'Behavior': row['Behavior'],
                        'Comparison': f"{row['Group 1']} vs {row['Group 2']}",
                        'p-value': p_val_str
                    })
                
                df_pub = pd.DataFrame(pub_rows)
                pub_csv_path = os.path.join(output_dir, f'publication_table_{group_name}.csv')
                df_pub.to_csv(pub_csv_path, index=False)
                print(f"  Saved publication-ready table to: {pub_csv_path}")
                
                # Also save as LaTeX table format (pairwise comparisons)
                pub_latex_path = os.path.join(output_dir, f'publication_table_{group_name}.tex')
                with open(pub_latex_path, 'w') as f:
                    f.write("\\begin{table}[h]\n")
                    f.write("\\centering\n")
                    caption = f"\\caption{{Significant pairwise comparisons (Tukey HSD post-hoc test) for {group_name.capitalize()} keypoint sets.}}\n"
                    f.write(caption)
                    f.write(f"\\label{{tab:tukey_{group_name}}}\n")
                    f.write("\\begin{tabular}{lcc}\n")
                    f.write("\\toprule\n")
                    f.write("Behavior & Comparison & Adjusted p-value \\\\\n")
                    f.write("\\midrule\n")
                    for _, row in df_pub.iterrows():
                        behavior = row['Behavior'].replace('&', '\\&')
                        comparison = row['Comparison'].replace('&', '\\&')
                        p_val = row['p-value']
                        f.write(f"{behavior} & {comparison} & {p_val} \\\\\n")
                    f.write("\\bottomrule\n")
                    f.write("\\end{tabular}\n")
                    f.write("\\end{table}\n")
                print(f"  Saved LaTeX table to: {pub_latex_path}")
            else:
                print(f"  No significant pairwise comparisons found for {group_name} group")
        
        # Create LaTeX table with means and CLD (publication-ready)
        if cld_table_rows:
            cld_latex_path = os.path.join(output_dir, f'means_with_cld_{group_name}.tex')
            with open(cld_latex_path, 'w') as f:
                f.write("\\begin{table}[h]\n")
                f.write("\\centering\n")
                caption = f"\\caption{{Mean F1 scores with compact letter display (CLD) for {group_name.capitalize()} keypoint sets. Groups sharing a letter are not significantly different (Tukey HSD, $p \\geq 0.05$).}}\n"
                f.write(caption)
                f.write(f"\\label{{tab:means_cld_{group_name}}}\n")
                f.write("\\begin{tabular}{llccl}\n")
                f.write("\\toprule\n")
                f.write("Behavior & Keypoint Set & Mean & SEM & CLD \\\\\n")
                f.write("\\midrule\n")
                
                # Group by behavior for better formatting
                current_behavior = None
                for row in cld_table_rows:
                    behavior = row['Behavior'].replace('&', '\\&')
                    kp_set = row['Keypoint Set'].replace('&', '\\&')
                    mean = row['Mean']
                    sem = row['SEM']
                    cld_letter = row['CLD']
                    
                    # Add extra space between behaviors
                    if current_behavior is not None and current_behavior != behavior:
                        f.write("\\addlinespace\n")
                    
                    # Use $^{letter}$ for superscript CLD
                    if cld_letter:
                        cld_latex = f"$^{{{cld_letter}}}$"
                    else:
                        cld_latex = ""
                    
                    f.write(f"{behavior} & {kp_set} & {mean} & {sem} & {cld_latex} \\\\\n")
                    current_behavior = behavior
                
                f.write("\\bottomrule\n")
                f.write("\\end{tabular}\n")
                f.write("\\end{table}\n")
            print(f"  Saved LaTeX means+CLD table to: {cld_latex_path}")
    
    # Save as JSON
    json_path = os.path.join(output_dir, f'anova_results_{group_name}.json')
    save_anova_results(anova_results, json_path)
    print(f"  Saved comprehensive ANOVA results (JSON) to: {json_path}")


def save_comprehensive_friedman_results(friedman_results, group_name, output_dir):
    """
    Save comprehensive Friedman and Nemenyi post-hoc results to CSV, TXT, and JSON files.
    
    Similar to save_comprehensive_anova_results but for Friedman test.
    """
    import os
    
    if not friedman_results:
        return
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Create comprehensive results table (summary)
    rows = []
    cld_by_behavior = {}
    
    for behavior, result in friedman_results.items():
        if 'error' in result:
            continue
            
        behavior_display = BEHAVIOR_DISPLAY_NAMES.get(behavior, behavior)
        
        # Friedman test results
        chi2_stat = result['f_statistic']  # Stored as f_statistic but is actually chi-square statistic
        p_val = result['p_value']
        sig = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else 'ns'
        
        # Get all pairwise comparisons from post-hoc test
        pairwise_pvals = result.get('pairwise_pvalues', {})
        sig_pairs = result.get('significant_pairs', [])
        groups = result.get('groups', [])
        summary_stats = result.get('summary_stats', {})
        
        # Compute Compact Letter Display (CLD)
        posthoc = result.get('posthoc', {})
        if not posthoc.get('skipped', False) and groups:
            cld = compute_cld_fixed(groups, sig_pairs)
            cld_by_behavior[behavior] = cld
        else:
            cld_by_behavior[behavior] = {}
        
        # Format significant pairs
        if posthoc.get('skipped', False):
            sig_comp_str = "N/A (Friedman not significant, post-hoc tests not performed)"
        elif sig_pairs:
            sig_comparisons = []
            for g1, g2 in sig_pairs:
                pair_key = tuple(sorted([g1, g2]))
                p = pairwise_pvals.get(pair_key, np.nan)
                if not np.isnan(p):
                    p_str = f"{p:.4f}" if p >= 0.0001 else "<0.0001"
                    sig_comparisons.append(f"{g1} vs {g2} (p={p_str})")
                else:
                    sig_comparisons.append(f"{g1} vs {g2}")
            sig_comp_str = "; ".join(sig_comparisons)
        else:
            sig_comp_str = "None"
        
        rows.append({
            'Behavior': behavior_display,
            'Chi-square statistic': f"{chi2_stat:.3f}",
            'Friedman p-value': f"{p_val:.4f}" if p_val >= 0.0001 else "<0.0001",
            'Significance': sig,
            'N Replicates': result.get('n_replicates', 'N/A'),
            'Significant Pairwise Comparisons (Nemenyi)': sig_comp_str
        })
    
    if rows:
        df_table = pd.DataFrame(rows)
        
        # Save summary as CSV
        csv_path = os.path.join(output_dir, f'friedman_summary_{group_name}.csv')
        df_table.to_csv(csv_path, index=False)
        print(f"  Saved Friedman summary table to: {csv_path}")
        
        # Save summary as formatted text table
        txt_path = os.path.join(output_dir, f'friedman_summary_{group_name}.txt')
        with open(txt_path, 'w') as f:
            f.write(f"Friedman Test Summary - {group_name.capitalize()} Keypoint Sets\n")
            f.write("=" * 120 + "\n\n")
            f.write("Significance codes: *** p<0.001, ** p<0.01, * p<0.05, ns = not significant\n\n")
            f.write(df_table.to_string(index=False))
            f.write("\n\n")
            f.write("Note: Only significant pairwise comparisons (p < 0.05, Nemenyi test) are listed in summary.\n")
            f.write("Post-hoc tests are only performed when Friedman is significant (p < 0.05).\n")
            f.write("Note: Friedman test is appropriate for paired/repeated measures data (same replicates across keypoint sets).\n")
        print(f"  Saved summary formatted table to: {txt_path}")
        
        # Create a table with means and CLD
        cld_table_rows = []
        for behavior, result in friedman_results.items():
            if 'error' in result:
                continue
            
            behavior_display = BEHAVIOR_DISPLAY_NAMES.get(behavior, behavior)
            summary_stats = result.get('summary_stats', {})
            cld = cld_by_behavior.get(behavior, {})
            
            for kp_set_name, stats in summary_stats.items():
                mean = stats.get('mean', np.nan)
                sem = stats.get('sem', np.nan)
                n = stats.get('n', 0)
                cld_letter = cld.get(kp_set_name, '')
                
                cld_table_rows.append({
                    'Behavior': behavior_display,
                    'Keypoint Set': kp_set_name,
                    'Mean': f"{mean:.4f}" if not np.isnan(mean) else "N/A",
                    'SEM': f"{sem:.4f}" if not np.isnan(sem) else "N/A",
                    'N': n,
                    'CLD': cld_letter
                })
        
        if cld_table_rows:
            df_cld = pd.DataFrame(cld_table_rows)
            
            # Sort by behavior order if available
            if BEHAVIOR_ORDER:
                behavior_to_idx = {BEHAVIOR_DISPLAY_NAMES.get(b, b): i for i, b in enumerate(BEHAVIOR_ORDER)}
                df_cld['_sort_key'] = df_cld['Behavior'].map(lambda x: behavior_to_idx.get(x, 999))
                df_cld = df_cld.sort_values(['_sort_key', 'Keypoint Set']).drop(columns=['_sort_key'])
            
            # Save CLD table as CSV
            cld_csv_path = os.path.join(output_dir, f'means_with_cld_friedman_{group_name}.csv')
            df_cld.to_csv(cld_csv_path, index=False)
            print(f"  Saved means with CLD to: {cld_csv_path}")
            
            # Save CLD table as formatted text
            cld_txt_path = os.path.join(output_dir, f'means_with_cld_friedman_{group_name}.txt')
            with open(cld_txt_path, 'w') as f:
                f.write(f"Mean F1 Scores with Compact Letter Display (CLD) - {group_name.capitalize()} Keypoint Sets\n")
                f.write("=" * 120 + "\n\n")
                f.write("Groups that share a letter are not significantly different (Nemenyi test, p >= 0.05).\n")
                f.write("Groups with no shared letters are significantly different (p < 0.05).\n")
                f.write("CLD is only shown for behaviors where Friedman was significant.\n\n")
                f.write(df_cld.to_string(index=False))
                f.write("\n\n")
                f.write("Note: Mean ± SEM (standard error of the mean) are shown.\n")
            print(f"  Saved means with CLD formatted table to: {cld_txt_path}")
        
        # Create detailed pairwise comparisons table
        pairwise_rows = []
        for behavior, result in friedman_results.items():
            if 'error' in result:
                continue
                
            behavior_display = BEHAVIOR_DISPLAY_NAMES.get(behavior, behavior)
            groups = result.get('groups', [])
            pairwise_pvals = result.get('pairwise_pvalues', {})
            sig_pairs = result.get('significant_pairs', [])
            posthoc = result.get('posthoc', {})
            
            if posthoc.get('skipped', False):
                continue
            
            for i, g1 in enumerate(groups):
                for g2 in groups[i+1:]:
                    pair_key = tuple(sorted([g1, g2]))
                    p_adj = pairwise_pvals.get(pair_key, np.nan)
                    is_sig = pair_key in [tuple(sorted([p1, p2])) for p1, p2 in sig_pairs]
                    
                    pairwise_rows.append({
                        'Behavior': behavior_display,
                        'Group 1': g1,
                        'Group 2': g2,
                        'Adjusted p-value (Nemenyi)': f"{p_adj:.6f}" if not np.isnan(p_adj) else "N/A",
                        'Significant (p < 0.05)': 'Yes' if is_sig else 'No'
                    })
        
        if pairwise_rows:
            df_pairwise = pd.DataFrame(pairwise_rows)
            
            # Save detailed pairwise comparisons as CSV
            pairwise_csv_path = os.path.join(output_dir, f'nemenyi_pairwise_comparisons_{group_name}.csv')
            df_pairwise.to_csv(pairwise_csv_path, index=False)
            print(f"  Saved detailed Nemenyi pairwise comparisons to: {pairwise_csv_path}")
            
            # Save detailed pairwise comparisons as formatted text
            pairwise_txt_path = os.path.join(output_dir, f'nemenyi_pairwise_comparisons_{group_name}.txt')
            with open(pairwise_txt_path, 'w') as f:
                f.write(f"Nemenyi Test Pairwise Comparisons - {group_name.capitalize()} Keypoint Sets\n")
                f.write("=" * 120 + "\n\n")
                f.write("All pairwise comparisons are shown below (only for behaviors where Friedman was significant).\n")
                f.write("Significant comparisons (p < 0.05) are marked with 'Yes'.\n")
                f.write("Note: Post-hoc tests are only performed when Friedman p-value < 0.05.\n\n")
                f.write(df_pairwise.to_string(index=False))
                f.write("\n\n")
                f.write("Note: Nemenyi test is the standard post-hoc for Friedman test.\n")
            print(f"  Saved detailed pairwise comparisons formatted table to: {pairwise_txt_path}")
            
            # Create table with ONLY significant pairs
            sig_pairwise_rows = [row for row in pairwise_rows if row['Significant (p < 0.05)'] == 'Yes']
            
            if sig_pairwise_rows:
                df_sig_pairwise = pd.DataFrame(sig_pairwise_rows)
                
                # Sort by behavior order if available
                if BEHAVIOR_ORDER:
                    behavior_to_idx = {BEHAVIOR_DISPLAY_NAMES.get(b, b): i for i, b in enumerate(BEHAVIOR_ORDER)}
                    df_sig_pairwise['_sort_key'] = df_sig_pairwise['Behavior'].map(
                        lambda x: behavior_to_idx.get(x, 999)
                    )
                    df_sig_pairwise = df_sig_pairwise.sort_values('_sort_key').drop(columns=['_sort_key'])
                
                # Save significant pairwise comparisons as CSV
                sig_pairwise_csv_path = os.path.join(output_dir, f'nemenyi_significant_only_{group_name}.csv')
                df_sig_pairwise.to_csv(sig_pairwise_csv_path, index=False)
                print(f"  Saved significant Nemenyi pairs only to: {sig_pairwise_csv_path}")
                
                # Save significant pairwise comparisons as formatted text
                sig_pairwise_txt_path = os.path.join(output_dir, f'nemenyi_significant_only_{group_name}.txt')
                with open(sig_pairwise_txt_path, 'w') as f:
                    f.write(f"Nemenyi Test Significant Pairwise Comparisons Only - {group_name.capitalize()} Keypoint Sets\n")
                    f.write("=" * 120 + "\n\n")
                    f.write("Only significantly different pairs (p < 0.05, Nemenyi test) are shown below.\n\n")
                    f.write(df_sig_pairwise.to_string(index=False))
                    f.write("\n\n")
                    f.write("Note: Nemenyi test is the standard post-hoc for Friedman test.\n")
                    f.write("Only pairs with p < 0.05 are included in this table.\n")
                print(f"  Saved significant pairs formatted table to: {sig_pairwise_txt_path}")
                
                # Create publication-ready table (cleaner format for papers)
                pub_rows = []
                for _, row in df_sig_pairwise.iterrows():
                    # Format p-value for publication (use <0.001 for very small values)
                    p_val_str = row['Adjusted p-value (Nemenyi)']
                    if p_val_str != "N/A":
                        try:
                            p_val = float(p_val_str)
                            if p_val < 0.001:
                                p_val_str = "<0.001"
                            elif p_val < 0.01:
                                p_val_str = f"{p_val:.3f}"
                            else:
                                p_val_str = f"{p_val:.3f}"
                        except (ValueError, TypeError):
                            pass
                    
                    pub_rows.append({
                        'Behavior': row['Behavior'],
                        'Comparison': f"{row['Group 1']} vs {row['Group 2']}",
                        'p-value': p_val_str
                    })
                
                df_pub = pd.DataFrame(pub_rows)
                pub_csv_path = os.path.join(output_dir, f'publication_table_nemenyi_{group_name}.csv')
                df_pub.to_csv(pub_csv_path, index=False)
                print(f"  Saved publication-ready table to: {pub_csv_path}")
                
                # Also save as LaTeX table format (pairwise comparisons)
                pub_latex_path = os.path.join(output_dir, f'publication_table_nemenyi_{group_name}.tex')
                with open(pub_latex_path, 'w') as f:
                    f.write("\\begin{table}[h]\n")
                    f.write("\\centering\n")
                    caption = f"\\caption{{Significant pairwise comparisons (Nemenyi test post-hoc) for {group_name.capitalize()} keypoint sets.}}\n"
                    f.write(caption)
                    f.write(f"\\label{{tab:nemenyi_{group_name}}}\n")
                    f.write("\\begin{tabular}{lcc}\n")
                    f.write("\\toprule\n")
                    f.write("Behavior & Comparison & Adjusted p-value \\\\\n")
                    f.write("\\midrule\n")
                    for _, row in df_pub.iterrows():
                        behavior = row['Behavior'].replace('&', '\\&')
                        comparison = row['Comparison'].replace('&', '\\&')
                        p_val = row['p-value']
                        f.write(f"{behavior} & {comparison} & {p_val} \\\\\n")
                    f.write("\\bottomrule\n")
                    f.write("\\end{tabular}\n")
                    f.write("\\end{table}\n")
                print(f"  Saved LaTeX table to: {pub_latex_path}")
            else:
                print(f"  No significant pairwise comparisons found for {group_name} group")
    
    # Save as JSON (reuse the same function)
    json_path = os.path.join(output_dir, f'friedman_results_{group_name}.json')
    save_anova_results(friedman_results, json_path)
    print(f"  Saved comprehensive Friedman results (JSON) to: {json_path}")


def print_results(results, analysis_type='oneway_per_behavior'):
    """Print ANOVA or Friedman test results in a readable format."""
    if analysis_type == 'friedman_per_behavior':
        print("=" * 80)
        print(f"FRIEDMAN TEST RESULTS - {analysis_type.upper().replace('_', ' ')}")
        print("=" * 80)
        print()
        
        for behavior, result in results.items():
            if 'error' in result:
                print(f"\n{BEHAVIOR_DISPLAY_NAMES.get(behavior, behavior)}:")
                print(f"  ERROR: {result['error']}")
                continue
            
            print(f"\n{BEHAVIOR_DISPLAY_NAMES.get(behavior, behavior)}:")
            print(f"  Chi-square statistic: {result['f_statistic']:.4f}")
            print(f"  p-value: {result['p_value']:.6f}")
            print(f"  Statistically Significant: {'YES' if result['significant'] else 'NO'} (alpha = 0.05)")
            print(f"  Number of groups: {result['n_groups']}")
            print(f"  Number of replicates: {result.get('n_replicates', 'N/A')}")
            print(f"  Groups: {', '.join(result['groups'])}")
            
            print("\n  Summary Statistics:")
            for group, stats_dict in result['summary_stats'].items():
                print(f"    {group}:")
                print(f"      n = {stats_dict['n']}")
                print(f"      mean = {stats_dict['mean']:.4f}")
                print(f"      std = {stats_dict['std']:.4f}")
                print(f"      sem = {stats_dict['sem']:.4f}")
            
            if result['posthoc']:
                print("\n  Post-hoc Tests (Nemenyi):")
                if 'error' in result['posthoc']:
                    print(f"    ERROR: {result['posthoc']['error']}")
                else:
                    print(f"    {result['posthoc']['summary']}")
            
            print("-" * 80)
    
    else:
        print("=" * 80)
        print(f"ANOVA RESULTS - {analysis_type.upper().replace('_', ' ')}")
        print("=" * 80)
        print()
        
        if analysis_type == 'oneway_per_behavior':
            for behavior, result in results.items():
                if 'error' in result:
                    print(f"\n{BEHAVIOR_DISPLAY_NAMES.get(behavior, behavior)}:")
                    print(f"  ERROR: {result['error']}")
                    continue
                
                print(f"\n{BEHAVIOR_DISPLAY_NAMES.get(behavior, behavior)}:")
                print(f"  F-statistic: {result['f_statistic']:.4f}")
                print(f"  p-value: {result['p_value']:.6f}")
                print(f"  Statistically Significant: {'YES' if result['significant'] else 'NO'} (alpha = 0.05)")
                print(f"  Number of groups: {result['n_groups']}")
                print(f"  Groups: {', '.join(result['groups'])}")
                
                print("\n  Summary Statistics:")
                for group, stats_dict in result['summary_stats'].items():
                    print(f"    {group}:")
                    print(f"      n = {stats_dict['n']}")
                    print(f"      mean = {stats_dict['mean']:.4f}")
                    print(f"      std = {stats_dict['std']:.4f}")
                    print(f"      sem = {stats_dict['sem']:.4f}")
                
                if result['posthoc']:
                    print("\n  Post-hoc Tests (Tukey HSD):")
                    if 'error' in result['posthoc']:
                        print(f"    ERROR: {result['posthoc']['error']}")
                    else:
                        print(f"    {result['posthoc']['summary']}")
                
                print("-" * 80)
        
        elif analysis_type == 'mixed':
            if 'error' in results:
                print(f"ERROR: {results['error']}")
            else:
                print("\nANOVA Table:")
                print(results['anova_table'])
                print("\nModel Summary:")
                print(results['summary'])

def run_analysis_for_group(filter_sets, group_name, run_mixed=False, compare_with_without_2kp=False, include_seg=False, run_friedman=False):
    """
    Run ANOVA analysis for a specific group of keypoint sets.
    
    Args:
        filter_sets: List of filter set names to analyze
        group_name: Name of the group (e.g., 'named' or 'other')
        run_mixed: Whether to run mixed ANOVA across all behaviors
        compare_with_without_2kp: For 'other' group, run separate analyses with and without 2-kp
        include_seg: Whether to include segmentation in the analysis
        run_friedman: Whether to run Friedman test with Nemenyi post-hoc (assumes paired data)
    """
    # For "other" group, optionally run with and without 2-kp
    if group_name == 'other' and compare_with_without_2kp and 'nose_butt' in filter_sets:
        # Run analysis WITH 2-kp
        print("\n" + "=" * 80)
        print(f"ANALYZING: {group_name.upper()} KEYPOINT SETS - WITH 2-KP")
        print("=" * 80)
        results_with = _run_single_anova_analysis(filter_sets, group_name, run_mixed, 
                                                   exclude_2kp=False, suffix='with_2kp', 
                                                   include_seg=include_seg, run_friedman=run_friedman)
        
        # Run analysis WITHOUT 2-kp
        print("\n" + "=" * 80)
        print(f"ANALYZING: {group_name.upper()} KEYPOINT SETS - WITHOUT 2-KP")
        print("=" * 80)
        results_without = _run_single_anova_analysis(filter_sets, group_name, run_mixed,
                                                     exclude_2kp=True, suffix='without_2kp',
                                                     include_seg=include_seg, run_friedman=run_friedman)
        
        return {'with_2kp': results_with, 'without_2kp': results_without}
    else:
        # Standard analysis (exclude segmentation by default, but include 2-kp if present)
        return _run_single_anova_analysis(filter_sets, group_name, run_mixed, 
                                         exclude_2kp=False, suffix='', include_seg=include_seg, run_friedman=run_friedman)


def _run_single_anova_analysis(filter_sets, group_name, run_mixed, exclude_2kp=False, suffix='', include_seg=False, run_friedman=False):
    """
    Run a single ANOVA analysis with specified filter sets.
    
    Args:
        filter_sets: List of filter set names to analyze
        group_name: Name of the group
        run_mixed: Whether to run mixed ANOVA
        exclude_2kp: If True, exclude nose_butt (2-kp set)
        suffix: Suffix for output file names
        include_seg: If True, include segmentation in the analysis
        run_friedman: If True, also run Friedman test with Nemenyi post-hoc (assumes paired data)
    """
    print("Loading data...")
    
    # Optionally exclude segmentation (default behavior)
    if include_seg:
        filter_sets_filtered = filter_sets.copy()
        seg_label = " (including segmentation)"
    else:
        filter_sets_filtered = [fs for fs in filter_sets if fs != 'segmentation']
        seg_label = ""
    
    # Optionally exclude 2-kp
    if exclude_2kp:
        filter_sets_filtered = [fs for fs in filter_sets_filtered if fs != 'nose_butt']
        condition_label = f" (excluding 2-kp){seg_label}"
    else:
        condition_label = f" (including 2-kp){seg_label}" if 'nose_butt' in filter_sets_filtered else seg_label
    
    # Load raw data
    raw_data = load_raw_data(DATA_FOLDER, filter_sets_filtered, WINDOW_SET, METRIC)
    
    # Add display names
    raw_data['Filter Set Display'] = raw_data['filter_set'].map(FILTER_SET_DISPLAY_NAMES)
    raw_data['Behavior Display'] = raw_data['Behavior'].map(BEHAVIOR_DISPLAY_NAMES)
    
    # Remove rows with missing F1 values
    raw_data = raw_data.dropna(subset=[METRIC])
    
    print(f"Loaded {len(raw_data)} rows of data{condition_label}")
    print(f"Behaviors: {raw_data['Behavior'].nunique()}")
    print(f"Filter sets: {raw_data['filter_set'].nunique()}")
    print()
    
    # Run one-way ANOVA per behavior (recommended approach)
    print("Running one-way ANOVA per behavior...")
    print("(This tests if keypoint subsets differ significantly within each behavior)")
    print()
    
    oneway_results = run_oneway_anova_per_behavior(
        raw_data,
        behavior_col='Behavior',
        group_col='Filter Set Display',
        value_col=METRIC
    )
    
    print_results(oneway_results, 'oneway_per_behavior')
    
    # Optional: Run Friedman test (assumes paired/repeated measures data)
    friedman_results = None
    if run_friedman:
        print("\n\n" + "=" * 80)
        print("FRIEDMAN TEST: Friedman test with Nemenyi post-hoc")
        print("=" * 80)
        print("(Assumes paired/repeated measures: same replicates across keypoint sets)")
        print()
        
        friedman_results = run_friedman_per_behavior(
            raw_data,
            behavior_col='Behavior',
            group_col='Filter Set Display',
            value_col=METRIC
        )
        
        print_results(friedman_results, 'friedman_per_behavior')
        
        # Summary for Friedman tests
        print("\n\n" + "=" * 80)
        print(f"SUMMARY (FRIEDMAN) - {group_name.upper()} KEYPOINT SETS{condition_label}")
        print("=" * 80)
        
        significant_behaviors_friedman = [b for b, r in friedman_results.items() 
                                         if 'error' not in r and r.get('significant', False)]
        
        if significant_behaviors_friedman:
            print(f"\nBehaviors with statistically significant differences (Friedman, p < 0.05): {len(significant_behaviors_friedman)}")
            for b in significant_behaviors_friedman:
                print(f"  - {BEHAVIOR_DISPLAY_NAMES.get(b, b)}")
        else:
            print("\nNo behaviors showed statistically significant differences (Friedman, p < 0.05)")
    
    # Optional: Run mixed ANOVA across all behaviors
    if run_mixed:
        print("\n\n" + "=" * 80)
        print("OPTIONAL: Mixed ANOVA across all behaviors")
        print("=" * 80)
        print("(This tests if keypoint subsets differ across all behaviors combined)")
        print()
        
        mixed_results = run_mixed_anova(
            raw_data,
            behavior_col='Behavior',
            group_col='Filter Set Display',
            value_col=METRIC
        )
        
        print_results(mixed_results, 'mixed')
    
    # Summary
    print("\n\n" + "=" * 80)
    summary_title = f"SUMMARY - {group_name.upper()} KEYPOINT SETS{condition_label}"
    print(summary_title)
    print("=" * 80)
    
    significant_behaviors = [b for b, r in oneway_results.items() 
                           if 'error' not in r and r.get('significant', False)]
    
    if significant_behaviors:
        print(f"\nBehaviors with statistically significant differences (p < 0.05): {len(significant_behaviors)}")
        for b in significant_behaviors:
            print(f"  - {BEHAVIOR_DISPLAY_NAMES.get(b, b)}")
    else:
        print("\nNo behaviors showed statistically significant differences (p < 0.05)")
    
    # Return both ANOVA and Friedman results if Friedman was run
    if run_friedman and friedman_results is not None:
        return {'anova': oneway_results, 'friedman': friedman_results}
    else:
        return oneway_results

def main():
    """Main function to run the analysis."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run ANOVA analysis for F1 values by keypoint subset')
    parser.add_argument('--group', choices=['named', 'other', 'both'], default='both',
                       help='Which keypoint set group to analyze (default: both)')
    parser.add_argument('--mixed', action='store_true',
                       help='Also run mixed ANOVA across all behaviors')
    parser.add_argument('--save-results', type=str, default=None,
                       help='Path to save ANOVA results as JSON (for use in plotting)')
    parser.add_argument('--output-dir', type=str, default=None,
                       help='Directory to save comprehensive ANOVA results (CSV, TXT, JSON). If not specified, results are only printed.')
    parser.add_argument('--compare-2kp', action='store_true',
                       help='For "other" group, run separate analyses with and without 2-kp set')
    parser.add_argument('--include-seg', action='store_true',
                       help='Include segmentation in the analysis (by default, segmentation is excluded)')
    parser.add_argument('--friedman', action='store_true',
                       help='Also run Friedman test with Nemenyi post-hoc (assumes paired/repeated measures data)')
    
    args = parser.parse_args()
    
    print("=" * 80)
    if args.friedman:
        print("F1 VALUES STATISTICAL ANALYSIS (ANOVA + FRIEDMAN)")
    else:
        print("F1 VALUES ANOVA ANALYSIS")
    print("=" * 80)
    print()
    
    results = {}
    
    # Run analysis for requested group(s)
    if args.group in ['named', 'both']:
        results['named'] = run_analysis_for_group(
            NAMED_KEYPOINT_SETS,
            'named',
            run_mixed=args.mixed,
            include_seg=args.include_seg,
            run_friedman=args.friedman
        )
    
    if args.group in ['other', 'both']:
        results['other'] = run_analysis_for_group(
            OTHER_KEYPOINT_SETS,
            'other',
            run_mixed=args.mixed,
            compare_with_without_2kp=args.compare_2kp,
            include_seg=args.include_seg,
            run_friedman=args.friedman
        )
    
    # Save comprehensive results if output directory is specified
    if args.output_dir:
        print("\n" + "=" * 80)
        print("SAVING COMPREHENSIVE RESULTS")
        print("=" * 80)
        for group_name, group_results in results.items():
            if not group_results:
                continue
            
            def save_group_results(gr, suffix=''):
                """Helper function to save results for a group."""
                if isinstance(gr, dict):
                    # Check if it's anova/friedman structure
                    if 'anova' in gr and 'friedman' in gr:
                        # Save ANOVA results
                        print(f"\nSaving ANOVA results for {group_name} keypoint sets{suffix}...")
                        save_comprehensive_anova_results(gr['anova'], f"{group_name}{suffix}", args.output_dir)
                        # Save Friedman results
                        print(f"\nSaving Friedman results for {group_name} keypoint sets{suffix}...")
                        save_comprehensive_friedman_results(gr['friedman'], f"{group_name}{suffix}", args.output_dir)
                    # Check if it's with_2kp/without_2kp structure
                    elif 'with_2kp' in gr:
                        save_group_results(gr['with_2kp'], '_with_2kp')
                        save_group_results(gr['without_2kp'], '_without_2kp')
                    else:
                        # Regular results dict
                        print(f"\nSaving results for {group_name} keypoint sets{suffix}...")
                        save_comprehensive_anova_results(gr, f"{group_name}{suffix}", args.output_dir)
                else:
                    # Regular results (not a dict with special structure)
                    print(f"\nSaving results for {group_name} keypoint sets{suffix}...")
                    save_comprehensive_anova_results(gr, f"{group_name}{suffix}", args.output_dir)
            
            save_group_results(group_results)
    
    # Save results as JSON if requested (legacy option)
    if args.save_results:
        try:
            from anova_plotting_utils import save_anova_results
            
            # Save each group's results
            for group_name, group_results in results.items():
                if not group_results:
                    continue
                    
                # Handle case where results is a dict with 'with_2kp' and 'without_2kp' keys
                if isinstance(group_results, dict) and 'with_2kp' in group_results:
                    output_path_with = args.save_results.replace('.json', f'_{group_name}_with_2kp.json')
                    save_anova_results(group_results['with_2kp'], output_path_with)
                    print(f"  Saved JSON results (with 2-kp) to: {output_path_with}")
                    
                    output_path_without = args.save_results.replace('.json', f'_{group_name}_without_2kp.json')
                    save_anova_results(group_results['without_2kp'], output_path_without)
                    print(f"  Saved JSON results (without 2-kp) to: {output_path_without}")
                else:
                    output_path = args.save_results.replace('.json', f'_{group_name}.json')
                    save_anova_results(group_results, output_path)
                    print(f"  Saved JSON results to: {output_path}")
        except ImportError:
            print("\nWarning: Could not import anova_plotting_utils. Results not saved.")
        except Exception as e:
            print(f"\nWarning: Error saving results: {e}")
    
    # Overall summary if both groups were analyzed
    if args.group == 'both' and len(results) == 2:
        print("\n\n" + "=" * 80)
        print("OVERALL COMPARISON")
        print("=" * 80)
        print("\nComparison between Named and Other keypoint sets:")
        print("(Run separate analyses above for detailed results)")
        print()
        print("Note: ANOVA assumptions (normality, homogeneity of variance) should be checked.")
        if args.friedman:
            print("Friedman test (with Nemenyi post-hoc) has been run as an alternative for paired/repeated measures data.")
        else:
            print("If data is paired/repeated measures, consider Friedman test (use --friedman flag).")
    
    print("\n" + "=" * 80)
    print("INTERPRETATION GUIDE:")
    print("=" * 80)
    print("• Statistical significance (p < 0.05): Means are different beyond chance")
    print()
    if args.friedman:
        print("• Parametric tests (ANOVA + Tukey HSD): Use when assumptions are met and data is independent")
        print("• Friedman test (with Nemenyi post-hoc): Use for paired/repeated measures data")
        print("  (same replicates evaluated with different keypoint sets)")
        print()
    print("• Post-hoc tests (Tukey HSD or Nemenyi) identify which specific pairs differ significantly")
    print("  after correcting for multiple comparisons")

if __name__ == '__main__':
    main()