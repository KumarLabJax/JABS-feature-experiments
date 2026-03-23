"""
Utilities for adding significance bracket annotations to plotnine plots.
Enhanced with all pairwise comparisons and compact letter display.
"""

import json
import os
from typing import Dict, List, Optional, Tuple, Set

import numpy as np
import pandas as pd
import plotnine as p9


def save_anova_results(results: Dict, output_path: str):
    """
    Save comprehensive ANOVA or Kruskal-Wallis results to a JSON file.
    Includes test statistics, summary stats, assumptions (for ANOVA), and ALL pairwise comparisons.
    Automatically detects whether results are from ANOVA (f_statistic) or Kruskal-Wallis (h_statistic).
    """
    json_results = {}
    for behavior, result in results.items():
        if 'error' in result:
            json_results[behavior] = {'error': result['error']}
            continue
        
        # Detect test type: ANOVA has f_statistic and assumptions, Iman-Davenport has f_statistic but no assumptions
        # Check for assumptions field (ANOVA has it, Iman-Davenport doesn't)
        has_assumptions = 'assumptions' in result and result.get('assumptions') is not None
        is_anova = 'f_statistic' in result and has_assumptions
        is_iman_davenport = 'f_statistic' in result and not has_assumptions
        
        # Convert pairwise_pvalues dict (tuples as keys) to list of dicts
        pairwise_list = []
        pairwise_pvalues = result.get('pairwise_pvalues', {})
        for (g1, g2), p_val in pairwise_pvalues.items():
            pairwise_list.append({
                'group1': str(g1),
                'group2': str(g2),
                'adjusted_p_value': float(p_val) if not (isinstance(p_val, float) and (p_val != p_val)) else None  # Handle NaN
            })
        
        # Convert summary stats
        summary_stats = {}
        if 'summary_stats' in result:
            for group, stats in result['summary_stats'].items():
                stat_dict = {
                    'n': int(stats['n']),
                    'mean': float(stats.get('mean', np.nan)) if 'mean' in stats else None,
                    'std': float(stats.get('std', np.nan)) if 'std' in stats else None,
                    'sem': float(stats.get('sem', np.nan)) if 'sem' in stats else None
                }
                # Add non-parametric stats if available
                if 'median' in stats:
                    stat_dict['median'] = float(stats['median'])
                if 'q25' in stats:
                    stat_dict['q25'] = float(stats['q25'])
                if 'q75' in stats:
                    stat_dict['q75'] = float(stats['q75'])
                if 'iqr' in stats:
                    stat_dict['iqr'] = float(stats['iqr'])
                summary_stats[str(group)] = stat_dict
        
        # Build base result structure
        base_result = {
            'p_value': float(result['p_value']),
            'significant': bool(result['significant']),
            'n_groups': int(result.get('n_groups', 0)),
            'groups': [str(g) for g in result.get('groups', [])],
            'summary_stats': summary_stats,
            'significant_pairs': [[str(g1), str(g2)] for g1, g2 in result.get('significant_pairs', [])],
            'all_pairwise_comparisons': pairwise_list
        }
        
        # Add test-specific statistics
        if is_anova:
            base_result['test_type'] = 'anova'
            base_result['f_statistic'] = float(result['f_statistic'])
            # Add assumptions for ANOVA
            base_result['assumptions'] = {
                'normality': {
                    str(g): {
                        'test': v.get('test', 'unknown'),
                        'p_value': float(v.get('p', v.get('statistic', np.nan))) if 'p' in v or 'statistic' in v else None
                    } for g, v in result.get('assumptions', {}).get('normality', {}).items()
                },
                'homogeneity': {
                    'test': result.get('assumptions', {}).get('homogeneity', {}).get('test', 'unknown'),
                    'p_value': float(result.get('assumptions', {}).get('homogeneity', {}).get('p', np.nan))
                    if 'p' in result.get('assumptions', {}).get('homogeneity', {}) else None
                }
            }
        elif is_iman_davenport:
            base_result['test_type'] = 'iman_davenport'
            base_result['f_statistic'] = float(result['f_statistic'])
            # Iman-Davenport doesn't have assumptions (non-parametric)
            base_result['assumptions'] = None
        
        json_results[behavior] = base_result
    
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(json_results, f, indent=2)


def load_anova_results(input_path: str) -> Dict:
    """Load ANOVA results from JSON file."""
    with open(input_path, 'r') as f:
        return json.load(f)


def generate_compact_letter_display(groups: List[str], significant_pairs: List[Tuple[str, str]]) -> Dict[str, str]:
    """
    Generate compact letter display (CLD) from pairwise comparison results.
    Groups that share a letter are NOT significantly different.
    """
    sig_set = set()
    for g1, g2 in significant_pairs:
        sig_set.add(tuple(sorted([g1, g2])))
    
    non_sig_pairs = []
    for i, g1 in enumerate(groups):
        for g2 in groups[i+1:]:
            pair = tuple(sorted([g1, g2]))
            if pair not in sig_set:
                non_sig_pairs.append(pair)
    
    group_letters = {g: set() for g in groups}
    letter_idx = 0
    letters = 'abcdefghijklmnopqrstuvwxyz'
    
    non_sig_graph = {g: set() for g in groups}
    for g1, g2 in non_sig_pairs:
        non_sig_graph[g1].add(g2)
        non_sig_graph[g2].add(g1)
    
    while letter_idx < len(letters):
        current_letter = letters[letter_idx]
        assigned_this_round = set()
        
        for group in groups:
            can_assign = True
            for other_group in groups:
                if other_group == group:
                    continue
                pair = tuple(sorted([group, other_group]))
                if current_letter in group_letters[other_group] and pair in sig_set:
                    can_assign = False
                    break
            
            if can_assign:
                group_letters[group].add(current_letter)
                assigned_this_round.add(group)
        
        if all(len(group_letters[g]) > 0 for g in groups):
            break
        
        letter_idx += 1
    
    result = {}
    for group in groups:
        if group_letters[group]:
            result[group] = ''.join(sorted(group_letters[group]))
        else:
            result[group] = letters[groups.index(group) % len(letters)]
    
    return result


def add_compact_letter_display(
    plot: p9.ggplot,
    anova_results: Dict,
    plot_data: pd.DataFrame,
    behavior_col: str = 'Behavior',
    x_col: str = 'Filter Set Display',
    y_col: str = 'Value',
    text_color: str = '#000000',
    font_size: int = 11,
    y_offset: float = 0.05
) -> p9.ggplot:
    """Add compact letter display annotations to plot."""
    if 'BehaviorSorted' in plot_data.columns:
        behavior_mapping = {}
        for bs in plot_data['BehaviorSorted'].unique():
            if '_' in str(bs):
                parts = str(bs).split('_', 1)
                if len(parts) == 2 and parts[0].isdigit():
                    behavior_mapping[bs] = parts[1]
                else:
                    behavior_mapping[bs] = bs
            else:
                behavior_mapping[bs] = bs
        behaviors = plot_data['BehaviorSorted'].unique()
        facet_col = 'BehaviorSorted'
    else:
        behaviors = plot_data[behavior_col].unique()
        behavior_mapping = {b: b for b in behaviors}
        facet_col = behavior_col
    
    all_annotations = []
    
    for behavior_key in behaviors:
        actual_behavior = behavior_mapping.get(behavior_key, behavior_key)
        
        if actual_behavior not in anova_results:
            continue
        
        result = anova_results[actual_behavior]
        sig_pairs = result.get('significant_pairs', [])
        
        if facet_col == 'BehaviorSorted':
            bdata = plot_data[plot_data['BehaviorSorted'] == behavior_key]
        else:
            bdata = plot_data[plot_data[behavior_col] == behavior_key]
        
        if bdata.empty:
            continue
        
        groups = list(bdata[x_col].unique())
        cld = generate_compact_letter_display(groups, sig_pairs)
        
        for group in groups:
            group_data = bdata[bdata[x_col] == group]
            if 'ymax' in group_data.columns:
                max_y = group_data['ymax'].max()
            else:
                max_y = group_data[y_col].max()
            
            all_annotations.append({
                facet_col: behavior_key,
                'x': group,
                'y': max_y + y_offset,
                'label': cld[group]
            })
    
    if not all_annotations:
        return plot
    
    annotation_df = pd.DataFrame(all_annotations)
    
    plot = plot + p9.geom_text(
        data=annotation_df,
        mapping=p9.aes(x='x', y='y', label='label'),
        inherit_aes=False,
        color=text_color,
        size=font_size,
        ha='center',
        va='bottom',
        fontweight='bold'
    )
    
    return plot


def add_all_pairwise_significance(
    plot: p9.ggplot,
    anova_results: Dict,
    plot_data: pd.DataFrame,
    behavior_col: str = 'Behavior',
    x_col: str = 'Filter Set Display',
    y_col: str = 'Value',
    bracket_color: str = '#000000',
    line_width: float = 0.4,
    font_size: int = 12,
    tip_length: float = 0.015,
    step_increase: float = 0.055,
    base_height: float = 0.05,
    max_brackets_per_behavior: int = 10
) -> p9.ggplot:
    """
    Add significance brackets for ALL pairwise Tukey comparisons.
    This shows brackets between all significantly different groups.
    """
    if 'BehaviorSorted' in plot_data.columns:
        behavior_mapping = {}
        for bs in plot_data['BehaviorSorted'].unique():
            if '_' in str(bs):
                parts = str(bs).split('_', 1)
                if len(parts) == 2 and parts[0].isdigit():
                    behavior_mapping[bs] = parts[1]
                else:
                    behavior_mapping[bs] = bs
            else:
                behavior_mapping[bs] = bs
        behaviors = plot_data['BehaviorSorted'].unique()
        facet_col = 'BehaviorSorted'
    else:
        behaviors = plot_data[behavior_col].unique()
        behavior_mapping = {b: b for b in behaviors}
        facet_col = behavior_col
    
    all_brackets = []
    
    for behavior_key in behaviors:
        actual_behavior = behavior_mapping.get(behavior_key, behavior_key)
        
        if actual_behavior not in anova_results:
            continue
        
        result = anova_results[actual_behavior]
        sig_pairs = result.get('significant_pairs', [])
        
        if not sig_pairs:
            continue
        
        if facet_col == 'BehaviorSorted':
            bdata = plot_data[plot_data['BehaviorSorted'] == behavior_key]
        else:
            bdata = plot_data[plot_data[behavior_col] == behavior_key]
        
        if bdata.empty:
            continue
        
        groups = list(bdata[x_col].unique())
        group_pos = {g: i for i, g in enumerate(groups)}
        
        valid_pairs = [(g1, g2) for g1, g2 in sig_pairs 
                       if g1 in group_pos and g2 in group_pos]
        
        if not valid_pairs:
            continue
        
        if len(valid_pairs) > max_brackets_per_behavior:
            valid_pairs.sort(key=lambda p: abs(group_pos[p[0]] - group_pos[p[1]]))
            valid_pairs = valid_pairs[:max_brackets_per_behavior]
        
        valid_pairs.sort(key=lambda p: abs(group_pos[p[0]] - group_pos[p[1]]))
        
        if 'ymax' in bdata.columns:
            max_y = bdata['ymax'].max()
        else:
            max_y = bdata[y_col].max()
        
        level_occupation = {}
        
        for g1, g2 in valid_pairs:
            if group_pos[g1] > group_pos[g2]:
                g1, g2 = g2, g1
            
            pos1 = group_pos[g1]
            pos2 = group_pos[g2]
            span = range(pos1, pos2 + 1)
            
            level = 0
            while level in level_occupation:
                if any(pos in level_occupation[level] for pos in span):
                    level += 1
                else:
                    break
            
            if level not in level_occupation:
                level_occupation[level] = set()
            level_occupation[level].update(span)
            
            y_top = max_y + base_height + (level * step_increase)
            y_bottom = y_top - tip_length
            
            all_brackets.append({
                facet_col: behavior_key,
                'x1': g1,
                'x2': g2,
                'pos1': pos1,
                'pos2': pos2,
                'y_top': y_top,
                'y_bottom': y_bottom,
                'y_text': y_top + 0.01,
            })
    
    if not all_brackets:
        return plot
    
    bracket_df = pd.DataFrame(all_brackets)
    
    plot = plot + p9.geom_segment(
        data=bracket_df,
        mapping=p9.aes(x='x1', xend='x1', y='y_bottom', yend='y_top'),
        inherit_aes=False,
        color=bracket_color,
        size=line_width
    )
    
    plot = plot + p9.geom_segment(
        data=bracket_df,
        mapping=p9.aes(x='x2', xend='x2', y='y_bottom', yend='y_top'),
        inherit_aes=False,
        color=bracket_color,
        size=line_width
    )
    
    plot = plot + p9.geom_segment(
        data=bracket_df,
        mapping=p9.aes(x='x1', xend='x2', y='y_top', yend='y_top'),
        inherit_aes=False,
        color=bracket_color,
        size=line_width
    )
    
    for _, row in bracket_df.iterrows():
        nudge = (row['pos2'] - row['pos1']) / 2.0
        single = pd.DataFrame([{
            facet_col: row[facet_col],
            'x': row['x1'],
            'y': row['y_text'],
            'label': '*'
        }])
        plot = plot + p9.geom_text(
            data=single,
            mapping=p9.aes(x='x', y='y', label='label'),
            inherit_aes=False,
            color=bracket_color,
            size=font_size,
            ha='center',
            va='bottom',
            nudge_x=nudge
        )
    
    return plot


def add_significance_to_plot(
    plot: p9.ggplot,
    anova_results: Dict,
    plot_data: pd.DataFrame,
    behavior_col: str = 'Behavior',
    x_col: str = 'Filter Set Display',
    y_col: str = 'Value',
    reference_group: str = 'All Keypoints',
    bracket_color: str = '#000000',
    line_width: float = 0.4,
    font_size: int = 12,
    tip_length: float = 0.02,
    step_increase: float = 0.08,
    base_height: float = 0.06
) -> p9.ggplot:
    """
    Add significance brackets comparing groups to a reference.
    NOTE: This only shows comparisons to reference group.
    Use add_all_pairwise_significance() to show all Tukey pairs.
    """
    if 'BehaviorSorted' in plot_data.columns:
        behavior_mapping = {}
        for bs in plot_data['BehaviorSorted'].unique():
            if '_' in str(bs):
                parts = str(bs).split('_', 1)
                if len(parts) == 2 and parts[0].isdigit():
                    behavior_mapping[bs] = parts[1]
                else:
                    behavior_mapping[bs] = bs
            else:
                behavior_mapping[bs] = bs
        behaviors = plot_data['BehaviorSorted'].unique()
        facet_col = 'BehaviorSorted'
    else:
        behaviors = plot_data[behavior_col].unique()
        behavior_mapping = {b: b for b in behaviors}
        facet_col = behavior_col
    
    all_brackets = []
    
    for behavior_key in behaviors:
        actual_behavior = behavior_mapping.get(behavior_key, behavior_key)
        
        if actual_behavior not in anova_results:
            continue
        
        result = anova_results[actual_behavior]
        sig_pairs = result.get('significant_pairs', [])
        
        if not sig_pairs:
            continue
        
        if facet_col == 'BehaviorSorted':
            bdata = plot_data[plot_data['BehaviorSorted'] == behavior_key]
        else:
            bdata = plot_data[plot_data[behavior_col] == behavior_key]
        
        if bdata.empty:
            continue
        
        groups = list(bdata[x_col].unique())
        group_pos = {g: i for i, g in enumerate(groups)}
        
        ref_pairs = [(g1, g2) for g1, g2 in sig_pairs 
                     if (g1 == reference_group or g2 == reference_group)
                     and g1 in group_pos and g2 in group_pos]
        
        if not ref_pairs:
            continue
        
        def get_other_pos(pair):
            g1, g2 = pair
            other = g2 if g1 == reference_group else g1
            return group_pos.get(other, 0)
        
        ref_pairs.sort(key=get_other_pos)
        
        if 'ymax' in bdata.columns:
            max_y = bdata['ymax'].max()
        else:
            max_y = bdata[y_col].max()
        
        for i, (g1, g2) in enumerate(ref_pairs):
            if group_pos[g1] > group_pos[g2]:
                g1, g2 = g2, g1
            
            pos1 = group_pos[g1]
            pos2 = group_pos[g2]
            
            y_top = max_y + base_height + (i * step_increase)
            y_bottom = y_top - tip_length
            
            all_brackets.append({
                facet_col: behavior_key,
                'x1': g1,
                'x2': g2,
                'pos1': pos1,
                'pos2': pos2,
                'y_top': y_top,
                'y_bottom': y_bottom,
                'y_text': y_top + 0.01,
            })
    
    if not all_brackets:
        return plot
    
    bracket_df = pd.DataFrame(all_brackets)
    
    plot = plot + p9.geom_segment(
        data=bracket_df,
        mapping=p9.aes(x='x1', xend='x1', y='y_bottom', yend='y_top'),
        inherit_aes=False,
        color=bracket_color,
        size=line_width
    )
    
    plot = plot + p9.geom_segment(
        data=bracket_df,
        mapping=p9.aes(x='x2', xend='x2', y='y_bottom', yend='y_top'),
        inherit_aes=False,
        color=bracket_color,
        size=line_width
    )
    
    plot = plot + p9.geom_segment(
        data=bracket_df,
        mapping=p9.aes(x='x1', xend='x2', y='y_top', yend='y_top'),
        inherit_aes=False,
        color=bracket_color,
        size=line_width
    )
    
    for _, row in bracket_df.iterrows():
        nudge = (row['pos2'] - row['pos1']) / 2.0
        single = pd.DataFrame([{
            facet_col: row[facet_col],
            'x': row['x1'],
            'y': row['y_text'],
            'label': '*'
        }])
        plot = plot + p9.geom_text(
            data=single,
            mapping=p9.aes(x='x', y='y', label='label'),
            inherit_aes=False,
            color=bracket_color,
            size=font_size,
            ha='center',
            va='bottom',
            nudge_x=nudge
        )
    
    return plot