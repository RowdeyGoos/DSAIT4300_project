#!/usr/bin/env python3
"""
Script to analyze Broccoli parallel experiment results and compute statistics.
"""

import os
import re
from pathlib import Path
from collections import defaultdict
from typing import Dict, List
import statistics


def parse_runtime(runtime_str: str) -> float:
    """Convert runtime string (e.g., '31.13s', '2.81s', '16.39m') to float seconds."""
    runtime_str = runtime_str.strip().lower()
    if runtime_str.endswith('m'):
        return float(runtime_str[:-1]) * 60
    elif runtime_str.endswith('ms'):
        return float(runtime_str[:-2]) / 1000
    elif runtime_str.endswith('µs'):
        return float(runtime_str[:-2]) / 1_000_000
    elif runtime_str.endswith('s'):
        return float(runtime_str[:-1])
    return float(runtime_str)


def parse_experiment_file(filepath: str) -> Dict:
    """Parse a single parallel experiment file and extract metrics."""
    with open(filepath, 'r') as f:
        content = f.read()
    
    data = {}
    
    # Extract depth
    depth_match = re.search(r'Depth:\s*(\d+)', content)
    if depth_match:
        data['depth'] = int(depth_match.group(1))
    
    # Extract seed
    seed_match = re.search(r'Seed:\s*(\d+)', content)
    if seed_match:
        data['seed'] = int(seed_match.group(1))
    
    # Extract runtime
    runtime_match = re.search(r'Runtime:\s*([0-9.]+(?:ms|s|µs|m))', content)
    if runtime_match:
        data['runtime'] = parse_runtime(runtime_match.group(1))
    
    # Extract total tree pairs evaluated
    pairs_match = re.search(r'Total tree pairs evaluated:\s*(\d+)', content)
    if pairs_match:
        data['tree_pairs_evaluated'] = int(pairs_match.group(1))
    
    # Extract LTH trees
    lth_match = re.search(r'LTH trees:\s*(\d+)', content)
    if lth_match:
        data['lth_trees'] = int(lth_match.group(1))
    
    # Extract HTL trees
    htl_match = re.search(r'HTL trees:\s*(\d+)', content)
    if htl_match:
        data['htl_trees'] = int(htl_match.group(1))
    
    # Extract total trees evaluated
    total_trees_match = re.search(r'Total trees evaluated:\s*(\d+)', content)
    if total_trees_match:
        data['total_trees_evaluated'] = int(total_trees_match.group(1))
    
    # Extract num explicitly considered trees
    considered_match = re.search(r'Num explicitly considered trees:\s*(\d+)', content)
    if considered_match:
        data['num_considered_trees'] = int(considered_match.group(1))
    
    # Extract num environment calls
    env_calls_match = re.search(r'Num environment calls:\s*(\d+)', content)
    if env_calls_match:
        data['num_env_calls'] = int(env_calls_match.group(1))
    
    # Extract score
    score_match = re.search(r'Score:\s*(\d+)', content)
    if score_match:
        data['score'] = int(score_match.group(1))
    
    return data


def analyze_directory(directory: str, pattern: str = "expPred_parallel_*.txt") -> Dict:
    """
    Analyze all parallel experiment files in a directory.
    Groups results by predicate granularity and depth.
    """
    dir_path = Path(directory)
    results = defaultdict(lambda: defaultdict(list))
    
    # Pattern to extract predicate granularity from filename
    # e.g., expPred_parallel_10_single_cp_0_d=3.txt -> granularity=10, depth=3
    filename_pattern = re.compile(r'expPred_parallel_(\d+)_.*_d=(\d+)\.txt')
    
    for filepath in dir_path.glob(pattern):
        match = filename_pattern.match(filepath.name)
        if not match:
            continue
        
        granularity = int(match.group(1))
        depth_from_filename = int(match.group(2))
        
        data = parse_experiment_file(str(filepath))
        
        # Use depth from filename as primary key
        key = (granularity, depth_from_filename)
        results[key]['files'].append(filepath.name)
        
        for metric in ['runtime', 'tree_pairs_evaluated', 'lth_trees', 'htl_trees',
                      'total_trees_evaluated', 'num_considered_trees', 
                      'num_env_calls', 'score']:
            if metric in data:
                results[key][metric].append(data[metric])
    
    return results


def compute_statistics(values: List[float]) -> Dict:
    """Compute mean, median, std dev, min, max for a list of values."""
    if not values:
        return {}
    
    return {
        'mean': statistics.mean(values),
        'median': statistics.median(values),
        'std_dev': statistics.stdev(values) if len(values) > 1 else 0.0,
        'min': min(values),
        'max': max(values),
        'count': len(values)
    }


def print_statistics(results: Dict):
    """Print formatted statistics."""
    print("=" * 80)
    print("BROCCOLI PARALLEL EXPERIMENT STATISTICS")
    print("=" * 80)
    print()
    
    # Sort by granularity and depth
    sorted_keys = sorted(results.keys())
    
    for key in sorted_keys:
        granularity, depth = key
        data = results[key]
        
        print(f"\nPredicate Granularity: {granularity}, Depth: {depth}")
        print("-" * 80)
        print(f"Number of experiments: {len(data['files'])}")
        print(f"Files analyzed: {', '.join(sorted(data['files']))}")
        print()
        
        # Runtime statistics
        if 'runtime' in data and data['runtime']:
            stats = compute_statistics(data['runtime'])
            print("Runtime (seconds):")
            print(f"  Mean:          {stats['mean']:12.2f}")
            print(f"  Median:        {stats['median']:12.2f}")
            print(f"  Std Dev:       {stats['std_dev']:12.2f}")
            print(f"  Min:           {stats['min']:12.2f}")
            print(f"  Max:           {stats['max']:12.2f}")
            print()
        
        # Tree pairs evaluated
        if 'tree_pairs_evaluated' in data and data['tree_pairs_evaluated']:
            stats = compute_statistics(data['tree_pairs_evaluated'])
            print("Tree pairs evaluated:")
            print(f"  Mean:          {stats['mean']:12.2f}")
            print(f"  Median:        {stats['median']:12.2f}")
            print(f"  Std Dev:       {stats['std_dev']:12.2f}")
            print(f"  Min:           {stats['min']:12.2f}")
            print(f"  Max:           {stats['max']:12.2f}")
            print()
        
        # LTH trees
        if 'lth_trees' in data and data['lth_trees']:
            stats = compute_statistics(data['lth_trees'])
            print("LTH trees:")
            print(f"  Mean:          {stats['mean']:12.2f}")
            print(f"  Median:        {stats['median']:12.2f}")
            print(f"  Std Dev:       {stats['std_dev']:12.2f}")
            print(f"  Min:           {stats['min']:12.2f}")
            print(f"  Max:           {stats['max']:12.2f}")
            print()
        
        # HTL trees
        if 'htl_trees' in data and data['htl_trees']:
            stats = compute_statistics(data['htl_trees'])
            print("HTL trees:")
            print(f"  Mean:          {stats['mean']:12.2f}")
            print(f"  Median:        {stats['median']:12.2f}")
            print(f"  Std Dev:       {stats['std_dev']:12.2f}")
            print(f"  Min:           {stats['min']:12.2f}")
            print(f"  Max:           {stats['max']:12.2f}")
            print()
        
        # Total trees evaluated
        if 'total_trees_evaluated' in data and data['total_trees_evaluated']:
            stats = compute_statistics(data['total_trees_evaluated'])
            print("Total trees evaluated:")
            print(f"  Mean:          {stats['mean']:12.2f}")
            print(f"  Median:        {stats['median']:12.2f}")
            print(f"  Std Dev:       {stats['std_dev']:12.2f}")
            print(f"  Min:           {stats['min']:12.2f}")
            print(f"  Max:           {stats['max']:12.2f}")
            print()
        
        # Explicitly considered trees
        if 'num_considered_trees' in data and data['num_considered_trees']:
            stats = compute_statistics(data['num_considered_trees'])
            print("Explicitly considered trees:")
            print(f"  Mean:          {stats['mean']:12.2f}")
            print(f"  Median:        {stats['median']:12.2f}")
            print(f"  Std Dev:       {stats['std_dev']:12.2f}")
            print(f"  Min:           {stats['min']:12.2f}")
            print(f"  Max:           {stats['max']:12.2f}")
            print()
        
        # Environment calls
        if 'num_env_calls' in data and data['num_env_calls']:
            stats = compute_statistics(data['num_env_calls'])
            print("Environment calls:")
            print(f"  Mean:          {stats['mean']:12.2f}")
            print(f"  Median:        {stats['median']:12.2f}")
            print(f"  Std Dev:       {stats['std_dev']:12.2f}")
            print(f"  Min:           {stats['min']:12.2f}")
            print(f"  Max:           {stats['max']:12.2f}")
            print()
        
        # Score
        if 'score' in data and data['score']:
            stats = compute_statistics(data['score'])
            print("Score:")
            print(f"  Mean:          {stats['mean']:12.2f}")
            print(f"  Median:        {stats['median']:12.2f}")
            print(f"  Std Dev:       {stats['std_dev']:12.2f}")
            print(f"  Min:           {stats['min']:12.2f}")
            print(f"  Max:           {stats['max']:12.2f}")
            print()
    
    print("=" * 80)


def export_to_csv(results: Dict, output_file: str):
    """Export statistics to CSV file."""
    import csv
    
    with open(output_file, 'w', newline='') as csvfile:
        fieldnames = [
            'granularity', 'depth', 'num_experiments',
            'runtime_mean', 'runtime_median', 'runtime_std', 'runtime_min', 'runtime_max',
            'tree_pairs_mean', 'tree_pairs_median', 'tree_pairs_std', 'tree_pairs_min', 'tree_pairs_max',
            'lth_trees_mean', 'lth_trees_median', 'lth_trees_std', 'lth_trees_min', 'lth_trees_max',
            'htl_trees_mean', 'htl_trees_median', 'htl_trees_std', 'htl_trees_min', 'htl_trees_max',
            'total_trees_mean', 'total_trees_median', 'total_trees_std', 'total_trees_min', 'total_trees_max',
            'considered_trees_mean', 'considered_trees_median', 'considered_trees_std', 'considered_trees_min', 'considered_trees_max',
            'env_calls_mean', 'env_calls_median', 'env_calls_std', 'env_calls_min', 'env_calls_max',
            'score_mean', 'score_median', 'score_std', 'score_min', 'score_max'
        ]
        
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        
        # Sort by granularity and depth
        sorted_keys = sorted(results.keys())
        
        for key in sorted_keys:
            granularity, depth = key
            data = results[key]
            
            row = {
                'granularity': granularity,
                'depth': depth,
                'num_experiments': len(data['files'])
            }
            
            # Add runtime stats
            if 'runtime' in data and data['runtime']:
                stats = compute_statistics(data['runtime'])
                row.update({
                    'runtime_mean': stats['mean'],
                    'runtime_median': stats['median'],
                    'runtime_std': stats['std_dev'],
                    'runtime_min': stats['min'],
                    'runtime_max': stats['max']
                })
            
            # Add tree pairs stats
            if 'tree_pairs_evaluated' in data and data['tree_pairs_evaluated']:
                stats = compute_statistics(data['tree_pairs_evaluated'])
                row.update({
                    'tree_pairs_mean': stats['mean'],
                    'tree_pairs_median': stats['median'],
                    'tree_pairs_std': stats['std_dev'],
                    'tree_pairs_min': stats['min'],
                    'tree_pairs_max': stats['max']
                })
            
            # Add LTH trees stats
            if 'lth_trees' in data and data['lth_trees']:
                stats = compute_statistics(data['lth_trees'])
                row.update({
                    'lth_trees_mean': stats['mean'],
                    'lth_trees_median': stats['median'],
                    'lth_trees_std': stats['std_dev'],
                    'lth_trees_min': stats['min'],
                    'lth_trees_max': stats['max']
                })
            
            # Add HTL trees stats
            if 'htl_trees' in data and data['htl_trees']:
                stats = compute_statistics(data['htl_trees'])
                row.update({
                    'htl_trees_mean': stats['mean'],
                    'htl_trees_median': stats['median'],
                    'htl_trees_std': stats['std_dev'],
                    'htl_trees_min': stats['min'],
                    'htl_trees_max': stats['max']
                })
            
            # Add total trees stats
            if 'total_trees_evaluated' in data and data['total_trees_evaluated']:
                stats = compute_statistics(data['total_trees_evaluated'])
                row.update({
                    'total_trees_mean': stats['mean'],
                    'total_trees_median': stats['median'],
                    'total_trees_std': stats['std_dev'],
                    'total_trees_min': stats['min'],
                    'total_trees_max': stats['max']
                })
            
            # Add considered trees stats
            if 'num_considered_trees' in data and data['num_considered_trees']:
                stats = compute_statistics(data['num_considered_trees'])
                row.update({
                    'considered_trees_mean': stats['mean'],
                    'considered_trees_median': stats['median'],
                    'considered_trees_std': stats['std_dev'],
                    'considered_trees_min': stats['min'],
                    'considered_trees_max': stats['max']
                })
            
            # Add env calls stats
            if 'num_env_calls' in data and data['num_env_calls']:
                stats = compute_statistics(data['num_env_calls'])
                row.update({
                    'env_calls_mean': stats['mean'],
                    'env_calls_median': stats['median'],
                    'env_calls_std': stats['std_dev'],
                    'env_calls_min': stats['min'],
                    'env_calls_max': stats['max']
                })
            
            # Add score stats
            if 'score' in data and data['score']:
                stats = compute_statistics(data['score'])
                row.update({
                    'score_mean': stats['mean'],
                    'score_median': stats['median'],
                    'score_std': stats['std_dev'],
                    'score_min': stats['min'],
                    'score_max': stats['max']
                })
            
            writer.writerow(row)
    
    print(f"\nStatistics exported to: {output_file}")


def main():
    """Main function."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Analyze Broccoli parallel experiment results and compute statistics.'
    )
    parser.add_argument(
        'directory',
        nargs='?',
        default='exp_cp_parallel',
        help='Directory containing experiment files (default: exp_cp_parallel)'
    )
    parser.add_argument(
        '--pattern',
        default='expPred_parallel_*.txt',
        help='File pattern to match (default: expPred_parallel_*.txt)'
    )
    parser.add_argument(
        '--csv',
        help='Export statistics to CSV file'
    )
    
    args = parser.parse_args()
    
    # Check if directory exists
    if not os.path.isdir(args.directory):
        print(f"Error: Directory '{args.directory}' not found.")
        return 1
    
    # Analyze experiments
    results = analyze_directory(args.directory, args.pattern)
    
    if not results:
        print(f"No experiment files found matching pattern '{args.pattern}' in '{args.directory}'")
        return 1
    
    # Print statistics
    print_statistics(results)
    
    # Export to CSV if requested
    if args.csv:
        export_to_csv(results, args.csv)
    
    return 0


if __name__ == '__main__':
    exit(main())
