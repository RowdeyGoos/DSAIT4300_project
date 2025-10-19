#!/usr/bin/env python3
"""
Script to analyze Broccoli experiment results and compute statistics.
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
    """Parse a single experiment file and extract metrics."""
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
    
    # Extract trees with unused nodes
    unused_match = re.search(r'Trees with unused nodes:\s*(\d+)', content)
    if unused_match:
        data['trees_unused_nodes'] = int(unused_match.group(1))
    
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


def analyze_directory(directory: str, pattern: str = "expPred_*.txt") -> Dict:
    """
    Analyze all experiment files in a directory.
    Groups results by predicate granularity and depth.
    """
    dir_path = Path(directory)
    results = defaultdict(lambda: defaultdict(list))
    
    # Pattern to extract predicate granularity from filename
    # e.g., expPred_5_single_cp_0_d=3.txt -> granularity=5, depth=3
    # e.g., expPred_htl_10_single_mc_0_d=2.txt -> granularity=10, depth=2
    filename_pattern = re.compile(r'expPred_(?:htl_)?(\d+)_.*_d=(\d+)\.txt')
    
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
        
        for metric in ['runtime', 'trees_unused_nodes', 'num_considered_trees', 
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
    """Print formatted statistics for all experiments."""
    
    # Sort by granularity, then depth
    sorted_keys = sorted(results.keys(), key=lambda x: (x[0], x[1]))
    
    print("=" * 80)
    print("BROCCOLI EXPERIMENT STATISTICS")
    print("=" * 80)
    print()
    
    for (granularity, depth), data in [(k, results[k]) for k in sorted_keys]:
        print(f"\nPredicate Granularity: {granularity}, Depth: {depth}")
        print("-" * 80)
        print(f"Number of experiments: {len(data['files'])}")
        print(f"Files analyzed: {', '.join(data['files'])}")
        print()
        
        metrics = [
            ('Runtime (seconds)', 'runtime'),
            ('Trees with unused nodes', 'trees_unused_nodes'),
            ('Explicitly considered trees', 'num_considered_trees'),
            ('Environment calls', 'num_env_calls'),
            ('Score', 'score')
        ]
        
        for metric_name, metric_key in metrics:
            if metric_key in data and data[metric_key]:
                stats = compute_statistics(data[metric_key])
                print(f"{metric_name}:")
                print(f"  Mean:   {stats['mean']:>15.2f}")
                print(f"  Median: {stats['median']:>15.2f}")
                print(f"  Std Dev:{stats['std_dev']:>15.2f}")
                print(f"  Min:    {stats['min']:>15.2f}")
                print(f"  Max:    {stats['max']:>15.2f}")
                print()
    
    print("=" * 80)


def export_to_csv(results: Dict, output_file: str):
    """Export statistics to CSV file."""
    import csv
    
    with open(output_file, 'w', newline='') as f:
        writer = csv.writer(f)
        
        # Header
        writer.writerow([
            'Granularity', 'Depth', 'Count',
            'Runtime_Mean', 'Runtime_Median', 'Runtime_StdDev', 'Runtime_Min', 'Runtime_Max',
            'TreesUnused_Mean', 'TreesUnused_Median', 'TreesUnused_StdDev', 'TreesUnused_Min', 'TreesUnused_Max',
            'Considered_Mean', 'Considered_Median', 'Considered_StdDev', 'Considered_Min', 'Considered_Max',
            'EnvCalls_Mean', 'EnvCalls_Median', 'EnvCalls_StdDev', 'EnvCalls_Min', 'EnvCalls_Max',
            'Score_Mean', 'Score_Median', 'Score_StdDev', 'Score_Min', 'Score_Max'
        ])
        
        sorted_keys = sorted(results.keys(), key=lambda x: (x[0], x[1]))
        
        for (granularity, depth), data in [(k, results[k]) for k in sorted_keys]:
            row = [granularity, depth, len(data['files'])]
            
            for metric_key in ['runtime', 'trees_unused_nodes', 'num_considered_trees', 
                              'num_env_calls', 'score']:
                if metric_key in data and data[metric_key]:
                    stats = compute_statistics(data[metric_key])
                    row.extend([
                        stats['mean'],
                        stats['median'],
                        stats['std_dev'],
                        stats['min'],
                        stats['max']
                    ])
                else:
                    row.extend([None, None, None, None, None])
            
            writer.writerow(row)
    
    print(f"\nStatistics exported to: {output_file}")


def main():
    """Main function."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Analyze Broccoli experiment results and compute statistics.'
    )
    parser.add_argument(
        'directory',
        nargs='?',
        default='exp_cp',
        help='Directory containing experiment files (default: exp_cp)'
    )
    parser.add_argument(
        '--pattern',
        default='expPred_*.txt',
        help='File pattern to match (default: expPred_*.txt)'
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
