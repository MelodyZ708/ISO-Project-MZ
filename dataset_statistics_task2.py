#!/usr/bin/env python3
"""
Dataset Statistics Generator for Task 2: Location Recognition

This script analyzes the preprocessed Task 2 dataset and generates comprehensive
statistics suitable for presentation slides.
"""

import json
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict
import argparse
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class Task2DatasetAnalyzer:
    """Analyze Task 2 location recognition dataset."""
    
    def __init__(self, dataset_root):
        self.dataset_root = Path(dataset_root)
        self.stats = {}
        
    def analyze(self):
        """Run complete analysis."""
        logger.info("Starting Task 2 dataset analysis...")
        
        self._analyze_overall_stats()
        self._analyze_split_stats()
        self._analyze_location_distribution()
        self._analyze_location_imbalance()
        
        return self.stats
    
    def _analyze_overall_stats(self):
        """Analyze overall dataset statistics."""
        logger.info("Analyzing overall statistics...")
        
        total_cases = 0
        total_slices = 0
        unique_locations = set()
        
        for split in ['train', 'val', 'test']:
            split_dir = self.dataset_root / split
            if not split_dir.exists():
                continue
            
            case_dirs = [d for d in split_dir.iterdir() if d.is_dir()]
            total_cases += len(case_dirs)
            
            for case_dir in case_dirs:
                labels_file = case_dir / 'labels.json'
                if labels_file.exists():
                    with open(labels_file, 'r') as f:
                        labels_data = json.load(f)
                        total_slices += len(labels_data)
                        
                        # Collect location labels
                        for slice_info in labels_data:
                            if 'anatomical_location' in slice_info:
                                loc = tuple(slice_info['anatomical_location'])
                                unique_locations.add(loc)
        
        self.stats['overall'] = {
            'total_cases': total_cases,
            'total_slices': total_slices,
            'unique_location_patterns': len(unique_locations),
            'location_classes': 3  # Superior, Middle, Inferior
        }
        
        logger.info(f"  Total cases: {total_cases}")
        logger.info(f"  Total slices: {total_slices}")
        logger.info(f"  Unique location patterns: {len(unique_locations)}")
    
    def _analyze_split_stats(self):
        """Analyze statistics for each split."""
        logger.info("Analyzing split statistics...")
        
        split_stats = {}
        
        for split in ['train', 'val', 'test']:
            split_dir = self.dataset_root / split
            if not split_dir.exists():
                continue
            
            case_dirs = [d for d in split_dir.iterdir() if d.is_dir()]
            num_cases = len(case_dirs)
            num_slices = 0
            
            for case_dir in case_dirs:
                labels_file = case_dir / 'labels.json'
                if labels_file.exists():
                    with open(labels_file, 'r') as f:
                        labels_data = json.load(f)
                        num_slices += len(labels_data)
            
            split_stats[split] = {
                'cases': num_cases,
                'slices': num_slices,
                'avg_slices_per_case': num_slices / num_cases if num_cases > 0 else 0,
                'percentage_slices': 0  # Will be calculated later
            }
        
        # Calculate percentages
        total_slices = sum(s['slices'] for s in split_stats.values())
        for split in split_stats:
            split_stats[split]['percentage_slices'] = (
                split_stats[split]['slices'] / total_slices * 100 
                if total_slices > 0 else 0
            )
        
        self.stats['split_stats'] = split_stats
        
        for split, stats in split_stats.items():
            logger.info(f"  {split.upper()}:")
            logger.info(f"    Cases: {stats['cases']}")
            logger.info(f"    Slices: {stats['slices']} ({stats['percentage_slices']:.1f}%)")
            logger.info(f"    Avg slices/case: {stats['avg_slices_per_case']:.1f}")
    
    def _analyze_location_distribution(self):
        """Analyze distribution of location labels."""
        logger.info("Analyzing location distribution...")
        
        location_counts = defaultdict(int)
        location_names = {
            (1, 0, 0): 'Superior',
            (0, 1, 0): 'Middle',
            (0, 0, 1): 'Inferior'
        }
        
        for split in ['train', 'val', 'test']:
            split_dir = self.dataset_root / split
            if not split_dir.exists():
                continue
            
            case_dirs = [d for d in split_dir.iterdir() if d.is_dir()]
            
            for case_dir in case_dirs:
                labels_file = case_dir / 'labels.json'
                if labels_file.exists():
                    with open(labels_file, 'r') as f:
                        labels_data = json.load(f)
                        
                        for slice_info in labels_data:
                            if 'anatomical_location' in slice_info:
                                loc = tuple(slice_info['anatomical_location'])
                                location_counts[loc] += 1
        
        # Convert to percentages
        total_count = sum(location_counts.values())
        location_dist = {}
        
        for loc, count in sorted(location_counts.items()):
            name = location_names.get(loc, 'Unknown')
            location_dist[name] = {
                'count': count,
                'percentage': count / total_count * 100 if total_count > 0 else 0
            }
        
        self.stats['location_distribution'] = location_dist
        
        logger.info("  Location distribution:")
        for name, stats in location_dist.items():
            logger.info(f"    {name}: {stats['count']} slices ({stats['percentage']:.1f}%)")
    
    def _analyze_location_imbalance(self):
        """Analyze class balance for locations."""
        logger.info("Analyzing location class balance...")
        
        location_counts = []
        
        for split in ['train', 'val', 'test']:
            split_dir = self.dataset_root / split
            if not split_dir.exists():
                continue
            
            case_dirs = [d for d in split_dir.iterdir() if d.is_dir()]
            
            for case_dir in case_dirs:
                labels_file = case_dir / 'labels.json'
                if labels_file.exists():
                    with open(labels_file, 'r') as f:
                        labels_data = json.load(f)
                        
                        for slice_info in labels_data:
                            if 'anatomical_location' in slice_info:
                                loc = tuple(slice_info['anatomical_location'])
                                location_counts.append(loc)
        
        if location_counts:
            counts = Counter(location_counts)
            max_count = max(counts.values())
            min_count = min(counts.values())
            imbalance_ratio = max_count / min_count if min_count > 0 else 0
            
            self.stats['class_balance'] = {
                'max_count': max_count,
                'min_count': min_count,
                'imbalance_ratio': imbalance_ratio,
                'mean_count': np.mean(list(counts.values())),
                'std_count': np.std(list(counts.values()))
            }
            
            logger.info(f"  Max count: {max_count}")
            logger.info(f"  Min count: {min_count}")
            logger.info(f"  Imbalance ratio: {imbalance_ratio:.2f}:1")
            logger.info(f"  Mean count: {np.mean(list(counts.values())):.1f}")
            logger.info(f"  Std dev: {np.std(list(counts.values())):.1f}")
    
    def save_stats(self, output_file):
        """Save statistics to JSON file."""
        with open(output_file, 'w') as f:
            # Convert numpy types to native Python types for JSON serialization
            stats_serializable = self._make_serializable(self.stats)
            json.dump(stats_serializable, f, indent=2)
        logger.info(f"Statistics saved to {output_file}")
    
    def _make_serializable(self, obj):
        """Convert numpy types to native Python types."""
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        return obj
    
    def print_summary(self):
        """Print a formatted summary of statistics."""
        print("\n" + "="*80)
        print("TASK 2: LOCATION RECOGNITION - DATASET STATISTICS")
        print("="*80)
        
        # Overall stats
        print("\n--- OVERALL STATISTICS ---")
        overall = self.stats.get('overall', {})
        print(f"Total Cases: {overall.get('total_cases', 'N/A')}")
        print(f"Total Slices: {overall.get('total_slices', 'N/A')}")
        print(f"Location Classes: {overall.get('location_classes', 'N/A')}")
        
        # Split stats
        print("\n--- SPLIT STATISTICS ---")
        split_stats = self.stats.get('split_stats', {})
        for split in ['train', 'val', 'test']:
            if split in split_stats:
                stats = split_stats[split]
                print(f"\n{split.upper()}:")
                print(f"  Cases: {stats['cases']}")
                print(f"  Slices: {stats['slices']} ({stats['percentage_slices']:.1f}%)")
                print(f"  Avg slices/case: {stats['avg_slices_per_case']:.1f}")
        
        # Location distribution
        print("\n--- LOCATION DISTRIBUTION ---")
        loc_dist = self.stats.get('location_distribution', {})
        for name, stats in loc_dist.items():
            print(f"{name}: {stats['count']} slices ({stats['percentage']:.1f}%)")
        
        # Class balance
        print("\n--- CLASS BALANCE ---")
        balance = self.stats.get('class_balance', {})
        if balance:
            print(f"Imbalance Ratio: {balance.get('imbalance_ratio', 'N/A'):.2f}:1")
            print(f"Mean samples/class: {balance.get('mean_count', 'N/A'):.1f}")
            print(f"Std dev: {balance.get('std_count', 'N/A'):.1f}")
        
        print("\n" + "="*80 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description='Analyze Task 2 location recognition dataset',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python dataset_statistics_task2.py \\
    --dataset_root /vol/bitbucket/mz325/totalseg_location_recognition_data \\
    --output_file ./task2_statistics.json
        """
    )
    
    parser.add_argument('--dataset_root', type=str, required=True,
                       help='Root directory of Task 2 dataset')
    parser.add_argument('--output_file', type=str, default='task2_statistics.json',
                       help='Output JSON file for statistics')
    
    args = parser.parse_args()
    
    # Analyze dataset
    analyzer = Task2DatasetAnalyzer(args.dataset_root)
    stats = analyzer.analyze()
    
    # Save and print results
    analyzer.save_stats(args.output_file)
    analyzer.print_summary()


if __name__ == '__main__':
    main()