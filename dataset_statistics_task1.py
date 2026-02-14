#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
====================================================================
Task 1 Dataset Statistics Collection
Organ Recognition Data Analysis
====================================================================

This script collects comprehensive statistics from the processed
organ recognition dataset for presentation in slides.

Statistics collected:
1. Dataset split distribution (train/val/test)
2. Total samples and cases per split
3. Organ frequency distribution
4. Class imbalance analysis
5. Multi-label statistics (organs per slice)
6. Data quality metrics
"""

import json
import logging
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class DatasetStatistics:
    """Collect statistics from processed organ recognition dataset."""
    
    def __init__(self, dataset_root):
        """
        Initialize statistics collector.
        
        Args:
            dataset_root: Root directory of processed dataset
        """
        self.dataset_root = Path(dataset_root)
        self.stats = {
            'overall': {},
            'splits': {},
            'organs': {},
            'multi_label': {}
        }
    
    def collect_all_statistics(self):
        """Collect all statistics from dataset."""
        logger.info("Starting dataset statistics collection...")
        
        # Collect split-level statistics
        self._collect_split_statistics()
        
        # Collect organ-level statistics
        self._collect_organ_statistics()
        
        # Collect multi-label statistics
        self._collect_multi_label_statistics()
        
        # Calculate overall statistics
        self._calculate_overall_statistics()
        
        logger.info("Statistics collection complete!")
        return self.stats
    
    def _collect_split_statistics(self):
        """Collect statistics for each split (train/val/test)."""
        logger.info("Collecting split statistics...")
        
        for split in ['train', 'val', 'test']:
            split_dir = self.dataset_root / split
            
            if not split_dir.exists():
                logger.warning(f"Split directory not found: {split_dir}")
                continue
            
            # Count cases and slices
            case_dirs = [d for d in split_dir.iterdir() if d.is_dir()]
            total_slices = 0
            total_samples = 0
            
            for case_dir in case_dirs:
                labels_file = case_dir / 'labels.json'
                if labels_file.exists():
                    with open(labels_file, 'r') as f:
                        labels = json.load(f)
                        total_slices += len(labels)
                        total_samples += len(labels)
            
            self.stats['splits'][split] = {
                'num_cases': len(case_dirs),
                'num_slices': total_slices,
                'num_samples': total_samples,
                'avg_slices_per_case': total_slices / len(case_dirs) if case_dirs else 0
            }
            
            logger.info(f"{split.upper()}: {len(case_dirs)} cases, {total_slices} slices")
    
    def _collect_organ_statistics(self):
        """Collect organ frequency and distribution statistics."""
        logger.info("Collecting organ statistics...")
        
        organ_counter = Counter()
        organ_by_split = defaultdict(Counter)
        
        for split in ['train', 'val', 'test']:
            split_dir = self.dataset_root / split
            
            if not split_dir.exists():
                continue
            
            case_dirs = [d for d in split_dir.iterdir() if d.is_dir()]
            
            for case_dir in tqdm(case_dirs, desc=f"Processing {split}"):
                labels_file = case_dir / 'labels.json'
                if labels_file.exists():
                    with open(labels_file, 'r') as f:
                        labels = json.load(f)
                        for label in labels:
                            for organ in label.get('organs', []):
                                organ_counter[organ] += 1
                                organ_by_split[split][organ] += 1
        
        # Sort by frequency
        sorted_organs = sorted(organ_counter.items(), key=lambda x: x[1], reverse=True)
        
        # Store statistics
        self.stats['organs']['total_unique'] = len(organ_counter)
        self.stats['organs']['frequency'] = dict(sorted_organs)
        self.stats['organs']['by_split'] = {split: dict(organs) for split, organs in organ_by_split.items()}
        
        # Calculate imbalance metrics
        frequencies = np.array([count for _, count in sorted_organs])
        self.stats['organs']['imbalance_ratio'] = float(frequencies.max() / frequencies.min())
        self.stats['organs']['mean_frequency'] = float(frequencies.mean())
        self.stats['organs']['std_frequency'] = float(frequencies.std())
        
        logger.info(f"Total unique organs: {len(organ_counter)}")
        logger.info(f"Imbalance ratio (max/min): {self.stats['organs']['imbalance_ratio']:.2f}")
    
    def _collect_multi_label_statistics(self):
        """Collect multi-label statistics (organs per slice)."""
        logger.info("Collecting multi-label statistics...")
        
        organs_per_slice = []
        organs_per_slice_by_split = defaultdict(list)
        
        for split in ['train', 'val', 'test']:
            split_dir = self.dataset_root / split
            
            if not split_dir.exists():
                continue
            
            case_dirs = [d for d in split_dir.iterdir() if d.is_dir()]
            
            for case_dir in tqdm(case_dirs, desc=f"Processing {split}"):
                labels_file = case_dir / 'labels.json'
                if labels_file.exists():
                    with open(labels_file, 'r') as f:
                        labels = json.load(f)
                        for label in labels:
                            num_organs = len(label.get('organs', []))
                            organs_per_slice.append(num_organs)
                            organs_per_slice_by_split[split].append(num_organs)
        
        organs_per_slice = np.array(organs_per_slice)
        
        self.stats['multi_label']['mean_organs_per_slice'] = float(organs_per_slice.mean())
        self.stats['multi_label']['std_organs_per_slice'] = float(organs_per_slice.std())
        self.stats['multi_label']['min_organs_per_slice'] = int(organs_per_slice.min())
        self.stats['multi_label']['max_organs_per_slice'] = int(organs_per_slice.max())
        self.stats['multi_label']['median_organs_per_slice'] = float(np.median(organs_per_slice))
        
        # Distribution
        organ_counts = Counter(organs_per_slice)
        self.stats['multi_label']['distribution'] = {int(k): int(v) for k, v in sorted(organ_counts.items())}
        
        # By split
        for split in ['train', 'val', 'test']:
            if organs_per_slice_by_split[split]:
                split_organs = np.array(organs_per_slice_by_split[split])
                self.stats['multi_label'][f'{split}_mean'] = float(split_organs.mean())
                self.stats['multi_label'][f'{split}_std'] = float(split_organs.std())
        
        logger.info(f"Mean organs per slice: {self.stats['multi_label']['mean_organs_per_slice']:.2f}")
    
    def _calculate_overall_statistics(self):
        """Calculate overall dataset statistics."""
        logger.info("Calculating overall statistics...")
        
        total_cases = sum(self.stats['splits'][split]['num_cases'] for split in ['train', 'val', 'test'])
        total_slices = sum(self.stats['splits'][split]['num_slices'] for split in ['train', 'val', 'test'])
        
        self.stats['overall']['total_cases'] = total_cases
        self.stats['overall']['total_slices'] = total_slices
        self.stats['overall']['total_unique_organs'] = self.stats['organs']['total_unique']
        
        # Split ratios
        self.stats['overall']['split_ratios'] = {
            split: {
                'cases_ratio': self.stats['splits'][split]['num_cases'] / total_cases if total_cases > 0 else 0,
                'slices_ratio': self.stats['splits'][split]['num_slices'] / total_slices if total_slices > 0 else 0
            }
            for split in ['train', 'val', 'test']
        }
        
        logger.info(f"Total cases: {total_cases}")
        logger.info(f"Total slices: {total_slices}")
    
    def save_statistics(self, output_path):
        """Save statistics to JSON file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(self.stats, f, indent=2)
        
        logger.info(f"Statistics saved to {output_path}")
    
    def print_summary(self):
        """Print summary statistics."""
        logger.info("\n" + "="*80)
        logger.info("DATASET STATISTICS SUMMARY - TASK 1 ORGAN RECOGNITION")
        logger.info("="*80)
        
        # Overall statistics
        logger.info("\n--- OVERALL STATISTICS ---")
        logger.info(f"Total Cases: {self.stats['overall']['total_cases']}")
        logger.info(f"Total Slices: {self.stats['overall']['total_slices']}")
        logger.info(f"Total Unique Organs: {self.stats['overall']['total_unique_organs']}")
        
        # Split statistics
        logger.info("\n--- SPLIT STATISTICS ---")
        for split in ['train', 'val', 'test']:
            if split in self.stats['splits']:
                s = self.stats['splits'][split]
                ratio = self.stats['overall']['split_ratios'][split]
                logger.info(f"\n{split.upper()}:")
                logger.info(f"  Cases: {s['num_cases']} ({ratio['cases_ratio']*100:.1f}%)")
                logger.info(f"  Slices: {s['num_slices']} ({ratio['slices_ratio']*100:.1f}%)")
                logger.info(f"  Avg slices per case: {s['avg_slices_per_case']:.1f}")
        
        # Organ statistics
        logger.info("\n--- ORGAN STATISTICS ---")
        logger.info(f"Total Unique Organs: {self.stats['organs']['total_unique']}")
        logger.info(f"Imbalance Ratio (max/min): {self.stats['organs']['imbalance_ratio']:.2f}")
        logger.info(f"Mean Organ Frequency: {self.stats['organs']['mean_frequency']:.0f}")
        logger.info(f"Std Organ Frequency: {self.stats['organs']['std_frequency']:.0f}")
        
        # Top 10 organs
        logger.info("\nTop 10 Most Frequent Organs:")
        for i, (organ, count) in enumerate(list(self.stats['organs']['frequency'].items())[:10], 1):
            logger.info(f"  {i}. {organ}: {count}")
        
        # Multi-label statistics
        logger.info("\n--- MULTI-LABEL STATISTICS ---")
        logger.info(f"Mean organs per slice: {self.stats['multi_label']['mean_organs_per_slice']:.2f}")
        logger.info(f"Std organs per slice: {self.stats['multi_label']['std_organs_per_slice']:.2f}")
        logger.info(f"Min organs per slice: {self.stats['multi_label']['min_organs_per_slice']}")
        logger.info(f"Max organs per slice: {self.stats['multi_label']['max_organs_per_slice']}")
        logger.info(f"Median organs per slice: {self.stats['multi_label']['median_organs_per_slice']:.1f}")
        
        logger.info("\nOrgans per slice distribution:")
        for num_organs, count in sorted(self.stats['multi_label']['distribution'].items()):
            logger.info(f"  {num_organs} organs: {count} slices")
        
        logger.info("="*80 + "\n")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Collect Task 1 dataset statistics")
    parser.add_argument(
        '--dataset_root',
        type=str,
        default='/vol/bitbucket/mz325/totalseg_organ_recognition_data',
        help='Root directory of processed dataset'
    )
    parser.add_argument(
        '--output_file',
        type=str,
        default='/vol/bitbucket/mz325/projects/dinov3-main/analysis_reports/dataset_statistics_task1.json',
        help='Output JSON file for statistics'
    )
    
    args = parser.parse_args()
    
    # Collect statistics
    stats_collector = DatasetStatistics(args.dataset_root)
    stats = stats_collector.collect_all_statistics()
    
    # Save to file
    stats_collector.save_statistics(args.output_file)
    
    # Print summary
    stats_collector.print_summary()


if __name__ == "__main__":
    main()