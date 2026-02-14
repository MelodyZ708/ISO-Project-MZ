#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
====================================================================
Class Distribution Diagnostic Script
====================================================================

This script analyzes the distribution of a specific class across
train/val/test splits to understand why it might have zero performance.

Usage:
    python diagnose_class_distribution.py \
        --data_path /path/to/dataset \
        --class_name vertebra_T9 \
        --output_dir /path/to/output
"""

import argparse
import json
import logging
from pathlib import Path
from collections import Counter
import numpy as np
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def analyze_class_distribution(data_root, class_name, output_dir):
    """
    Analyze the distribution of a class across train/val/test splits.
    """
    
    data_root = Path(data_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load organ mapping
    mapping_path = data_root / 'organ_mapping.json'
    if not mapping_path.exists():
        mapping_path = Path('/vol/bitbucket/mz325/totalseg_organ_recognition_data/organ_mapping.json')
    
    with open(mapping_path, 'r') as f:
        organ_mapping = json.load(f)
    
    if class_name not in organ_mapping:
        logger.error(f"Class '{class_name}' not found in organ mapping!")
        logger.info(f"Available classes: {list(organ_mapping.keys())}")
        return
    
    logger.info(f"Analyzing distribution for class: {class_name}")
    
    # Initialize counters
    distribution = {
        'train': {'count': 0, 'cases': set(), 'slices': []},
        'val': {'count': 0, 'cases': set(), 'slices': []},
        'test': {'count': 0, 'cases': set(), 'slices': []},
    }
    
    # Scan all splits
    for split_name in ['train', 'val', 'test']:
        split_dir = data_root / split_name
        if not split_dir.exists():
            logger.warning(f"Split directory not found: {split_dir}")
            continue
        
        logger.info(f"Scanning {split_name} split...")
        case_dirs = [d for d in split_dir.iterdir() if d.is_dir()]
        
        for case_path in tqdm(case_dirs, desc=f"Processing {split_name}"):
            labels_path = case_path / "labels.json"
            if not labels_path.exists():
                continue
            
            with open(labels_path, 'r') as f:
                case_labels = json.load(f)
            
            for slice_info in case_labels:
                organs = slice_info.get("organs", [])
                if class_name in organs:
                    distribution[split_name]['count'] += 1
                    distribution[split_name]['cases'].add(case_path.name)
                    distribution[split_name]['slices'].append({
                        'case': case_path.name,
                        'slice_idx': slice_info['slice_idx']
                    })
    
    # Generate report
    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append(f"CLASS DISTRIBUTION ANALYSIS: {class_name}")
    report_lines.append("=" * 80)
    report_lines.append("")
    
    report_lines.append("DISTRIBUTION ACROSS SPLITS:")
    report_lines.append(f"{'Split':<10} {'Slices':<15} {'Cases':<15} {'Avg per Case':<15}")
    report_lines.append("-" * 55)
    
    total_slices = 0
    total_cases = 0
    
    for split_name in ['train', 'val', 'test']:
        count = distribution[split_name]['count']
        num_cases = len(distribution[split_name]['cases'])
        avg_per_case = count / num_cases if num_cases > 0 else 0
        
        report_lines.append(
            f"{split_name:<10} {count:<15} {num_cases:<15} {avg_per_case:<15.2f}"
        )
        
        total_slices += count
        total_cases += num_cases
    
    report_lines.append("-" * 55)
    report_lines.append(f"{'TOTAL':<10} {total_slices:<15} {total_cases:<15}")
    report_lines.append("")
    
    # Diagnosis
    report_lines.append("DIAGNOSIS:")
    report_lines.append("")
    
    if distribution['test']['count'] == 0:
        report_lines.append(f"  ⚠️  CRITICAL: Class '{class_name}' is MISSING from test set!")
        report_lines.append(f"      Test set has 0 samples of this class.")
        report_lines.append("")
        
        if distribution['train']['count'] > 0:
            report_lines.append(f"  Train set has {distribution['train']['count']} samples")
            report_lines.append(f"  Val set has {distribution['val']['count']} samples")
            report_lines.append("")
            report_lines.append("  This is a DATA SPLIT ISSUE:")
            report_lines.append("    - Model was trained on this class")
            report_lines.append("    - But cannot be evaluated on test set")
            report_lines.append("    - This explains why F1-Score is 0.0000")
            report_lines.append("")
            report_lines.append("  RECOMMENDATION:")
            report_lines.append("    Re-split the dataset using stratified sampling")
            report_lines.append("    to ensure all classes are represented in train/val/test")
        else:
            report_lines.append(f"  Train set has {distribution['train']['count']} samples")
            report_lines.append(f"  Val set has {distribution['val']['count']} samples")
            report_lines.append("")
            report_lines.append("  This class is COMPLETELY ABSENT from the dataset!")
            report_lines.append("  It may be a label error or the class doesn't exist in this data.")
    
    elif distribution['test']['count'] > 0:
        report_lines.append(f"  ✓ Class '{class_name}' is present in test set")
        report_lines.append(f"    Test samples: {distribution['test']['count']}")
        report_lines.append(f"    Test cases: {len(distribution['test']['cases'])}")
        report_lines.append("")
        
        if distribution['train']['count'] == 0:
            report_lines.append("  ⚠️  WARNING: Class is in test but NOT in training set!")
            report_lines.append("      Model has never seen this class during training.")
        else:
            report_lines.append(f"  Train samples: {distribution['train']['count']}")
            report_lines.append(f"  Val samples: {distribution['val']['count']}")
    
    report_lines.append("")
    report_lines.append("=" * 80)
    report_lines.append("SAMPLE INSTANCES:")
    report_lines.append("=" * 80)
    
    for split_name in ['train', 'val', 'test']:
        slices = distribution[split_name]['slices']
        if len(slices) == 0:
            report_lines.append(f"\n{split_name.upper()}: No samples")
        else:
            report_lines.append(f"\n{split_name.upper()}: {len(slices)} samples")
            # Show first 5 examples
            for i, slice_info in enumerate(slices[:5]):
                report_lines.append(f"  {i+1}. {slice_info['case']} / slice_{slice_info['slice_idx']:04d}")
            if len(slices) > 5:
                report_lines.append(f"  ... and {len(slices) - 5} more")
    
    report_lines.append("")
    report_lines.append("=" * 80)
    
    # Print and save report
    report_text = '\n'.join(report_lines)
    print("\n" + report_text)
    
    report_path = output_dir / f"{class_name}_distribution_analysis.txt"
    with open(report_path, 'w') as f:
        f.write(report_text)
    logger.info(f"Saved analysis to {report_path}")
    
    # Generate summary JSON
    summary = {
        'class_name': class_name,
        'train': {
            'slices': distribution['train']['count'],
            'cases': len(distribution['train']['cases']),
        },
        'val': {
            'slices': distribution['val']['count'],
            'cases': len(distribution['val']['cases']),
        },
        'test': {
            'slices': distribution['test']['count'],
            'cases': len(distribution['test']['cases']),
        },
        'total_slices': total_slices,
        'total_cases': total_cases,
        'status': 'MISSING_FROM_TEST' if distribution['test']['count'] == 0 else 'PRESENT_IN_TEST',
    }
    
    summary_path = output_dir / f"{class_name}_distribution_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Saved summary to {summary_path}")
    
    return summary


def main(args):
    """Main function."""
    
    data_path = Path(args.data_path)
    output_dir = Path(args.output_dir)
    
    analyze_class_distribution(data_path, args.class_name, output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Analyze class distribution across train/val/test splits"
    )
    
    parser.add_argument(
        '--data_path',
        type=str,
        required=True,
        help='Path to dataset root directory'
    )
    
    parser.add_argument(
        '--class_name',
        type=str,
        required=True,
        help='Class name to analyze'
    )
    
    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help='Output directory'
    )
    
    args = parser.parse_args()
    main(args)