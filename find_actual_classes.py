#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
====================================================================
Find Actual Classes in Dataset
====================================================================

This script finds all classes that actually exist in the dataset
and compares them with the classification_report.json.

Usage:
    python find_actual_classes.py \
        --data_path /path/to/dataset \
        --report_json /path/to/classification_report.json \
        --output_dir /path/to/output
"""

import argparse
import json
import logging
from pathlib import Path
from collections import Counter
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def find_actual_classes(data_root):
    """
    Find all classes that actually exist in the dataset.
    """
    
    data_root = Path(data_root)
    
    logger.info(f"Scanning dataset at {data_root}...")
    
    # Counter for all classes found
    class_counter = Counter()
    class_instances = {}  # {class_name: [case/slice_idx, ...]}
    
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
                for organ in organs:
                    class_counter[organ] += 1
                    if organ not in class_instances:
                        class_instances[organ] = []
                    class_instances[organ].append(f"{case_path.name}/slice_{slice_info['slice_idx']:04d}")
    
    return dict(class_counter), class_instances


def main(args):
    """Main function."""
    
    data_path = Path(args.data_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find actual classes in dataset
    logger.info("Finding actual classes in dataset...")
    actual_classes, class_instances = find_actual_classes(data_path)
    
    logger.info(f"Found {len(actual_classes)} unique classes in dataset")
    
    # Load classification report
    logger.info(f"Loading classification report from {args.report_json}...")
    with open(args.report_json, 'r') as f:
        report = json.load(f)
    
    report_classes = set(k for k, v in report.items() if isinstance(v, dict) and 'f1-score' in v)
    logger.info(f"Found {len(report_classes)} classes in classification report")
    
    # Compare
    actual_set = set(actual_classes.keys())
    report_set = report_classes
    
    in_report_not_in_data = report_set - actual_set
    in_data_not_in_report = actual_set - report_set
    in_both = actual_set & report_set
    
    # Generate report
    report_lines = []
    report_lines.append("=" * 100)
    report_lines.append("CLASS COMPARISON: DATASET vs CLASSIFICATION REPORT")
    report_lines.append("=" * 100)
    report_lines.append("")
    
    report_lines.append("SUMMARY:")
    report_lines.append(f"  Classes in dataset: {len(actual_set)}")
    report_lines.append(f"  Classes in report: {len(report_set)}")
    report_lines.append(f"  Classes in both: {len(in_both)}")
    report_lines.append(f"  Classes in report but NOT in dataset: {len(in_report_not_in_data)}")
    report_lines.append(f"  Classes in dataset but NOT in report: {len(in_data_not_in_report)}")
    report_lines.append("")
    
    if in_report_not_in_data:
        report_lines.append("=" * 100)
        report_lines.append("⚠️  CLASSES IN REPORT BUT NOT IN DATASET (These will have 0 samples):")
        report_lines.append("=" * 100)
        for class_name in sorted(in_report_not_in_data):
            report_lines.append(f"  - {class_name}")
        report_lines.append("")
    
    if in_data_not_in_report:
        report_lines.append("=" * 100)
        report_lines.append("⚠️  CLASSES IN DATASET BUT NOT IN REPORT:")
        report_lines.append("=" * 100)
        for class_name in sorted(in_data_not_in_report):
            count = actual_classes[class_name]
            report_lines.append(f"  - {class_name}: {count} samples")
        report_lines.append("")
    
    report_lines.append("=" * 100)
    report_lines.append("ALL CLASSES IN DATASET (sorted by frequency):")
    report_lines.append("=" * 100)
    
    sorted_classes = sorted(actual_classes.items(), key=lambda x: x[1], reverse=True)
    for class_name, count in sorted_classes:
        in_report = "✓" if class_name in report_set else "✗"
        report_lines.append(f"  [{in_report}] {class_name:<40} {count:>8} samples")
    
    report_lines.append("")
    report_lines.append("=" * 100)
    report_lines.append("ALL CLASSES IN CLASSIFICATION REPORT (sorted by F1-score):")
    report_lines.append("=" * 100)
    
    report_sorted = sorted(report.items(), 
                          key=lambda x: x[1].get('f1-score', 0) if isinstance(x[1], dict) else 0,
                          reverse=True)
    
    for class_name, metrics in report_sorted:
        if not isinstance(metrics, dict) or 'f1-score' not in metrics:
            continue
        
        in_data = "✓" if class_name in actual_set else "✗"
        f1 = metrics.get('f1-score', 0)
        support = metrics.get('support', 0)
        report_lines.append(f"  [{in_data}] {class_name:<40} F1: {f1:.4f} | Support: {int(support):>6}")
    
    report_lines.append("")
    report_lines.append("=" * 100)
    
    # Print and save report
    report_text = '\n'.join(report_lines)
    print("\n" + report_text)
    
    report_path = output_dir / "class_comparison_report.txt"
    with open(report_path, 'w') as f:
        f.write(report_text)
    logger.info(f"Saved report to {report_path}")
    
    # Save JSON summary
    summary = {
        'total_classes_in_dataset': len(actual_set),
        'total_classes_in_report': len(report_set),
        'classes_in_both': len(in_both),
        'classes_in_report_not_in_data': sorted(list(in_report_not_in_data)),
        'classes_in_data_not_in_report': sorted(list(in_data_not_in_report)),
        'all_dataset_classes': sorted(list(actual_set)),
        'all_report_classes': sorted(list(report_set)),
    }
    
    summary_path = output_dir / "class_comparison_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Saved summary to {summary_path}")
    
    logger.info("")
    logger.info("=" * 100)
    if in_report_not_in_data:
        logger.warning(f"FOUND {len(in_report_not_in_data)} CLASSES IN REPORT BUT NOT IN DATASET!")
        logger.warning("These classes will have 0 samples and cannot be evaluated properly.")
    if in_data_not_in_report:
        logger.warning(f"FOUND {len(in_data_not_in_report)} CLASSES IN DATASET BUT NOT IN REPORT!")
    logger.info("=" * 100)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Find actual classes in dataset and compare with classification report"
    )
    
    parser.add_argument(
        '--data_path',
        type=str,
        required=True,
        help='Path to dataset root directory'
    )
    
    parser.add_argument(
        '--report_json',
        type=str,
        required=True,
        help='Path to classification_report.json'
    )
    
    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help='Output directory'
    )
    
    args = parser.parse_args()
    main(args)