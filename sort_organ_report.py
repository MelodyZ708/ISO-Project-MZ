#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
====================================================================
Generate Sorted Classification Report with Dataset Statistics (v3)
====================================================================

This script combines the classification_report.json with dataset statistics.

Key insight: The classification_report already contains test support.
We only need to count train/val from the dataset, then use report's test support.

Usage:
    python generate_sorted_report_v3.py \
        --report_json /path/to/classification_report.json \
        --data_root /path/to/dataset \
        --task_type organ_recognition \
        --output_txt /path/to/output_report.txt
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


def count_train_val_support(data_root, task_type):
    """
    Count train/val support for each class from the dataset.
    We don't count test because that's already in the classification report.
    
    Returns:
        dict: {class_name: {'train': count, 'val': count}}
    """
    data_root = Path(data_root)
    
    # Initialize counters for train and val only
    support_counters = {
        'train': Counter(),
        'val': Counter(),
    }
    
    splits = [d for d in data_root.iterdir() if d.is_dir() and d.name in ['train', 'val']]
    if not splits:
        logger.error(f"No 'train' or 'val' subdirectories found in {data_root}")
        return {}
    
    # Iterate and collect stats for train and val splits
    for split_dir in splits:
        split_name = split_dir.name
        logger.info(f"Counting samples in {split_name} split...")
        case_dirs = [d for d in split_dir.iterdir() if d.is_dir()]
        
        for case_path in tqdm(case_dirs, desc=f"Processing {split_name}"):
            labels_path = case_path / "labels.json"
            if not labels_path.exists():
                continue
            
            with open(labels_path, 'r') as f:
                case_labels = json.load(f)
            
            for slice_info in case_labels:
                if task_type == 'organ_recognition':
                    if "organs" in slice_info:
                        for organ_name in slice_info["organs"]:
                            support_counters[split_name][organ_name] += 1
                else:  # location_recognition
                    if 'anatomical_location' in slice_info:
                        loc_idx = np.argmax(slice_info['anatomical_location'])
                        # For location_recognition, we need class names
                        class_names = ['Superior', 'Middle', 'Inferior']
                        loc_name = class_names[loc_idx] if loc_idx < len(class_names) else None
                        if loc_name:
                            support_counters[split_name][loc_name] += 1
    
    # Convert to dictionary format with only discovered classes
    class_support = {}
    all_classes = set()
    for counter in support_counters.values():
        all_classes.update(counter.keys())
    
    for class_name in all_classes:
        class_support[class_name] = {
            'train': support_counters['train'].get(class_name, 0),
            'val': support_counters['val'].get(class_name, 0),
        }
    
    return class_support


def generate_sorted_report(report_json_path, train_val_support, output_txt_path):
    """
    Generate a sorted classification report with dataset statistics.
    """
    
    logger.info(f"Reading classification report from {report_json_path}")
    with open(report_json_path, 'r') as f:
        report = json.load(f)
    
    # Extract class metrics and sort by F1-score
    class_metrics = []
    for class_name, metrics in report.items():
        if isinstance(metrics, dict) and 'f1-score' in metrics:
            # Get train/val from dataset count, test from report
            support_data = train_val_support.get(class_name, {'train': 0, 'val': 0})
            test_support = int(metrics.get('support', 0))
            
            class_metrics.append({
                'class_name': class_name,
                'precision': metrics.get('precision', 0),
                'recall': metrics.get('recall', 0),
                'f1_score': metrics.get('f1-score', 0),
                'train_support': support_data.get('train', 0),
                'val_support': support_data.get('val', 0),
                'test_support': test_support,
                'total_support': support_data.get('train', 0) + support_data.get('val', 0) + test_support,
            })
    
    # Sort by F1-score in descending order
    class_metrics.sort(key=lambda x: x['f1_score'], reverse=True)
    
    # Generate report
    report_lines = []
    report_lines.append("=" * 140)
    report_lines.append("CLASSIFICATION REPORT - SORTED BY F1-SCORE (DESCENDING)")
    report_lines.append("=" * 140)
    report_lines.append("")
    
    report_lines.append(
        f"{'Rank':<6} {'Class Name':<30} {'F1-Score':<12} {'Precision':<12} {'Recall':<12} "
        f"{'Train':<10} {'Val':<10} {'Test':<10} {'Total':<10}"
    )
    report_lines.append("-" * 140)
    
    for rank, metrics in enumerate(class_metrics, 1):
        report_lines.append(
            f"{rank:<6} "
            f"{metrics['class_name']:<30} "
            f"{metrics['f1_score']:<12.4f} "
            f"{metrics['precision']:<12.4f} "
            f"{metrics['recall']:<12.4f} "
            f"{metrics['train_support']:<10} "
            f"{metrics['val_support']:<10} "
            f"{metrics['test_support']:<10} "
            f"{metrics['total_support']:<10}"
        )
    
    report_lines.append("")
    report_lines.append("=" * 140)
    report_lines.append("SUMMARY STATISTICS")
    report_lines.append("=" * 140)
    
    # Calculate summary statistics
    total_classes = len(class_metrics)
    avg_f1 = sum(m['f1_score'] for m in class_metrics) / total_classes if total_classes > 0 else 0
    avg_precision = sum(m['precision'] for m in class_metrics) / total_classes if total_classes > 0 else 0
    avg_recall = sum(m['recall'] for m in class_metrics) / total_classes if total_classes > 0 else 0
    
    total_train = sum(m['train_support'] for m in class_metrics)
    total_val = sum(m['val_support'] for m in class_metrics)
    total_test = sum(m['test_support'] for m in class_metrics)
    total_all = total_train + total_val + total_test
    
    report_lines.append(f"Total Classes: {total_classes}")
    report_lines.append(f"Average F1-Score: {avg_f1:.4f}")
    report_lines.append(f"Average Precision: {avg_precision:.4f}")
    report_lines.append(f"Average Recall: {avg_recall:.4f}")
    report_lines.append("")
    report_lines.append(f"Total Training Support: {total_train:,}")
    report_lines.append(f"Total Validation Support: {total_val:,}")
    report_lines.append(f"Total Test Support: {total_test:,}")
    report_lines.append(f"Total Support (All Splits): {total_all:,}")
    report_lines.append("")
    
    # Top and bottom performers
    report_lines.append("=" * 140)
    report_lines.append("TOP 10 BEST PERFORMING CLASSES (by F1-Score)")
    report_lines.append("=" * 140)
    for i, metrics in enumerate(class_metrics[:10], 1):
        report_lines.append(
            f"{i:2d}. {metrics['class_name']:<28} "
            f"F1: {metrics['f1_score']:.4f} | "
            f"Precision: {metrics['precision']:.4f} | "
            f"Recall: {metrics['recall']:.4f} | "
            f"Train: {metrics['train_support']:>8} | "
            f"Val: {metrics['val_support']:>8} | "
            f"Test: {metrics['test_support']:>8}"
        )
    
    report_lines.append("")
    report_lines.append("=" * 140)
    report_lines.append("TOP 10 WORST PERFORMING CLASSES (by F1-Score)")
    report_lines.append("=" * 140)
    for i, metrics in enumerate(class_metrics[-10:], 1):
        report_lines.append(
            f"{i:2d}. {metrics['class_name']:<28} "
            f"F1: {metrics['f1_score']:.4f} | "
            f"Precision: {metrics['precision']:.4f} | "
            f"Recall: {metrics['recall']:.4f} | "
            f"Train: {metrics['train_support']:>8} | "
            f"Val: {metrics['val_support']:>8} | "
            f"Test: {metrics['test_support']:>8}"
        )
    
    report_lines.append("")
    report_lines.append("=" * 140)
    
    # Write to file
    report_text = '\n'.join(report_lines)
    logger.info(f"Writing report to {output_txt_path}")
    with open(output_txt_path, 'w') as f:
        f.write(report_text)
    
    # Also print to console
    print("\n" + report_text)
    logger.info(f"Report saved to {output_txt_path}")


def main(args):
    """Main function."""
    
    report_json_path = Path(args.report_json)
    data_root = Path(args.data_root)
    output_txt_path = Path(args.output_txt)
    
    # Ensure output directory exists
    output_txt_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Count train/val support from dataset
    logger.info("Counting train/val support from dataset...")
    train_val_support = count_train_val_support(data_root, args.task_type)
    logger.info(f"Found {len(train_val_support)} classes with train/val data")
    
    # Generate sorted report
    generate_sorted_report(report_json_path, train_val_support, output_txt_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate sorted classification report with dataset statistics (v3)"
    )
    
    parser.add_argument(
        '--report_json',
        type=str,
        required=True,
        help='Path to classification_report.json file'
    )
    
    parser.add_argument(
        '--data_root',
        type=str,
        required=True,
        help='Path to dataset root directory (containing train/val/test splits)'
    )
    
    parser.add_argument(
        '--task_type',
        type=str,
        required=True,
        choices=['organ_recognition', 'location_recognition'],
        help='Task type'
    )
    
    parser.add_argument(
        '--output_txt',
        type=str,
        required=True,
        help='Path to output .txt file'
    )
    
    args = parser.parse_args()
    main(args)

