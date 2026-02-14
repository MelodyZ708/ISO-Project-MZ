#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
====================================================================
Generate Sorted Classification Report with Dataset Statistics
====================================================================

This script reads the classification_report.json file and generates
a sorted report by F1-score, including dataset statistics for each class.

Usage:
    python generate_sorted_report.py \
        --report_json /path/to/classification_report.json \
        --data_path /path/to/dataset \
        --output_txt /path/to/output_report.txt
"""

import argparse
import json
import logging
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def count_class_samples_in_dataset(data_path, class_names, organ_mapping):
    """
    Count the number of samples for each class in train/val/test splits.
    
    Returns:
        dict: {class_name: {'train': count, 'val': count, 'test': count}}
    """
    class_counts = {class_name: {'train': 0, 'val': 0, 'test': 0} for class_name in class_names}
    
    data_path = Path(data_path)
    
    for split in ['train', 'val', 'test']:
        split_path = data_path / split
        if not split_path.exists():
            logger.warning(f"Split path not found: {split_path}")
            continue
        
        logger.info(f"Counting samples in {split} split...")
        
        case_dirs = sorted([d for d in split_path.iterdir() if d.is_dir()])
        for case_path in tqdm(case_dirs, desc=f"Processing {split}"):
            labels_path = case_path / "labels.json"
            if not labels_path.exists():
                continue
            
            with open(labels_path, 'r') as f:
                case_labels = json.load(f)
            
            for slice_info in case_labels:
                organs_in_slice = slice_info.get("organs", [])
                for organ_name in organs_in_slice:
                    if organ_name in organ_mapping:
                        class_counts[organ_name][split] += 1
    
    return class_counts


def generate_sorted_report(report_json_path, class_counts, output_txt_path):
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
            class_metrics.append({
                'class_name': class_name,
                'precision': metrics.get('precision', 0),
                'recall': metrics.get('recall', 0),
                'f1_score': metrics.get('f1-score', 0),
                'support': metrics.get('support', 0),
                'train_count': class_counts.get(class_name, {}).get('train', 0),
                'val_count': class_counts.get(class_name, {}).get('val', 0),
                'test_count': class_counts.get(class_name, {}).get('test', 0),
            })
    
    # Sort by F1-score in descending order
    class_metrics.sort(key=lambda x: x['f1_score'], reverse=True)
    
    # Generate report
    report_lines = []
    report_lines.append("=" * 120)
    report_lines.append("CLASSIFICATION REPORT - SORTED BY F1-SCORE (DESCENDING)")
    report_lines.append("=" * 120)
    report_lines.append("")
    
    report_lines.append(f"{'Rank':<6} {'Class Name':<30} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Test Support':<14} {'Train':<8} {'Val':<8} {'Test':<8}")
    report_lines.append("-" * 120)
    
    for rank, metrics in enumerate(class_metrics, 1):
        report_lines.append(
            f"{rank:<6} "
            f"{metrics['class_name']:<30} "
            f"{metrics['precision']:<12.4f} "
            f"{metrics['recall']:<12.4f} "
            f"{metrics['f1_score']:<12.4f} "
            f"{int(metrics['support']):<14} "
            f"{metrics['train_count']:<8} "
            f"{metrics['val_count']:<8} "
            f"{metrics['test_count']:<8}"
        )
    
    report_lines.append("")
    report_lines.append("=" * 120)
    report_lines.append("SUMMARY STATISTICS")
    report_lines.append("=" * 120)
    
    # Calculate summary statistics
    total_classes = len(class_metrics)
    avg_f1 = sum(m['f1_score'] for m in class_metrics) / total_classes if total_classes > 0 else 0
    avg_precision = sum(m['precision'] for m in class_metrics) / total_classes if total_classes > 0 else 0
    avg_recall = sum(m['recall'] for m in class_metrics) / total_classes if total_classes > 0 else 0
    
    total_train = sum(m['train_count'] for m in class_metrics)
    total_val = sum(m['val_count'] for m in class_metrics)
    total_test = sum(m['test_count'] for m in class_metrics)
    
    report_lines.append(f"Total Classes: {total_classes}")
    report_lines.append(f"Average F1-Score: {avg_f1:.4f}")
    report_lines.append(f"Average Precision: {avg_precision:.4f}")
    report_lines.append(f"Average Recall: {avg_recall:.4f}")
    report_lines.append("")
    report_lines.append(f"Total Training Samples (sum of class counts): {total_train}")
    report_lines.append(f"Total Validation Samples (sum of class counts): {total_val}")
    report_lines.append(f"Total Test Samples (sum of class counts): {total_test}")
    report_lines.append("")
    
    # Top and bottom performers
    report_lines.append("=" * 120)
    report_lines.append("TOP 10 BEST PERFORMING CLASSES (by F1-Score)")
    report_lines.append("=" * 120)
    for i, metrics in enumerate(class_metrics[:10], 1):
        report_lines.append(
            f"{i}. {metrics['class_name']:<30} "
            f"F1: {metrics['f1_score']:.4f} | "
            f"Precision: {metrics['precision']:.4f} | "
            f"Recall: {metrics['recall']:.4f} | "
            f"Test Support: {int(metrics['support'])}"
        )
    
    report_lines.append("")
    report_lines.append("=" * 120)
    report_lines.append("TOP 10 WORST PERFORMING CLASSES (by F1-Score)")
    report_lines.append("=" * 120)
    for i, metrics in enumerate(class_metrics[-10:], 1):
        report_lines.append(
            f"{i}. {metrics['class_name']:<30} "
            f"F1: {metrics['f1_score']:.4f} | "
            f"Precision: {metrics['precision']:.4f} | "
            f"Recall: {metrics['recall']:.4f} | "
            f"Test Support: {int(metrics['support'])}"
        )
    
    report_lines.append("")
    report_lines.append("=" * 120)
    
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
    data_path = Path(args.data_path)
    output_txt_path = Path(args.output_txt)
    
    # Ensure output directory exists
    output_txt_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Load organ mapping
    organ_mapping_path = data_path.parent / "organ_mapping.json"
    if not organ_mapping_path.exists():
        logger.warning(f"Organ mapping not found at {organ_mapping_path}. Using class names from report.")
        organ_mapping = {}
    else:
        with open(organ_mapping_path, 'r') as f:
            organ_mapping = json.load(f)
    
    # Get class names from organ mapping
    class_names = [name for name, _ in sorted(organ_mapping.items(), key=lambda x: x[1])] if organ_mapping else []
    
    # Count samples in dataset
    logger.info("Counting samples in dataset...")
    class_counts = count_class_samples_in_dataset(data_path, class_names, organ_mapping)
    
    # Generate sorted report
    generate_sorted_report(report_json_path, class_counts, output_txt_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate sorted classification report with dataset statistics"
    )
    
    parser.add_argument(
        '--report_json',
        type=str,
        required=True,
        help='Path to classification_report.json file'
    )
    
    parser.add_argument(
        '--data_path',
        type=str,
        required=True,
        help='Path to dataset root directory (containing train/val/test splits)'
    )
    
    parser.add_argument(
        '--output_txt',
        type=str,
        required=True,
        help='Path to output .txt file'
    )
    
    args = parser.parse_args()
    main(args)