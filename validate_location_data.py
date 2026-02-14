#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
================================================================================
Validation Script for Location Recognition Data (CPU-ONLY VERSION)
================================================================================

This lightweight script validates data without requiring GPU:
1. Data distribution (class balance)
2. Label format consistency (one-hot vs continuous)
3. Label value ranges and statistics
4. Quick sanity checks

Note: This version does NOT extract DINOv3 features (requires GPU)
      But it provides quick insights into the data structure
"""

import json
import logging
from pathlib import Path
from collections import defaultdict

import numpy as np
from tqdm import tqdm

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def analyze_labels_from_json(data_dir):
    """Analyze labels directly from JSON files (no GPU needed)"""
    logger.info("\n" + "="*80)
    logger.info("ANALYSIS: Data Distribution from JSON Labels")
    logger.info("="*80)
    
    data_dir = Path(data_dir)
    case_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    
    # Counters
    onehot_counts = defaultdict(int)
    continuous_counts = defaultdict(int)
    
    onehot_values = []
    continuous_values = []
    
    total_slices = 0
    slices_with_onehot = 0
    slices_with_continuous = 0
    
    logger.info(f"Scanning {len(case_dirs)} cases...")
    
    for case_path in tqdm(case_dirs, desc="Analyzing"):
        labels_path = case_path / "labels.json"
        if not labels_path.exists():
            continue
        
        with open(labels_path, 'r') as f:
            case_labels = json.load(f)
        
        for slice_info in case_labels:
            total_slices += 1
            
            # Analyze one-hot label
            if 'anatomical_location' in slice_info:
                location_onehot = slice_info['anatomical_location']
                location_index = np.argmax(location_onehot)
                onehot_counts[location_index] += 1
                onehot_values.append(location_index)
                slices_with_onehot += 1
            
            # Analyze continuous label
            if 'anatomical_location_continuous' in slice_info:
                continuous_value = float(slice_info['anatomical_location_continuous'])
                continuous_values.append(continuous_value)
                slices_with_continuous += 1
                
                # Convert to discrete
                if continuous_value < 0.333:
                    discrete_label = 0
                elif continuous_value < 0.667:
                    discrete_label = 1
                else:
                    discrete_label = 2
                continuous_counts[discrete_label] += 1
    
    class_names = {0: "Superior", 1: "Middle", 2: "Inferior"}
    
    logger.info(f"\n📊 Total slices found: {total_slices}")
    logger.info(f"   With one-hot labels: {slices_with_onehot}")
    logger.info(f"   With continuous labels: {slices_with_continuous}")
    
    # One-hot distribution
    logger.info("\n📊 One-Hot Label Distribution:")
    total_onehot = sum(onehot_counts.values())
    for class_idx in range(3):
        count = onehot_counts.get(class_idx, 0)
        pct = 100 * count / total_onehot if total_onehot > 0 else 0
        logger.info(f"  {class_names[class_idx]:10s}: {count:6d} ({pct:6.2f}%)")
    logger.info(f"  {'Total':10s}: {total_onehot:6d}")
    
    # Continuous distribution
    logger.info("\n📊 Continuous Label Distribution (discretized):")
    total_continuous = sum(continuous_counts.values())
    for class_idx in range(3):
        count = continuous_counts.get(class_idx, 0)
        pct = 100 * count / total_continuous if total_continuous > 0 else 0
        logger.info(f"  {class_names[class_idx]:10s}: {count:6d} ({pct:6.2f}%)")
    logger.info(f"  {'Total':10s}: {total_continuous:6d}")
    
    # Check consistency
    logger.info("\n🔍 Label Format Consistency:")
    if total_onehot == total_continuous:
        logger.info(f"  ✓ Both formats have same total: {total_onehot}")
    else:
        logger.info(f"  ❌ Mismatch! One-hot: {total_onehot}, Continuous: {total_continuous}")
    
    # Compare distributions
    logger.info("\n📈 Distribution Comparison:")
    max_diff = 0
    for class_idx in range(3):
        onehot_pct = 100 * onehot_counts.get(class_idx, 0) / total_onehot if total_onehot > 0 else 0
        continuous_pct = 100 * continuous_counts.get(class_idx, 0) / total_continuous if total_continuous > 0 else 0
        diff = abs(onehot_pct - continuous_pct)
        max_diff = max(max_diff, diff)
        status = "✓" if diff < 1 else "❌"
        logger.info(f"  {status} {class_names[class_idx]:10s}: One-hot={onehot_pct:6.2f}%, Continuous={continuous_pct:6.2f}% (diff={diff:6.2f}%)")
    
    # Continuous value statistics
    logger.info("\n📊 Continuous Label Value Statistics:")
    continuous_values = np.array(continuous_values)
    logger.info(f"  Mean:   {continuous_values.mean():.6f}")
    logger.info(f"  Std:    {continuous_values.std():.6f}")
    logger.info(f"  Min:    {continuous_values.min():.6f}")
    logger.info(f"  Max:    {continuous_values.max():.6f}")
    logger.info(f"  Median: {np.median(continuous_values):.6f}")
    
    # Quartiles
    logger.info(f"\n  Quartiles:")
    for q in [0.25, 0.5, 0.75]:
        logger.info(f"    {int(q*100)}%: {np.quantile(continuous_values, q):.6f}")
    
    # Key insights
    logger.info("\n" + "="*80)
    logger.info("KEY INSIGHTS:")
    logger.info("="*80)
    
    # Check data balance
    max_pct = max(100 * onehot_counts.get(i, 0) / total_onehot for i in range(3))
    min_pct = min(100 * onehot_counts.get(i, 0) / total_onehot for i in range(3))
    
    if max_pct > 60:
        logger.info(f"⚠️  Data is IMBALANCED: Largest class is {max_pct:.1f}%")
        logger.info(f"   → Random baseline (always predict majority): {max_pct:.1f}%")
        logger.info(f"   → Your initial 34.35% is WORSE than random!")
        logger.info(f"   → This explains why initial accuracy is low")
    else:
        logger.info(f"✓ Data is relatively balanced")
    
    # Check label consistency
    if max_diff < 1:
        logger.info(f"✓ One-hot and continuous labels are CONSISTENT")
    else:
        logger.info(f"❌ One-hot and continuous labels are INCONSISTENT (diff={max_diff:.2f}%)")
    
    # Check continuous value distribution
    if continuous_values.min() >= 0 and continuous_values.max() <= 1:
        logger.info(f"✓ Continuous values are in valid range [0, 1]")
    else:
        logger.info(f"❌ Continuous values OUT of range [0, 1]")
    
    return {
        'onehot_counts': dict(onehot_counts),
        'continuous_counts': dict(continuous_counts),
        'total_onehot': total_onehot,
        'total_continuous': total_continuous,
        'max_class_pct': max_pct,
        'min_class_pct': min_pct,
    }


def compare_with_classification_baseline(insights):
    """Compare with Classification baseline (44.56%)"""
    logger.info("\n" + "="*80)
    logger.info("COMPARISON WITH CLASSIFICATION BASELINE")
    logger.info("="*80)
    
    max_pct = insights['max_class_pct']
    
    logger.info(f"\nClassification Epoch 1 Accuracy: 44.56%")
    logger.info(f"Regression Epoch 1 Accuracy:     34.35%")
    logger.info(f"Difference:                       -10.21%")
    
    logger.info(f"\nRandom baseline (always predict majority class): {max_pct:.2f}%")
    
    if max_pct > 50:
        logger.info(f"\n🔍 Analysis:")
        logger.info(f"   • Classification: 44.56% < Random baseline {max_pct:.2f}%")
        logger.info(f"     → Classification is WORSE than random!")
        logger.info(f"     → This suggests DINOv3 features might NOT contain position info")
        logger.info(f"     → OR the one-hot labels are noisy")
        logger.info(f"\n   • Regression: 34.35% < Random baseline {max_pct:.2f}%")
        logger.info(f"     → Regression is even worse")
        logger.info(f"     → This suggests continuous labels might be different from one-hot")
        logger.info(f"     → OR the conversion (0.333/0.667 boundaries) is wrong")
    else:
        logger.info(f"\n🔍 Analysis:")
        logger.info(f"   • Data is balanced, random baseline ≈ 33%")
        logger.info(f"   • Classification 44.56% > Random 33%")
        logger.info(f"     → DINOv3 features DO contain position info")
        logger.info(f"   • Regression 34.35% ≈ Random 33%")
        logger.info(f"     → Regression is not working well")
        logger.info(f"     → Problem might be in the regression head design")


def main(args):
    logger.info("="*80)
    logger.info("DINOv3 Location Recognition - Data Validation (CPU-Only)")
    logger.info("="*80)
    
    # Analyze labels
    insights = analyze_labels_from_json(Path(args.data_path) / "val")
    
    # Compare with baseline
    compare_with_classification_baseline(insights)
    
    logger.info("\n" + "="*80)
    logger.info("✓ Validation Complete!")
    logger.info("="*80)
    
    logger.info("\n💡 RECOMMENDATIONS:")
    logger.info("   1. Check if one-hot and continuous labels are truly equivalent")
    logger.info("   2. Verify the 0.333/0.667 boundary values for continuous→discrete conversion")
    logger.info("   3. If data is imbalanced, consider using weighted loss or class weights")
    logger.info("   4. Run the GPU version to extract DINOv3 features and check separability")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Validate Location Recognition Data (CPU-Only)")
    
    parser.add_argument(
        '--data_path',
        type=str,
        default='/vol/bitbucket/mz325/totalseg_location_recognition_data/',
        help='Path to the location recognition dataset'
    )
    
    args = parser.parse_args()
    main(args)