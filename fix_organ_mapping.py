#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
====================================================================
Fix Organ Mapping Script
====================================================================

This script compares the organ_mapping.json with actual labels in
the dataset and fixes any mismatches.

Usage:
    python fix_organ_mapping.py \
        --data_path /path/to/dataset \
        --mapping_path /path/to/organ_mapping.json \
        --output_path /path/to/fixed_organ_mapping.json
"""

import argparse
import json
import logging
from pathlib import Path
from collections import Counter
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def find_actual_labels_in_dataset(data_root):
    """
    Find all actual organ labels in the dataset.
    """
    data_root = Path(data_root)
    
    logger.info(f"Scanning dataset at {data_root}...")
    
    actual_labels = Counter()
    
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
                    actual_labels[organ] += 1
    
    return dict(actual_labels)


def compare_and_fix_mapping(mapping_path, actual_labels):
    """
    Compare organ_mapping.json with actual labels and identify mismatches.
    """
    
    logger.info(f"Loading organ_mapping from {mapping_path}...")
    with open(mapping_path, 'r') as f:
        organ_mapping = json.load(f)
    
    mapping_classes = set(organ_mapping.keys())
    actual_classes = set(actual_labels.keys())
    
    logger.info("")
    logger.info("=" * 80)
    logger.info("COMPARISON RESULTS")
    logger.info("=" * 80)
    
    logger.info(f"Classes in mapping: {len(mapping_classes)}")
    logger.info(f"Classes in dataset: {len(actual_classes)}")
    
    # Find mismatches
    in_mapping_not_in_data = mapping_classes - actual_classes
    in_data_not_in_mapping = actual_classes - mapping_classes
    in_both = mapping_classes & actual_classes
    
    logger.info(f"Classes in both: {len(in_both)}")
    logger.info(f"Classes in mapping but NOT in dataset: {len(in_mapping_not_in_data)}")
    logger.info(f"Classes in dataset but NOT in mapping: {len(in_data_not_in_mapping)}")
    
    if in_mapping_not_in_data:
        logger.warning("")
        logger.warning("⚠️  CLASSES IN MAPPING BUT NOT IN DATASET:")
        for class_name in sorted(in_mapping_not_in_data):
            logger.warning(f"  - {class_name}")
    
    if in_data_not_in_mapping:
        logger.warning("")
        logger.warning("⚠️  CLASSES IN DATASET BUT NOT IN MAPPING:")
        for class_name in sorted(in_data_not_in_mapping):
            count = actual_labels[class_name]
            logger.warning(f"  - {class_name}: {count} samples")
    
    logger.info("")
    logger.info("=" * 80)
    
    # Try to find similar names (e.g., vertebra vs vertebrae)
    logger.info("")
    logger.info("LOOKING FOR SIMILAR CLASS NAMES (potential typos):")
    logger.info("=" * 80)
    
    potential_fixes = {}
    
    for mapping_class in in_mapping_not_in_data:
        for data_class in in_data_not_in_mapping:
            # Check if they're similar (e.g., vertebra vs vertebrae)
            if mapping_class.lower() in data_class.lower() or data_class.lower() in mapping_class.lower():
                logger.warning(f"  Potential match: '{mapping_class}' <-> '{data_class}'")
                potential_fixes[mapping_class] = data_class
    
    if not potential_fixes:
        logger.info("  No obvious matches found.")
    
    logger.info("")
    logger.info("=" * 80)
    
    return in_mapping_not_in_data, in_data_not_in_mapping, potential_fixes


def create_fixed_mapping(mapping_path, actual_labels, output_path):
    """
    Create a new organ_mapping.json based on actual dataset labels.
    """
    
    logger.info(f"Creating fixed organ_mapping...")
    
    # Sort actual labels by frequency (descending) and then alphabetically
    sorted_labels = sorted(actual_labels.items(), key=lambda x: (-x[1], x[0]))
    
    # Create new mapping with indices starting from 1
    new_mapping = {label: idx + 1 for idx, (label, _) in enumerate(sorted_labels)}
    
    # Save new mapping
    logger.info(f"Saving fixed mapping to {output_path}...")
    with open(output_path, 'w') as f:
        json.dump(new_mapping, f, indent=2, sort_keys=True)
    
    logger.info(f"✓ Fixed mapping saved with {len(new_mapping)} classes")
    
    return new_mapping


def main(args):
    """Main function."""
    
    data_path = Path(args.data_path)
    mapping_path = Path(args.mapping_path)
    output_path = Path(args.output_path)
    
    # Find actual labels in dataset
    actual_labels = find_actual_labels_in_dataset(data_path)
    
    logger.info(f"Found {len(actual_labels)} unique classes in dataset")
    logger.info("")
    
    # Compare with mapping
    in_mapping_not_in_data, in_data_not_in_mapping, potential_fixes = compare_and_fix_mapping(
        mapping_path, actual_labels
    )
    
    # If there are mismatches, create a fixed mapping
    if in_data_not_in_mapping or in_mapping_not_in_data:
        logger.warning("")
        logger.warning("MISMATCH DETECTED! Creating fixed organ_mapping...")
        logger.warning("")
        
        fixed_mapping = create_fixed_mapping(mapping_path, actual_labels, output_path)
        
        logger.info("")
        logger.info("=" * 80)
        logger.info("NEXT STEPS:")
        logger.info("=" * 80)
        logger.info(f"1. Backup your original mapping:")
        logger.info(f"   cp {mapping_path} {mapping_path}.backup")
        logger.info("")
        logger.info(f"2. Replace with fixed mapping:")
        logger.info(f"   cp {output_path} {mapping_path}")
        logger.info("")
        logger.info(f"3. Re-run your evaluation script to generate correct classification_report.json")
        logger.info("")
    else:
        logger.info("")
        logger.info("✓ No mismatches found! Mapping is correct.")
        logger.info("")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fix organ_mapping.json to match actual dataset labels"
    )
    
    parser.add_argument(
        '--data_path',
        type=str,
        required=True,
        help='Path to dataset root directory'
    )
    
    parser.add_argument(
        '--mapping_path',
        type=str,
        required=True,
        help='Path to organ_mapping.json'
    )
    
    parser.add_argument(
        '--output_path',
        type=str,
        required=True,
        help='Path to save fixed organ_mapping.json'
    )
    
    args = parser.parse_args()
    main(args)