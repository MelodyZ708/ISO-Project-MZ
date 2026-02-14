#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
====================================================================
Professional Dataset Diagnoser (v2)
====================================================================

This script performs a detailed, split-aware health check on the
processed dataset.

It will:
1.  Independently count class occurrences for train, val, and test sets.
2.  Generate a detailed report showing the distribution of each class
    across the splits.
3.  Highlight classes that are missing from the validation or test sets,
    which is critical for proper model evaluation.
4.  Perform a file integrity check for each class.
5.  Provide a clear, evidence-based final diagnosis of the dataset's
    suitability for training and evaluation.
"""

import argparse
import json
import logging
from pathlib import Path
from collections import Counter
import numpy as np
from tqdm import tqdm
import random

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def diagnose_dataset_v2(data_root, task_type):
    """
    Performs a split-aware diagnostic check on the dataset.
    """
    data_root = Path(data_root)
    if not data_root.exists():
        logger.error(f"FATAL: Root data directory not found at: {data_root}")
        return

    logger.info(f"Starting diagnosis (v2) for task '{task_type}' in directory: {data_root}")

    # --- Load class names ---
    if task_type == 'organ_recognition':
        mapping_path = '/vol/bitbucket/mz325/totalseg_organ_recognition_data/organ_mapping.json'
        with open(mapping_path, 'r') as f: mapping = json.load(f)
        class_names = [name for name, _ in sorted(mapping.items(), key=lambda x: x[1])]
    else:
        class_names = ['Superior', 'Middle', 'Inferior']
    
    logger.info(f"Found {len(class_names)} classes for this task.")

    # --- Initialize split-aware counters and samplers ---
    support_counters = {
        'train': Counter(),
        'val': Counter(),
        'test': Counter()
    }
    class_sample_instance = {}

    splits = [d for d in data_root.iterdir() if d.is_dir() and d.name in ['train', 'val', 'test']]
    if not splits:
        logger.error(f"No 'train', 'val', or 'test' subdirectories found in {data_root}")
        return

    # --- Iterate and collect stats for each split ---
    for split_dir in splits:
        split_name = split_dir.name
        logger.info(f"Scanning split: {split_name}...")
        case_dirs = [d for d in split_dir.iterdir() if d.is_dir()]
        
        for case_path in tqdm(case_dirs, desc=f"Processing {split_name}"):
            labels_path = case_path / "labels.json"
            if not labels_path.exists(): continue
            
            with open(labels_path, 'r') as f: case_labels = json.load(f)
            
            for slice_info in case_labels:
                if task_type == 'organ_recognition':
                    if "organs" in slice_info:
                        for organ_name in slice_info["organs"]:
                            support_counters[split_name][organ_name] += 1
                            if organ_name not in class_sample_instance:
                                class_sample_instance[organ_name] = (split_name, case_path.name, slice_info['slice_idx'])
                else: # location_recognition
                    if 'anatomical_location' in slice_info:
                        loc_idx = np.argmax(slice_info['anatomical_location'])
                        loc_name = class_names[loc_idx]
                        support_counters[split_name][loc_name] += 1
                        if loc_name not in class_sample_instance:
                            class_sample_instance[loc_name] = (split_name, case_path.name, slice_info['slice_idx'])

    # --- Analyze and generate the detailed report ---
    logger.info("="*30 + " DETAILED CLASS DISTRIBUTION REPORT " + "="*30)
    
    header = f"{'Class Name':<35} | {'Train':>10} | {'Val':>10} | {'Test':>10} | {'Total':>12} | Notes"
    print(header)
    print("-" * (len(header) + 10))

    missing_in_val = []
    missing_in_test = []

    # Use all discovered classes as the basis for the report
    all_discovered_classes = set()
    for counter in support_counters.values():
        all_discovered_classes.update(counter.keys())

    # Sort classes alphabetically for consistent reporting
    for class_name in sorted(list(all_discovered_classes)):
        train_count = support_counters['train'][class_name]
        val_count = support_counters['val'][class_name]
        test_count = support_counters['test'][class_name]
        total_count = train_count + val_count + test_count
        
        notes = []
        if val_count == 0:
            notes.append("MISSING IN VAL")
            missing_in_val.append(class_name)
        if test_count == 0:
            notes.append("MISSING IN TEST")
            missing_in_test.append(class_name)
            
        note_str = " | ".join(notes)
        print(f"{class_name:<35} | {train_count:>10} | {val_count:>10} | {test_count:>10} | {total_count:>12} | {note_str}")

    print("-" * (len(header) + 10))
    if missing_in_val:
        logger.warning(f"CRITICAL: {len(missing_in_val)} classes have ZERO samples in the validation set. Model performance on these is not measurable during training.")
    if missing_in_test:
        logger.warning(f"CRITICAL: {len(missing_in_test)} classes have ZERO samples in the test set. Final model performance on these cannot be evaluated.")
    
    # --- File Integrity Check (no changes needed here) ---
    logger.info("="*30 + " FILE INTEGRITY DIAGNOSIS " + "="*30)
    failed_files = []
    pbar = tqdm(class_sample_instance.items(), desc="Verifying file integrity")
    for class_name, (split, case, slice_idx) in pbar:
        pbar.set_postfix_str(f"Checking {class_name}")
        npz_path = data_root / split / case / f"slice_{slice_idx:04d}.npz"
        try:
            data = np.load(npz_path)
            if 'image' not in data: failed_files.append((class_name, npz_path, "Key 'image' not in .npz file"))
        except FileNotFoundError:
            failed_files.append((class_name, npz_path, "File not found"))
        except Exception as e:
            failed_files.append((class_name, npz_path, f"General error: {str(e)}"))

    if failed_files:
        logger.error(f"Found {len(failed_files)} issues during file integrity check!")
        for class_name, path, reason in failed_files: logger.error(f"  - Class: {class_name}, Path: {path}, Reason: {reason}")
    else:
        logger.info("Good news: File integrity check passed for all sampled instances!")
        
    # --- Final Diagnosis (v2) ---
    logger.info("="*30 + " FINAL DIAGNOSIS (v2) " + "="*30)
    if not failed_files:
        if missing_in_test:
            logger.error("Conclusion: The dataset is readable, but the DATA SPLIT IS FLAWED.")
            logger.error(f"A total of {len(missing_in_test)} classes are completely absent from the test set.")
            logger.error("This makes it impossible to fairly evaluate the model's true generalization performance on rare classes.")
            logger.error("RECOMMENDATION: Re-split the dataset using stratified sampling to ensure all classes are represented in train, val, and test sets.")
        else:
            logger.info("Conclusion: The data appears to be correctly processed and the split is valid (all classes present in test set).")
    else:
        logger.error("Conclusion: Critical issues were found with file integrity. Please fix these data processing errors first.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Diagnose a processed TotalSegmentator dataset (v2, split-aware).")
    parser.add_argument('--data_root', type=str, required=True, help='Path to the root directory of the processed dataset.')
    parser.add_argument('--task_type', type=str, required=True, choices=['organ_recognition', 'location_recognition'])
    args = parser.parse_args()
    diagnose_dataset_v2(args.data_root, args.task_type)
