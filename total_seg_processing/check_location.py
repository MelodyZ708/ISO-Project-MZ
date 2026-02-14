#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
================================================================
Unified Dataset Verification Script
================================================================

This script performs a comprehensive verification of the newly created
dataset for the anatomical location recognition task.

It runs three main checks:
1.  **Structure Check**: Compares file and directory counts between the
    source and target datasets to ensure a complete copy.
2.  **Content Check**: Randomly samples a `labels.json` file and verifies
    that the `anatomical_location` key has been added.
3.  **Logic Check**: Analyzes the sampled `labels.json` to ensure the
    slice indices for 'Superior', 'Middle', and 'Inferior' labels
    are in the correct sequential order.

Usage:
    python verify_dataset.py
"""

import os
import json
import random
import argparse
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    force=True
)
logger = logging.getLogger(__name__)


class DatasetVerifier:
    def __init__(self, source_dir, target_dir):
        self.source_dir = Path(source_dir)
        self.target_dir = Path(target_dir)
        self.verification_passed = True

    def _run_command(self, command):
        """Helper to run a shell command and return its output."""
        return os.popen(command).read().strip()

    def check_structure(self):
        """1. Compares file and directory counts."""
        logger.info("--- 1. Starting Structure Check ---")
        
        if not self.source_dir.exists() or not self.target_dir.exists():
            logger.error("Source or target directory does not exist.")
            self.verification_passed = False
            return

        source_files = self._run_command(f"find {self.source_dir} -type f | wc -l")
        target_files = self._run_command(f"find {self.target_dir} -type f | wc -l")
        
        source_dirs = self._run_command(f"find {self.source_dir} -type d | wc -l")
        target_dirs = self._run_command(f"find {self.target_dir} -type d | wc -l")

        logger.info(f"Source Dataset: {source_files} files, {source_dirs} directories.")
        logger.info(f"Target Dataset: {target_files} files, {target_dirs} directories.")

        if source_files == target_files and source_dirs == target_dirs:
            logger.info("✅ PASS: File and directory counts match.")
        else:
            logger.error("❌ FAIL: File or directory counts do NOT match.")
            self.verification_passed = False
        logger.info("-" * 35 + "\n")

    def check_content(self):
        """2. Randomly samples a labels.json and checks for the new key."""
        logger.info("--- 2. Starting Content Check (Random Sample) ---")
        
        all_labels_files = list(self.target_dir.glob('**/*labels.json'))
        if not all_labels_files:
            logger.error("❌ FAIL: No 'labels.json' files found in the target directory.")
            self.verification_passed = False
            return None

        # Select a random file for inspection
        sample_file = random.choice(all_labels_files)
        logger.info(f"Sampling file: {sample_file}")

        with open(sample_file, 'r') as f:
            data = json.load(f)

        if not data:
            logger.error(f"❌ FAIL: Sample file '{sample_file}' is empty.")
            self.verification_passed = False
            return None

        first_record = data[0]
        if 'anatomical_location' in first_record:
            logger.info("✅ PASS: 'anatomical_location' key found in the first record.")
            logger.info("Sample record:")
            # Pretty print the sample record
            print(json.dumps(first_record, indent=2))
        else:
            logger.error("❌ FAIL: 'anatomical_location' key is MISSING.")
            self.verification_passed = False
        
        logger.info("-" * 35 + "\n")
        return sample_file # Return for the next check

    def check_logic(self, sample_file):
        """3. Checks the sequential logic of location labels."""
        logger.info("--- 3. Starting Logic Check ---")
        
        if sample_file is None:
            logger.warning("Skipping logic check because no sample file was provided.")
            return

        logger.info(f"Analyzing logic for file: {sample_file}")
        with open(sample_file, 'r') as f:
            data = json.load(f)

        locations = {}
        for slice_info in data:
            idx = slice_info['slice_idx']
            # Ensure the key exists before trying to access it
            if 'anatomical_location' not in slice_info:
                continue
            loc = tuple(slice_info['anatomical_location'])
            if loc not in locations:
                locations[loc] = []
            locations[loc].append(idx)

        if not locations:
            logger.error("❌ FAIL: Could not find any 'anatomical_location' labels to analyze.")
            self.verification_passed = False
            return

        # Print summary
        for loc, indices in sorted(locations.items()):
            loc_str = "Unknown"
            if loc == (1, 0, 0): loc_str = "Superior (上)"
            elif loc == (0, 1, 0): loc_str = "Middle   (中)"
            elif loc == (0, 0, 1): loc_str = "Inferior (下)"
            
            logger.info(f"Found label {loc_str} {loc} in {len(indices)} slices (indices {min(indices)}-{max(indices)}).")

        # Perform logic check
        logic_ok = True
        if (1,0,0) in locations and (0,1,0) in locations:
            if max(locations[(1,0,0)]) >= min(locations[(0,1,0)]):
                logger.error("❌ FAIL: Logic Error! 'Superior' slice indices overlap with or come after 'Middle'.")
                logic_ok = False
        
        if (0,1,0) in locations and (0,0,1) in locations:
            if max(locations[(0,1,0)]) >= min(locations[(0,0,1)]):
                logger.error("❌ FAIL: Logic Error! 'Middle' slice indices overlap with or come after 'Inferior'.")
                logic_ok = False
        
        if logic_ok:
            logger.info("✅ PASS: Slice index order for Superior -> Middle -> Inferior is correct.")
        else:
            self.verification_passed = False
            
        logger.info("-" * 35 + "\n")

    def run_all_checks(self):
        """Runs all verification steps in sequence."""
        logger.info("==============================================")
        logger.info("= Starting Unified Dataset Verification      =")
        logger.info("==============================================\n")
        
        self.check_structure()
        sample_file_for_logic_check = self.check_content()
        self.check_logic(sample_file_for_logic_check)

        logger.info("==============================================")
        logger.info("= Verification Summary                     =")
        logger.info("==============================================")
        if self.verification_passed:
            logger.info("\n🎉 ✅ ALL CHECKS PASSED! The new dataset is ready for Task 2. 🎉\n")
        else:
            logger.error("\n🔥 ❌ VERIFICATION FAILED! Please review the errors above. 🔥\n")


def main():
    parser = argparse.ArgumentParser(description='Verify the newly created dataset for anatomical location task.')
    
    parser.add_argument('--source_dir', default='/vol/bitbucket/mz325/totalseg_organ_recognition_data/',
                        help='Directory of the source organ recognition dataset.')
    parser.add_argument('--target_dir', default='/vol/bitbucket/mz325/totalseg_location_recognition_data/',
                        help='Directory of the new, location-labeled dataset to be verified.')
    
    args = parser.parse_args()

    verifier = DatasetVerifier(source_dir=args.source_dir, target_dir=args.target_dir)
    verifier.run_all_checks()


if __name__ == '__main__':
    main()
