#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
================================================================
Anatomical Location Label Generator for DINOv3 Task 2
================================================================

This script prepares data for the anatomical location recognition task.
It performs the following steps:
1. Safely copies the existing organ recognition dataset to a new directory.
2. Iterates through each case in the new dataset.
3. For each 2D slice, it calculates its relative position within the 3D volume.
4. Adds a new 'anatomical_location' multi-label to the 'labels.json' file.

The location label is a 6-element vector representing three axes:
- Axis 1 (Superior/Middle/Inferior): [sup, mid_si, inf]
- Axis 2 (Anterior/Middle/Posterior): [ant, mid_ap, post]
- Axis 3 (Left/Middle/Right): [left, mid_lr, right]

This script is designed to be run once to prepare the data for Task 2.
"""

import os
import json
import shutil
import argparse
import numpy as np
import nibabel as nib
from pathlib import Path
from tqdm import tqdm
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class LocationLabelGenerator:
    """
    Generates anatomical location labels for a pre-processed 2D slice dataset.
    """
    def __init__(self, source_dir, original_ct_dir, output_dir):
        """
        Initializes the generator.

        Args:
            source_dir (str): The directory of the pre-processed organ recognition dataset.
            original_ct_dir (str): The root directory of the original TotalSegmentator data,
                                   needed to get the full 3D volume dimensions.
            output_dir (str): The new directory where the location-labeled dataset will be created.
        """
        self.source_dir = Path(source_dir)
        self.original_ct_dir = Path(original_ct_dir)
        self.output_dir = Path(output_dir)

    def _copy_source_dataset(self):
        """
        Safely copies the source dataset to the new output directory.
        If the output directory already exists, it will be removed and recreated.
        """
        if self.output_dir.exists():
            logger.warning(f"Output directory {self.output_dir} already exists. It will be removed.")
            shutil.rmtree(self.output_dir)
        
        logger.info(f"Copying dataset from {self.source_dir} to {self.output_dir}...")
        shutil.copytree(self.source_dir, self.output_dir)
        logger.info("Dataset copy complete.")

    def _get_volume_dimensions(self, case_id):
        """
        Loads the original CT volume to get its dimensions.
        
        Returns:
            A tuple of (width, height, depth) or None if not found.
        """
        ct_file = self.original_ct_dir / case_id / 'ct.nii.gz'
        if not ct_file.exists():
            logger.warning(f"Original CT file not found for {case_id} at {ct_file}")
            return None
        
        try:
            ct_img = nib.load(ct_file)
            return ct_img.shape
        except Exception as e:
            logger.error(f"Failed to load dimensions for {case_id}: {e}")
            return None

    def _calculate_location_label(self, slice_idx, axis_size):
        """
        Calculates a 3-element one-hot vector for a single axis based on relative position.
        Divides the axis into three equal parts: 0-33.3%, 33.3%-66.7%, 66.7%-100%.
        """
        relative_position = slice_idx / (axis_size - 1) if axis_size > 1 else 0.5
        label = [0, 0, 0]
        if relative_position < 0.333:
            label[0] = 1  # First third
        elif relative_position < 0.667:
            label[1] = 1  # Middle third
        else:
            label[2] = 1  # Last third
        return label

    def process_dataset(self):
        """
        Main processing loop that copies the dataset and adds location labels.
        """
        self._copy_source_dataset()

        logger.info("Starting to add anatomical location labels...")
        
        # Iterate through train, val, test splits
        for split in ['train', 'val', 'test']:
            split_dir = self.output_dir / split
            if not split_dir.is_dir():
                continue

            case_ids = [d.name for d in split_dir.iterdir() if d.is_dir()]
            
            for case_id in tqdm(case_ids, desc=f"Processing {split} split"):
                case_dir = split_dir / case_id
                labels_path = case_dir / 'labels.json'

                if not labels_path.exists():
                    logger.warning(f"labels.json not found for {case_id}, skipping.")
                    continue

                # Get the dimensions of the original 3D CT volume
                dims = self._get_volume_dimensions(case_id)
                if dims is None:
                    logger.warning(f"Could not get dimensions for {case_id}, skipping.")
                    continue
                
                width, height, depth = dims # Corresponds to (X, Y, Z) axes

                with open(labels_path, 'r') as f:
                    labels_data = json.load(f)

                updated_labels_data = []
                for slice_info in labels_data:
                    slice_idx_z = slice_info['slice_idx']
                    
                    # We assume the slices are along the Z-axis (Superior-Inferior)
                    # For X (Left-Right) and Y (Anterior-Posterior), we don't have slice-wise info,
                    # so we will label the entire volume as 'middle' for these axes as a placeholder.
                    # This is a limitation of using 2D slices without full 3D context for all axes.
                    
                    # Axis 1: Superior-Inferior (based on Z-axis slice index)
                    si_label = self._calculate_location_label(slice_idx_z, depth)
                    
                    # Axis 2: Anterior-Posterior (Y-axis) - Placeholder
                    # Since we are looking at a full slice, it spans the whole AP/LR range.
                    # A simple starting point is to label all as 'middle'.
                    ap_label = [0, 1, 0] 
                    
                    # Axis 3: Left-Right (X-axis) - Placeholder
                    lr_label = [0, 1, 0]

                    # Combine into a single 9-element vector for clarity
                    # [sup, mid_si, inf, ant, mid_ap, post, left, mid_lr, right]
                    # For this version, we simplify to a 3-element label for the main axis
                    # and acknowledge the limitation.
                    # Let's create a 3-element label for the primary (Z) axis.
                    # New proposal: A 3-element label [sup, mid, inf]
                    
                    # *** FINAL PROPOSAL based on our discussion ***
                    # 6-element multi-label: [sup, mid_si, inf, left, mid_lr, right]
                    # We will simplify and only provide meaningful labels for the Superior-Inferior axis.
                    # The Left-Right axis is more complex from a single slice.
                    # Let's stick to the most reliable signal: the Z-axis position.
                    
                    # Let's generate a 3-element label for the Z-axis (Superior-Inferior)
                    # [is_superior, is_middle, is_inferior]
                    location_label = self._calculate_location_label(slice_idx_z, depth)

                    slice_info['anatomical_location'] = location_label
                    updated_labels_data.append(slice_info)

                # Write the updated data back to the JSON file
                with open(labels_path, 'w') as f:
                    json.dump(updated_labels_data, f, indent=2)

        logger.info("✅ Successfully added anatomical location labels to the new dataset.")


def main():
    parser = argparse.ArgumentParser(description='Generate anatomical location labels for a pre-processed dataset.')
    
    parser.add_argument('--source_dir', default='/vol/bitbucket/mz325/totalseg_organ_recognition_data/',
                        help='Directory of the source organ recognition dataset.')
    parser.add_argument('--original_ct_dir', default='/vol/bitbucket/mz325/totalseg_data',
                        help='Root directory of the original TotalSegmentator data (with ct.nii.gz files).')
    parser.add_argument('--output_dir', default='/vol/bitbucket/mz325/totalseg_location_recognition_data/',
                        help='New output directory for the location-labeled dataset.')
    
    args = parser.parse_args()
    
    logger.info("Starting anatomical location label generation for Task 2.")
    logger.info(f"Source dataset: {args.source_dir}")
    logger.info(f"Output dataset: {args.output_dir}")

    generator = LocationLabelGenerator(
        source_dir=args.source_dir,
        original_ct_dir=args.original_ct_dir,
        output_dir=args.output_dir
    )
    
    generator.process_dataset()


if __name__ == '__main__':
    main()
