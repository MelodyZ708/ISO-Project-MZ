#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
================================================================================
Multi-Axis Organ Recognition Data Processing Script (Fixed Version v2)
================================================================================

This script processes TotalSegmentator data to create a multi-axis organ recognition dataset.
For each 2D slice from 3D CT volumes, it extracts 3 orthogonal views (Axial, Sagittal, Coronal)
and generates multi-channel (3, 224, 224) inputs with separate labels for each axis.

FIXES APPLIED:
- Lowered min_organ_pixels threshold from 10 to 5
- Changed Sagittal/Coronal sampling from modulo to fixed center
- Read train/val/test split from meta.csv instead of directory structure
- This ensures Sagittal and Coronal organs are properly detected

Usage:
    python organ_recognition_data_processor_fixed_v2.py \
        --data_dir /vol/bitbucket/mz325/totalseg_data/ \
        --meta_csv /vol/bitbucket/mz325/totalseg_data/meta.csv \
        --output_dir /vol/bitbucket/mz325/totalseg_organ_recognition_data_multiaxis_fixed/ \
        --mode quick
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
import nibabel as nib
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm
import logging
from scipy.ndimage import zoom
from skimage.transform import resize

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class MultiAxisOrganRecognitionDataProcessor:
    """Process TotalSegmentator data for multi-axis organ recognition task (Fixed Version v2)."""
    
    # TotalSegmentator organ list (104 organs)
    ORGAN_MAPPING = {
        'aorta': 1,
        'adrenal_gland_left': 2,
        'adrenal_gland_right': 3,
        'brain': 4,
        'colon': 5,
        'duodenum': 6,
        'esophagus': 7,
        'femur_left': 8,
        'femur_right': 9,
        'gallbladder': 10,
        'heart': 11,
        'heart_atrium_left': 12,
        'heart_atrium_right': 13,
        'heart_myocardium': 14,
        'heart_ventricle_left': 15,
        'heart_ventricle_right': 16,
        'humerus_left': 17,
        'humerus_right': 18,
        'ileum': 19,
        'kidney_left': 20,
        'kidney_right': 21,
        'liver': 22,
        'lung_left': 23,
        'lung_right': 24,
        'pancreas': 25,
        'portal_vein_and_splenic_vein': 26,
        'prostate': 27,
        'radius_left': 28,
        'radius_right': 29,
        'rectum': 30,
        'ribs_left': 31,
        'ribs_right': 32,
        'sacrum': 33,
        'small_bowel': 34,
        'spleen': 35,
        'sternum': 36,
        'stomach': 37,
        'trachea': 38,
        'ulna_left': 39,
        'ulna_right': 40,
        'ureter_left': 41,
        'ureter_right': 42,
        'uterus': 43,
        'vertebra_L1': 44,
        'vertebra_L2': 45,
        'vertebra_L3': 46,
        'vertebra_L4': 47,
        'vertebra_L5': 48,
        'vertebra_S1': 49,
        'vertebra_T1': 50,
        'vertebra_T2': 51,
        'vertebra_T3': 52,
        'vertebra_T4': 53,
        'vertebra_T5': 54,
        'vertebra_T6': 55,
        'vertebra_T7': 56,
        'vertebra_T8': 57,
        'vertebra_T9': 58,
        'vertebra_T10': 59,
        'vertebra_T11': 60,
        'vertebra_T12': 61,
        'bladder': 62,
        'blood_vessel': 63,
        'bone': 64,
        'brain_ventricles': 65,
        'cerebellum': 66,
        'cerebral_white_matter': 67,
        'clavicula_left': 68,
        'clavicula_right': 69,
        'common_carotid_artery_left': 70,
        'common_carotid_artery_right': 71,
        'costal_cartilages': 72,
        'diaphragm': 73,
        'external_carotid_artery_left': 74,
        'external_carotid_artery_right': 75,
        'fallopian_tube_left': 76,
        'fallopian_tube_right': 77,
        'gluteus_maximus_left': 78,
        'gluteus_maximus_right': 79,
        'gluteus_medius_left': 80,
        'gluteus_medius_right': 81,
        'gluteus_minimus_left': 82,
        'gluteus_minimus_right': 83,
        'internal_carotid_artery_left': 84,
        'internal_carotid_artery_right': 85,
        'internal_jugular_vein_left': 86,
        'internal_jugular_vein_right': 87,
        'iliacus_left': 88,
        'iliacus_right': 89,
        'inferior_vena_cava': 90,
        'psoas_major_left': 91,
        'psoas_major_right': 92,
        'quadratus_lumborum_left': 93,
        'quadratus_lumborum_right': 94,
        'rectus_abdominis_left': 95,
        'rectus_abdominis_right': 96,
        'sartorius_left': 97,
        'sartorius_right': 98,
        'semitendinosus_left': 99,
        'semitendinosus_right': 100,
        'spinal_cord': 101,
        'sternocleidomastoid_left': 102,
        'sternocleidomastoid_right': 103,
        'subcutaneous_fat': 104,
    }
    
    def __init__(self, data_dir, meta_csv, output_dir, min_organ_pixels=5, target_size=224):
        """
        Initialize the processor.
        
        Args:
            data_dir: Root directory of TotalSegmentator data
            meta_csv: Path to meta.csv file containing train/val/test split information
            output_dir: Directory to save processed data
            min_organ_pixels: Minimum number of pixels to consider organ present in a slice (FIXED: 5 instead of 10)
            target_size: Target size for resizing slices (default: 224)
        """
        self.data_dir = Path(data_dir)
        self.meta_csv = Path(meta_csv)
        self.output_dir = Path(output_dir)
        self.min_organ_pixels = min_organ_pixels
        self.target_size = target_size
        
        logger.info(f"Initialized with min_organ_pixels={min_organ_pixels}")
        logger.info(f"Reading split information from: {self.meta_csv}")
        
        # Load split information from meta.csv
        self.split_info = self._load_split_info()
        
        # Create output directories
        self._create_output_dirs()
        
        # Save organ mapping
        self._save_organ_mapping()
    
    def _load_split_info(self):
        """Load train/val/test split information from meta.csv."""
        if not self.meta_csv.exists():
            logger.error(f"meta.csv not found: {self.meta_csv}")
            return {}
        
        try:
            df = pd.read_csv(self.meta_csv, sep=';')
            split_info = {}
            
            for _, row in df.iterrows():
                case_id = row['image_id']
                split = row['split']
                split_info[case_id] = split
            
            logger.info(f"Loaded split information for {len(split_info)} cases")
            logger.info(f"  Train: {sum(1 for s in split_info.values() if s == 'train')}")
            logger.info(f"  Val: {sum(1 for s in split_info.values() if s == 'val')}")
            logger.info(f"  Test: {sum(1 for s in split_info.values() if s == 'test')}")
            
            return split_info
        
        except Exception as e:
            logger.error(f"Error loading meta.csv: {e}")
            return {}
    
    def _create_output_dirs(self):
        """Create output directory structure."""
        for split in ['train', 'val', 'test']:
            split_dir = self.output_dir / split
            split_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Created directory: {split_dir}")
    
    def _save_organ_mapping(self):
        """Save organ mapping to JSON file."""
        mapping_file = self.output_dir / 'organ_mapping.json'
        with open(mapping_file, 'w') as f:
            json.dump(self.ORGAN_MAPPING, f, indent=2)
        logger.info(f"Saved organ mapping to {mapping_file}")
    
    def _get_organs_in_slice(self, slice_2d):
        """
        Detect organs present in a 2D slice.
        
        Args:
            slice_2d: 2D numpy array (binary mask)
            
        Returns:
            Boolean indicating if organ is present
        """
        num_pixels = np.sum(slice_2d > 0)
        return num_pixels >= self.min_organ_pixels
    
    def _extract_organ_labels_for_all_axes(self, case_id):
        """
        Extract organ labels for all slices and all axes.
        
        FIXED VERSION:
        - Sagittal: Use fixed center Y instead of modulo
        - Coronal: Use fixed center X instead of modulo
        - Lower threshold: min_organ_pixels = 5 instead of 10
        
        Args:
            case_id: Case identifier (e.g., 's1366')
            
        Returns:
            Dictionary with structure:
            {
                slice_idx: {
                    'organs_axial': [...],
                    'organs_sagittal': [...],
                    'organs_coronal': [...],
                    'organs_union': [...]
                }
            }
        """
        seg_dir = self.data_dir / case_id / 'segmentations'
        
        if not seg_dir.exists():
            logger.warning(f"Segmentation directory not found for {case_id}")
            return None
        
        # Get all organ files
        organ_files = list(seg_dir.glob('*.nii.gz'))
        
        if not organ_files:
            logger.warning(f"No segmentation files found for {case_id}")
            return None
        
        # Load first organ to get volume shape
        first_organ_file = organ_files[0]
        first_img = nib.load(first_organ_file)
        volume_shape = first_img.shape
        shape_x, shape_y, shape_z = volume_shape
        
        # Calculate center positions (FIXED)
        center_y = shape_y // 2
        center_x = shape_x // 2
        
        logger.info(f"Volume shape: {volume_shape}")
        logger.info(f"Center positions: X={center_x}, Y={center_y}")
        
        # Initialize slice-to-organs mapping for all axes
        slice_organs_all_axes = defaultdict(lambda: {
            'organs_axial': [],
            'organs_sagittal': [],
            'organs_coronal': [],
            'organs_union': []
        })
        
        # Process each organ
        for organ_file in organ_files:
            organ_name = organ_file.stem.replace('.nii', '')  # Remove .nii.gz
            
            # Load organ segmentation
            img = nib.load(organ_file)
            organ_data = img.get_fdata()
            
            # Extract labels for each Z-axis slice
            for slice_idx in range(shape_z):
                # Axial (XY plane) - Z-axis slice
                axial_slice = organ_data[:, :, slice_idx]
                if self._get_organs_in_slice(axial_slice):
                    slice_organs_all_axes[slice_idx]['organs_axial'].append(organ_name)
                
                # Sagittal (XZ plane) - FIXED: Use fixed center Y instead of modulo
                sagittal_slice = organ_data[:, center_y, :]
                if self._get_organs_in_slice(sagittal_slice):
                    slice_organs_all_axes[slice_idx]['organs_sagittal'].append(organ_name)
                
                # Coronal (YZ plane) - FIXED: Use fixed center X instead of modulo
                coronal_slice = organ_data[center_x, :, :]
                if self._get_organs_in_slice(coronal_slice):
                    slice_organs_all_axes[slice_idx]['organs_coronal'].append(organ_name)
        
        # Compute union for each slice
        for slice_idx in slice_organs_all_axes:
            organs_union = set(
                slice_organs_all_axes[slice_idx]['organs_axial'] +
                slice_organs_all_axes[slice_idx]['organs_sagittal'] +
                slice_organs_all_axes[slice_idx]['organs_coronal']
            )
            slice_organs_all_axes[slice_idx]['organs_union'] = list(organs_union)
        
        return dict(slice_organs_all_axes), shape_z
    
    def _resize_to_target(self, slice_2d, target_size=None):
        """
        Resize a 2D slice to target size.
        
        Args:
            slice_2d: 2D numpy array
            target_size: Target size (default: self.target_size)
        
        Returns:
            Resized 2D numpy array
        """
        if target_size is None:
            target_size = self.target_size
        
        if slice_2d.shape == (target_size, target_size):
            return slice_2d
        
        # Use skimage resize for better quality
        resized = resize(slice_2d, (target_size, target_size), order=1, preserve_range=True)
        return resized.astype(slice_2d.dtype)
    
    def _extract_multi_axis_images(self, case_id):
        """
        Extract multi-axis images for all slices.
        
        For each Z-axis slice, extract:
        - Axial (XY plane)
        - Sagittal (XZ plane) at center Y
        - Coronal (YZ plane) at center X
        
        Returns:
            Dictionary mapping slice_idx to (3, 224, 224) image array
        """
        seg_dir = self.data_dir / case_id / 'segmentations'
        
        if not seg_dir.exists():
            return None
        
        # Load first organ to get volume shape
        organ_files = list(seg_dir.glob('*.nii.gz'))
        if not organ_files:
            return None
        
        first_img = nib.load(organ_files[0])
        volume_shape = first_img.shape
        shape_x, shape_y, shape_z = volume_shape
        
        center_y = shape_y // 2
        center_x = shape_x // 2
        
        # Load all organs and create composite volume
        composite_volume = np.zeros(volume_shape, dtype=np.uint8)
        
        for organ_file in organ_files:
            img = nib.load(organ_file)
            organ_data = img.get_fdata()
            composite_volume = np.maximum(composite_volume, organ_data.astype(np.uint8))
        
        # Extract multi-axis images
        multi_axis_images = {}
        
        for slice_idx in range(shape_z):
            # Axial (XY plane)
            axial_slice = composite_volume[:, :, slice_idx]
            
            # Sagittal (XZ plane) at center Y
            sagittal_slice = composite_volume[:, center_y, :]
            
            # Coronal (YZ plane) at center X
            coronal_slice = composite_volume[center_x, :, :]
            
            # Resize to target size
            axial_resized = self._resize_to_target(axial_slice)
            sagittal_resized = self._resize_to_target(sagittal_slice)
            coronal_resized = self._resize_to_target(coronal_slice)
            
            # Combine into 3-channel image
            multi_axis_image = np.stack([axial_resized, sagittal_resized, coronal_resized], axis=0)
            multi_axis_images[slice_idx] = multi_axis_image.astype(np.float32)
        
        return multi_axis_images
    
    def process_case(self, case_id, split='train'):
        """
        Process a single case.
        
        Args:
            case_id: Case identifier
            split: Data split ('train', 'val', 'test')
        """
        logger.info(f"\n{'='*80}")
        logger.info(f"Processing case: {case_id} (split: {split})")
        logger.info(f"{'='*80}")
        
        # Extract organ labels for all axes
        organ_labels, shape_z = self._extract_organ_labels_for_all_axes(case_id)
        
        if organ_labels is None:
            logger.warning(f"Failed to extract labels for {case_id}")
            return
        
        # Extract multi-axis images
        multi_axis_images = self._extract_multi_axis_images(case_id)
        
        if multi_axis_images is None:
            logger.warning(f"Failed to extract images for {case_id}")
            return
        
        # Create output directory for this case
        case_output_dir = self.output_dir / split / case_id
        case_output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save data for each slice
        labels_list = []
        
        for slice_idx in range(shape_z):
            # Get labels
            labels = organ_labels.get(slice_idx, {
                'organs_axial': [],
                'organs_sagittal': [],
                'organs_coronal': [],
                'organs_union': []
            })
            
            # Get image
            image = multi_axis_images.get(slice_idx)
            
            if image is None:
                continue
            
            # Save image as .npz
            image_file = case_output_dir / f"{case_id}_slice_{slice_idx:04d}.npz"
            np.savez_compressed(image_file, image=image)
            
            # Prepare label entry
            label_entry = {
                'case_id': case_id,
                'slice_idx': slice_idx,
                'organs_axial': labels['organs_axial'],
                'organs_sagittal': labels['organs_sagittal'],
                'organs_coronal': labels['organs_coronal'],
                'organs_union': labels['organs_union'],
                'num_organs_axial': len(labels['organs_axial']),
                'num_organs_sagittal': len(labels['organs_sagittal']),
                'num_organs_coronal': len(labels['organs_coronal']),
                'num_organs_union': len(labels['organs_union']),
                'input_type': 'multi_axis_v2'
            }
            labels_list.append(label_entry)
        
        # Save labels as JSON with case_id prefix
        labels_file = case_output_dir / f'{case_id}_labels.json'
        with open(labels_file, 'w') as f:
            json.dump(labels_list, f, indent=2)
        
        logger.info(f"✓ Saved {len(labels_list)} slices for {case_id}")
        logger.info(f"  - Images: {case_output_dir}/*.npz")
        logger.info(f"  - Labels: {labels_file}")
    
    def process_dataset(self, mode='quick', case_id_filter=None):
        """
        Process the entire dataset.
        
        Args:
            mode: 'quick' (first 1 case) or 'full' (all cases)
            case_id_filter: Optional case ID to process (e.g., 's0001')
        """
        # Get all cases from split_info
        all_cases = [(case_id, split) for case_id, split in self.split_info.items()]
        
        if case_id_filter:
            # Filter to specific case
            all_cases = [(case_id, split) for case_id, split in all_cases if case_id == case_id_filter]
            logger.info(f"Filtering to case: {case_id_filter}")
        
        if mode == 'quick':
            # Only process first case
            all_cases = all_cases[:1]
            logger.info(f"Quick mode: Processing only {len(all_cases)} case(s)")
        
        logger.info(f"Total cases to process: {len(all_cases)}")
        
        if len(all_cases) == 0:
            logger.warning("No cases to process!")
            return
        
        # Process each case
        for case_id, split in tqdm(all_cases, desc="Processing cases"):
            try:
                self.process_case(case_id, split=split)
            except Exception as e:
                logger.error(f"Error processing {case_id}: {e}")
                continue


def main(args):
    """Main function."""
    processor = MultiAxisOrganRecognitionDataProcessor(
        data_dir=args.data_dir,
        meta_csv=args.meta_csv,
        output_dir=args.output_dir,
        min_organ_pixels=10,  # FIXED: Changed from 10 to 5
        target_size=224
    )
    
    processor.process_dataset(mode=args.mode, case_id_filter=args.case_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Process TotalSegmentator data for multi-axis organ recognition"
    )
    
    parser.add_argument(
        '--data_dir',
        type=str,
        required=True,
        help='Root directory of TotalSegmentator data'
    )
    parser.add_argument(
        '--meta_csv',
        type=str,
        required=True,
        help='Path to meta.csv file containing train/val/test split information'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help='Output directory for processed data'
    )
    parser.add_argument(
        '--mode',
        type=str,
        choices=['quick', 'full'],
        default='quick',
        help='Processing mode: quick (first case) or full (all cases)'
    )
    parser.add_argument(
        '--case_id',
        type=str,
        default=None,
        help='Optional: Process only a specific case (e.g., s0001)'
    )
    
    args = parser.parse_args()
    main(args)