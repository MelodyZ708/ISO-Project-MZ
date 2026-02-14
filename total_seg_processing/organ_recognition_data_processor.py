"""
Day 1: Organ Recognition Data Processing Script
================================================

This script processes TotalSegmentator data to create a multi-label organ recognition dataset.
For each 2D slice from 3D CT volumes, it generates labels indicating which organs are present.

Usage:
    python organ_recognition_data_processor.py --mode quick  # Quick test with 50 cases
    python organ_recognition_data_processor.py --mode full   # Process all cases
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

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class OrganRecognitionDataProcessor:
    """Process TotalSegmentator data for organ recognition task."""
    
    # TotalSegmentator organ list (104 organs)
    # Mapping from filename to organ ID and name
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
    
    def __init__(self, data_dir, meta_csv_path, output_dir, min_organ_pixels=10):
        """
        Initialize the processor.
        
        Args:
            data_dir: Root directory of TotalSegmentator data
            meta_csv_path: Path to meta.csv file
            output_dir: Directory to save processed data
            min_organ_pixels: Minimum number of pixels to consider organ present in a slice
        """
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.min_organ_pixels = min_organ_pixels
        
        # Load metadata
        self.metadata = pd.read_csv(meta_csv_path, sep=';')
        logger.info(f"Loaded metadata for {len(self.metadata)} cases")
        
        # Create output directories
        self._create_output_dirs()
        
        # Save organ mapping
        self._save_organ_mapping()
    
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
    
    def _get_organs_in_slice(self, slice_2d, organ_name):
        """
        Check if an organ is present in a 2D slice.
        
        Args:
            slice_2d: 2D numpy array (binary mask)
            organ_name: Name of the organ
            
        Returns:
            Boolean indicating if organ is present (above threshold)
        """
        num_pixels = np.sum(slice_2d > 0)
        return num_pixels >= self.min_organ_pixels
    
    def _extract_organ_labels_from_volume(self, case_id):
        """
        Extract organ labels for all slices in a 3D volume.
        
        Args:
            case_id: Case identifier (e.g., 's1366')
            
        Returns:
            Dictionary mapping slice_idx to list of organ names present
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
        num_slices = volume_shape[2]  # Assuming Z-axis is the slice dimension
        
        # Initialize slice-to-organs mapping
        slice_organs = defaultdict(list)
        
        # Process each organ
        for organ_file in organ_files:
            organ_name = organ_file.stem.replace('.nii', '')  # Remove .nii.gz
            
            # Load organ segmentation
            img = nib.load(organ_file)
            organ_data = img.get_fdata()
            
            # Check each slice
            for slice_idx in range(num_slices):
                slice_2d = organ_data[:, :, slice_idx]
                if self._get_organs_in_slice(slice_2d, organ_name):
                    slice_organs[slice_idx].append(organ_name)
        
        return dict(slice_organs), num_slices
    
    def _save_slices_and_labels(self, case_id, split, slice_organs, num_slices):
        """
        Save 2D slices and their labels.
        
        Args:
            case_id: Case identifier
            split: Data split (train/val/test)
            slice_organs: Dictionary mapping slice_idx to organ list
            num_slices: Total number of slices
        """
        # Load CT image
        ct_file = self.data_dir / case_id / 'ct.nii.gz'
        if not ct_file.exists():
            logger.warning(f"CT file not found for {case_id}")
            return 0
        
        ct_img = nib.load(ct_file)
        ct_data = ct_img.get_fdata()
        
        # Normalize CT data to 0-255 for PNG saving
        ct_min, ct_max = np.percentile(ct_data, [2, 98])
        ct_normalized = np.clip((ct_data - ct_min) / (ct_max - ct_min + 1e-6) * 255, 0, 255).astype(np.uint8)
        
        # Create case output directory
        case_output_dir = self.output_dir / split / case_id
        case_output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save slices and labels
        labels_list = []
        saved_count = 0
        
        for slice_idx in range(num_slices):
            # Get organs in this slice
            organs = slice_organs.get(slice_idx, [])
            
            # Skip slices with no organs (optional: can be changed)
            if len(organs) == 0:
                continue
            
            # Save slice as NPZ (more efficient than PNG for this task)
            slice_2d = ct_normalized[:, :, slice_idx]
            slice_file = case_output_dir / f'slice_{slice_idx:04d}.npz'
            np.savez_compressed(slice_file, image=slice_2d)
            
            # Record label
            labels_list.append({
                'case_id': case_id,
                'slice_idx': slice_idx,
                'organs': organs,
                'num_organs': len(organs)
            })
            
            saved_count += 1
        
        # Save labels for this case as JSON
        labels_file = case_output_dir / 'labels.json'
        with open(labels_file, 'w') as f:
            json.dump(labels_list, f, indent=2)
        
        logger.info(f"Saved {saved_count} slices for {case_id} ({split})")
        return saved_count
    
    def process_cases(self, num_cases=None):
        """
        Process all cases or a subset.
        
        Args:
            num_cases: Number of cases to process (None for all)
        """
        cases_to_process = self.metadata['image_id'].values
        if num_cases is not None:
            cases_to_process = cases_to_process[:num_cases]
        
        logger.info(f"Processing {len(cases_to_process)} cases...")
        
        total_slices_saved = 0
        failed_cases = []
        
        for case_id in tqdm(cases_to_process, desc="Processing cases"):
            try:
                # Get split from metadata
                case_meta = self.metadata[self.metadata['image_id'] == case_id].iloc[0]
                split = case_meta['split']
                
                # Extract organ labels
                result = self._extract_organ_labels_from_volume(case_id)
                if result is None:
                    failed_cases.append(case_id)
                    continue
                
                slice_organs, num_slices = result
                
                # Save slices and labels
                saved_count = self._save_slices_and_labels(case_id, split, slice_organs, num_slices)
                total_slices_saved += saved_count
                
            except Exception as e:
                logger.error(f"Error processing {case_id}: {str(e)}")
                failed_cases.append(case_id)
        
        # Print summary
        logger.info(f"\n{'='*50}")
        logger.info(f"Processing complete!")
        logger.info(f"Total slices saved: {total_slices_saved}")
        logger.info(f"Failed cases: {len(failed_cases)}")
        if failed_cases:
            logger.info(f"Failed case IDs: {failed_cases}")
        logger.info(f"{'='*50}")
        
        return total_slices_saved


def main():
    parser = argparse.ArgumentParser(description='Process TotalSegmentator data for organ recognition')
    parser.add_argument('--mode', choices=['quick', 'full'], default='quick',
                        help='Quick test with 50 cases or full processing')
    parser.add_argument('--data_dir', default='/vol/bitbucket/mz325/totalseg_data',
                        help='Root directory of TotalSegmentator data')
    parser.add_argument('--meta_csv', default='/vol/bitbucket/mz325/totalseg_data/meta.csv',
                        help='Path to meta.csv file')
    parser.add_argument('--output_dir', default='/vol/bitbucket/mz325/totalseg_organ_recognition_data/',
                        help='Output directory for processed data')
    
    args = parser.parse_args()
    
    # Determine number of cases to process
    num_cases = 50 if args.mode == 'quick' else None
    
    logger.info(f"Starting organ recognition data processing ({args.mode} mode)")
    logger.info(f"Data directory: {args.data_dir}")
    logger.info(f"Output directory: {args.output_dir}")
    
    # Create processor and run
    processor = OrganRecognitionDataProcessor(
        data_dir=args.data_dir,
        meta_csv_path=args.meta_csv,
        output_dir=args.output_dir
    )
    
    processor.process_cases(num_cases=num_cases)


if __name__ == '__main__':
    main()