#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
================================================================================
Task 1 Multi-Axis Organ Data Validation Script
================================================================================

This script validates the multi-axis organ recognition data to check:
1. Volume dimensions and data integrity
2. Organ presence in each view (Axial, Sagittal, Coronal)
3. Why Sagittal and Coronal might be empty
4. Comparison between current indexing vs fixed center indexing

Usage:
    python validate_task1_multiaxis.py \
        --data_path /vol/bitbucket/mz325/totalseg_data/ \
        --case_id s1355
"""

import argparse
import json
import logging
from pathlib import Path
import numpy as np
import nibabel as nib
from tqdm import tqdm

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class MultiAxisDataValidator:
    """Validate multi-axis organ recognition data."""
    
    def __init__(self, data_path, min_organ_pixels=10):
        self.data_path = Path(data_path)
        self.min_organ_pixels = min_organ_pixels
    
    def _get_organs_in_slice(self, slice_2d):
        """Check if organs are present in a 2D slice."""
        num_pixels = np.sum(slice_2d > 0)
        return num_pixels >= self.min_organ_pixels, num_pixels
    
    def validate_case(self, case_id):
        """
        Validate a single case and analyze multi-axis views.
        
        Args:
            case_id: Case identifier (e.g., 's0001')
            
        Returns:
            Dictionary with validation results
        """
        logger.info(f"\n{'='*80}")
        logger.info(f"Validating case: {case_id}")
        logger.info(f"{'='*80}")
        
        seg_dir = self.data_path / case_id / 'segmentations'
        
        if not seg_dir.exists():
            logger.error(f"Segmentation directory not found: {seg_dir}")
            return None
        
        organ_files = sorted(list(seg_dir.glob('*.nii.gz')))
        
        if not organ_files:
            logger.error(f"No segmentation files found in {seg_dir}")
            return None
        
        logger.info(f"Found {len(organ_files)} organ files")
        
        # Load first organ to get volume shape
        first_organ_file = organ_files[0]
        first_img = nib.load(first_organ_file)
        volume_shape = first_img.shape
        shape_x, shape_y, shape_z = volume_shape
        
        logger.info(f"\nVolume shape: {volume_shape}")
        logger.info(f"  X (width): {shape_x}")
        logger.info(f"  Y (height): {shape_y}")
        logger.info(f"  Z (depth): {shape_z}")
        
        # Calculate center positions
        center_x = shape_x // 2
        center_y = shape_y // 2
        
        logger.info(f"\nCenter positions:")
        logger.info(f"  Center X: {center_x}")
        logger.info(f"  Center Y: {center_y}")
        
        # Initialize results
        results = {
            'case_id': case_id,
            'volume_shape': volume_shape,
            'center_x': center_x,
            'center_y': center_y,
            'organs': {}
        }
        
        # Analyze each organ
        logger.info(f"\n{'='*80}")
        logger.info("Analyzing organs...")
        logger.info(f"{'='*80}")
        
        for organ_file in tqdm(organ_files, desc="Processing organs"):
            organ_name = organ_file.stem.replace('.nii', '')
            
            # Load organ segmentation
            img = nib.load(organ_file)
            organ_data = img.get_fdata()
            
            # Initialize organ results
            organ_results = {
                'organ_name': organ_name,
                'slices_with_organs': {
                    'axial_current': 0,
                    'sagittal_current': 0,
                    'coronal_current': 0,
                    'sagittal_fixed': 0,
                    'coronal_fixed': 0
                },
                'sample_slices': {}
            }
            
            # Sample a few slices for detailed analysis
            sample_slice_indices = [0, shape_z // 4, shape_z // 2, 3 * shape_z // 4, shape_z - 1]
            
            for slice_idx in sample_slice_indices:
                if slice_idx >= shape_z:
                    continue
                
                slice_results = {
                    'slice_idx': slice_idx,
                    'axial': {},
                    'sagittal_current': {},
                    'sagittal_fixed': {},
                    'coronal_current': {},
                    'coronal_fixed': {}
                }
                
                # ===== AXIAL (XY plane) =====
                axial_slice = organ_data[:, :, slice_idx]
                axial_has_organ, axial_pixels = self._get_organs_in_slice(axial_slice)
                slice_results['axial'] = {
                    'has_organ': axial_has_organ,
                    'num_pixels': int(axial_pixels),
                    'shape': axial_slice.shape
                }
                
                # ===== SAGITTAL - CURRENT METHOD (modulo) =====
                sagittal_y_idx_current = slice_idx % shape_y if shape_y > 0 else 0
                sagittal_slice_current = organ_data[:, sagittal_y_idx_current, :]
                sagittal_has_organ_current, sagittal_pixels_current = self._get_organs_in_slice(sagittal_slice_current)
                slice_results['sagittal_current'] = {
                    'y_index': sagittal_y_idx_current,
                    'has_organ': sagittal_has_organ_current,
                    'num_pixels': int(sagittal_pixels_current),
                    'shape': sagittal_slice_current.shape
                }
                
                # ===== SAGITTAL - FIXED CENTER METHOD =====
                sagittal_slice_fixed = organ_data[:, center_y, :]
                sagittal_has_organ_fixed, sagittal_pixels_fixed = self._get_organs_in_slice(sagittal_slice_fixed)
                slice_results['sagittal_fixed'] = {
                    'y_index': center_y,
                    'has_organ': sagittal_has_organ_fixed,
                    'num_pixels': int(sagittal_pixels_fixed),
                    'shape': sagittal_slice_fixed.shape
                }
                
                # ===== CORONAL - CURRENT METHOD (modulo) =====
                coronal_x_idx_current = slice_idx % shape_x if shape_x > 0 else 0
                coronal_slice_current = organ_data[coronal_x_idx_current, :, :]
                coronal_has_organ_current, coronal_pixels_current = self._get_organs_in_slice(coronal_slice_current)
                slice_results['coronal_current'] = {
                    'x_index': coronal_x_idx_current,
                    'has_organ': coronal_has_organ_current,
                    'num_pixels': int(coronal_pixels_current),
                    'shape': coronal_slice_current.shape
                }
                
                # ===== CORONAL - FIXED CENTER METHOD =====
                coronal_slice_fixed = organ_data[center_x, :, :]
                coronal_has_organ_fixed, coronal_pixels_fixed = self._get_organs_in_slice(coronal_slice_fixed)
                slice_results['coronal_fixed'] = {
                    'x_index': center_x,
                    'has_organ': coronal_has_organ_fixed,
                    'num_pixels': int(coronal_pixels_fixed),
                    'shape': coronal_slice_fixed.shape
                }
                
                organ_results['sample_slices'][slice_idx] = slice_results
                
                # Update counters
                if axial_has_organ:
                    organ_results['slices_with_organs']['axial_current'] += 1
                if sagittal_has_organ_current:
                    organ_results['slices_with_organs']['sagittal_current'] += 1
                if sagittal_has_organ_fixed:
                    organ_results['slices_with_organs']['sagittal_fixed'] += 1
                if coronal_has_organ_current:
                    organ_results['slices_with_organs']['coronal_current'] += 1
                if coronal_has_organ_fixed:
                    organ_results['slices_with_organs']['coronal_fixed'] += 1
            
            # Count organs across all slices
            logger.info(f"\n{organ_name}:")
            logger.info(f"  Axial slices with organ: {organ_results['slices_with_organs']['axial_current']}/{len(sample_slice_indices)}")
            logger.info(f"  Sagittal (current/modulo): {organ_results['slices_with_organs']['sagittal_current']}/{len(sample_slice_indices)}")
            logger.info(f"  Sagittal (fixed center): {organ_results['slices_with_organs']['sagittal_fixed']}/{len(sample_slice_indices)}")
            logger.info(f"  Coronal (current/modulo): {organ_results['slices_with_organs']['coronal_current']}/{len(sample_slice_indices)}")
            logger.info(f"  Coronal (fixed center): {organ_results['slices_with_organs']['coronal_fixed']}/{len(sample_slice_indices)}")
            
            results['organs'][organ_name] = organ_results
        
        return results
    
    def print_summary(self, results):
        """Print summary of validation results."""
        if results is None:
            logger.error("No results to print")
            return
        
        logger.info(f"\n{'='*80}")
        logger.info("VALIDATION SUMMARY")
        logger.info(f"{'='*80}")
        
        case_id = results['case_id']
        volume_shape = results['volume_shape']
        
        logger.info(f"\nCase: {case_id}")
        logger.info(f"Volume shape: {volume_shape}")
        
        # Count organs with data in each view
        axial_organs = 0
        sagittal_current_organs = 0
        sagittal_fixed_organs = 0
        coronal_current_organs = 0
        coronal_fixed_organs = 0
        
        for organ_name, organ_results in results['organs'].items():
            slices = organ_results['slices_with_organs']
            
            if slices['axial_current'] > 0:
                axial_organs += 1
            if slices['sagittal_current'] > 0:
                sagittal_current_organs += 1
            if slices['sagittal_fixed'] > 0:
                sagittal_fixed_organs += 1
            if slices['coronal_current'] > 0:
                coronal_current_organs += 1
            if slices['coronal_fixed'] > 0:
                coronal_fixed_organs += 1
        
        total_organs = len(results['organs'])
        
        logger.info(f"\nOrgans with data in each view:")
        logger.info(f"  Axial (current):        {axial_organs}/{total_organs} ({100*axial_organs/total_organs:.1f}%)")
        logger.info(f"  Sagittal (current):     {sagittal_current_organs}/{total_organs} ({100*sagittal_current_organs/total_organs:.1f}%)")
        logger.info(f"  Sagittal (fixed):       {sagittal_fixed_organs}/{total_organs} ({100*sagittal_fixed_organs/total_organs:.1f}%)")
        logger.info(f"  Coronal (current):      {coronal_current_organs}/{total_organs} ({100*coronal_current_organs/total_organs:.1f}%)")
        logger.info(f"  Coronal (fixed):        {coronal_fixed_organs}/{total_organs} ({100*coronal_fixed_organs/total_organs:.1f}%)")
        
        logger.info(f"\n{'='*80}")
        logger.info("KEY FINDINGS")
        logger.info(f"{'='*80}")
        
        if sagittal_current_organs < sagittal_fixed_organs:
            improvement = sagittal_fixed_organs - sagittal_current_organs
            logger.info(f"⚠️  Sagittal: Fixed center method finds {improvement} MORE organs!")
            logger.info(f"    Current (modulo): {sagittal_current_organs} organs")
            logger.info(f"    Fixed (center):   {sagittal_fixed_organs} organs")
            logger.info(f"    Improvement:      {improvement} organs (+{100*improvement/sagittal_fixed_organs:.1f}%)")
        
        if coronal_current_organs < coronal_fixed_organs:
            improvement = coronal_fixed_organs - coronal_current_organs
            logger.info(f"⚠️  Coronal: Fixed center method finds {improvement} MORE organs!")
            logger.info(f"    Current (modulo): {coronal_current_organs} organs")
            logger.info(f"    Fixed (center):   {coronal_fixed_organs} organs")
            logger.info(f"    Improvement:      {improvement} organs (+{100*improvement/coronal_fixed_organs:.1f}%)")
        
        if sagittal_current_organs == 0 and sagittal_fixed_organs > 0:
            logger.info(f"\n🔴 CRITICAL: Sagittal view is completely empty with current method!")
            logger.info(f"   But has {sagittal_fixed_organs} organs with fixed center method!")
            logger.info(f"   → This is the bug! Modulo indexing is wrong!")
        
        if coronal_current_organs == 0 and coronal_fixed_organs > 0:
            logger.info(f"\n🔴 CRITICAL: Coronal view is completely empty with current method!")
            logger.info(f"   But has {coronal_fixed_organs} organs with fixed center method!")
            logger.info(f"   → This is the bug! Modulo indexing is wrong!")
        
        logger.info(f"\n{'='*80}")
        logger.info("RECOMMENDATION")
        logger.info(f"{'='*80}")
        logger.info("✓ Use FIXED CENTER method for Sagittal and Coronal views")
        logger.info("✓ This will capture much more organ information")
        logger.info("✓ Update the data processing code accordingly")
        logger.info(f"{'='*80}\n")
    
    def save_results(self, results, output_file):
        """Save validation results to JSON file."""
        # Convert numpy types to Python types for JSON serialization
        def convert_to_serializable(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [convert_to_serializable(item) for item in obj]
            return obj
        
        serializable_results = convert_to_serializable(results)
        
        with open(output_file, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        logger.info(f"Results saved to: {output_file}")


def main(args):
    """Main validation function."""
    validator = MultiAxisDataValidator(
        data_path=args.data_path,
        min_organ_pixels=args.min_organ_pixels
    )
    
    # Validate case
    results = validator.validate_case(args.case_id)
    
    if results is None:
        logger.error("Validation failed")
        return
    
    # Print summary
    validator.print_summary(results)
    
    # Save results to data path directory
    output_dir = Path(args.data_path).parent / 'validation_results'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_file = output_dir / f"validation_results_{args.case_id}.json"
    validator.save_results(results, output_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Validate Task 1 multi-axis organ recognition data"
    )
    
    parser.add_argument(
        '--data_path',
        type=str,
        required=True,
        help='Path to TotalSegmentator data directory (e.g., /vol/bitbucket/mz325/totalseg_data/)'
    )
    parser.add_argument(
        '--case_id',
        type=str,
        default='s1355',
        help='Case ID to validate (e.g., s1355)'
    )
    parser.add_argument(
        '--min_organ_pixels',
        type=int,
        default=10,
        help='Minimum number of pixels to consider organ present'
    )
    
    args = parser.parse_args()
    main(args)