#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
================================================================
Anatomical Location Label Generator - CONTINUOUS VERSION
================================================================

This script modifies the existing anatomical location labels to use
continuous values instead of discrete 3-class labels.

Key differences from the original:
1. Generates continuous location values (0.0 - 1.0) instead of one-hot vectors
2. Adds 'anatomical_location_continuous' field while preserving the original
   'anatomical_location' field for backward compatibility
3. Processes the existing dataset IN-PLACE (modifies labels.json directly)
4. Generates a validation report showing the distribution of continuous values

Input:
  - Existing dataset with discrete anatomical_location labels
  - Original CT volumes (to get Z-axis dimensions)

Output:
  - Modified labels.json files with both discrete and continuous labels
  - Validation report showing statistics

Usage:
    python anatomical_location_label_generator_continuous.py \
        --data_dir /path/to/totalseg_location_recognition_data \
        --original_ct_dir /path/to/totalseg_data \
        --output_report /path/to/validation_report.json
"""

import os
import json
import argparse
import numpy as np
import nibabel as nib
from pathlib import Path
from tqdm import tqdm
import logging
from collections import defaultdict

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ContinuousLocationLabelGenerator:
    """
    Generates continuous anatomical location labels for an existing dataset.
    Modifies labels.json in-place while preserving original discrete labels.
    """
    
    def __init__(self, data_dir, original_ct_dir, output_report_path=None):
        """
        Initializes the generator.

        Args:
            data_dir (str): Path to the existing location recognition dataset
            original_ct_dir (str): Root directory of the original TotalSegmentator data
            output_report_path (str): Path to save validation report (optional)
        """
        self.data_dir = Path(data_dir)
        self.original_ct_dir = Path(original_ct_dir)
        self.output_report_path = Path(output_report_path) if output_report_path else None
        
        # Statistics for validation report
        self.stats = {
            'total_cases': 0,
            'total_slices': 0,
            'skipped_cases': 0,
            'skipped_slices': 0,
            'split_stats': defaultdict(lambda: {
                'cases': 0,
                'slices': 0,
                'continuous_values': []
            }),
            'errors': []
        }

    def _get_volume_dimensions(self, case_id):
        """
        Loads the original CT volume to get its Z-axis dimension.
        
        Args:
            case_id: Case identifier (e.g., 's0001')
            
        Returns:
            Tuple of (width, height, depth) or None if not found
        """
        ct_file = self.original_ct_dir / case_id / 'ct.nii.gz'
        if not ct_file.exists():
            logger.warning(f"Original CT file not found for {case_id}")
            self.stats['errors'].append(f"CT file not found: {case_id}")
            return None
        
        try:
            ct_img = nib.load(ct_file)
            return ct_img.shape
        except Exception as e:
            logger.error(f"Failed to load dimensions for {case_id}: {e}")
            self.stats['errors'].append(f"Failed to load CT for {case_id}: {str(e)}")
            return None

    def _calculate_continuous_location(self, slice_idx, axis_size):
        """
        Calculates a continuous position value [0.0, 1.0] for a slice.
        
        Args:
            slice_idx: Index of the slice along Z-axis
            axis_size: Total number of slices in the volume
            
        Returns:
            Float value in range [0.0, 1.0]
        """
        if axis_size <= 1:
            return 0.5
        
        relative_position = slice_idx / (axis_size - 1)
        # Clamp to [0.0, 1.0] to handle potential floating point errors
        return float(np.clip(relative_position, 0.0, 1.0))

    def _get_discrete_label_category(self, continuous_value):
        """
        Converts continuous value back to discrete category for reference.
        
        Args:
            continuous_value: Float in [0.0, 1.0]
            
        Returns:
            String: 'superior', 'middle', or 'inferior'
        """
        if continuous_value < 0.333:
            return 'superior'
        elif continuous_value < 0.667:
            return 'middle'
        else:
            return 'inferior'

    def process_dataset(self):
        """
        Main processing loop that adds continuous labels to existing dataset.
        Modifies labels.json files in-place.
        """
        logger.info("=" * 80)
        logger.info("Starting Continuous Location Label Generation...")
        logger.info(f"Data directory: {self.data_dir}")
        logger.info(f"Original CT directory: {self.original_ct_dir}")
        logger.info("=" * 80)
        
        # Iterate through train, val, test splits
        for split in ['train', 'val', 'test']:
            split_dir = self.data_dir / split
            if not split_dir.is_dir():
                logger.warning(f"Split directory not found: {split_dir}")
                continue

            logger.info(f"\nProcessing {split} split...")
            case_ids = sorted([d.name for d in split_dir.iterdir() if d.is_dir()])
            
            if not case_ids:
                logger.warning(f"No cases found in {split} split")
                continue
            
            for case_id in tqdm(case_ids, desc=f"Processing {split}"):
                case_dir = split_dir / case_id
                labels_path = case_dir / 'labels.json'

                if not labels_path.exists():
                    logger.warning(f"labels.json not found for {case_id}")
                    self.stats['skipped_cases'] += 1
                    continue

                # Get the dimensions of the original 3D CT volume
                dims = self._get_volume_dimensions(case_id)
                if dims is None:
                    self.stats['skipped_cases'] += 1
                    continue
                
                width, height, depth = dims  # (X, Y, Z)

                try:
                    # Load existing labels
                    with open(labels_path, 'r') as f:
                        labels_data = json.load(f)

                    # Process each slice
                    updated_labels_data = []
                    slices_updated = 0
                    
                    for slice_info in labels_data:
                        slice_idx_z = slice_info['slice_idx']
                        
                        # Calculate continuous location
                        continuous_location = self._calculate_continuous_location(slice_idx_z, depth)
                        
                        # Add new field while preserving original
                        slice_info['anatomical_location_continuous'] = continuous_location
                        
                        # Add category reference for easier interpretation
                        slice_info['anatomical_location_category'] = self._get_discrete_label_category(continuous_location)
                        
                        updated_labels_data.append(slice_info)
                        slices_updated += 1
                        
                        # Collect statistics
                        self.stats['split_stats'][split]['continuous_values'].append(continuous_location)

                    # Write updated labels back to file
                    with open(labels_path, 'w') as f:
                        json.dump(updated_labels_data, f, indent=2)

                    # Update statistics
                    self.stats['total_cases'] += 1
                    self.stats['total_slices'] += slices_updated
                    self.stats['split_stats'][split]['cases'] += 1
                    self.stats['split_stats'][split]['slices'] += slices_updated
                    
                    logger.debug(f"Updated {slices_updated} slices for {case_id}")

                except Exception as e:
                    logger.error(f"Error processing {case_id}: {e}")
                    self.stats['errors'].append(f"Error processing {case_id}: {str(e)}")
                    self.stats['skipped_cases'] += 1

        logger.info("\n" + "=" * 80)
        logger.info("✅ Continuous location label generation completed!")
        logger.info("=" * 80)

    def generate_validation_report(self):
        """
        Generates a validation report showing statistics about the continuous labels.
        """
        report = {
            'summary': {
                'total_cases_processed': self.stats['total_cases'],
                'total_slices_processed': self.stats['total_slices'],
                'total_cases_skipped': self.stats['skipped_cases'],
                'total_slices_skipped': self.stats['skipped_slices'],
            },
            'split_statistics': {}
        }

        # Generate statistics for each split
        for split in ['train', 'val', 'test']:
            split_stats = self.stats['split_stats'][split]
            continuous_values = split_stats['continuous_values']
            
            if continuous_values:
                report['split_statistics'][split] = {
                    'cases': split_stats['cases'],
                    'slices': split_stats['slices'],
                    'continuous_value_stats': {
                        'min': float(np.min(continuous_values)),
                        'max': float(np.max(continuous_values)),
                        'mean': float(np.mean(continuous_values)),
                        'std': float(np.std(continuous_values)),
                        'median': float(np.median(continuous_values)),
                        'q25': float(np.percentile(continuous_values, 25)),
                        'q75': float(np.percentile(continuous_values, 75)),
                    },
                    'category_distribution': {
                        'superior': len([v for v in continuous_values if v < 0.333]),
                        'middle': len([v for v in continuous_values if 0.333 <= v < 0.667]),
                        'inferior': len([v for v in continuous_values if v >= 0.667]),
                    }
                }
            else:
                report['split_statistics'][split] = {
                    'cases': 0,
                    'slices': 0,
                    'note': 'No data in this split'
                }

        # Add errors if any
        if self.stats['errors']:
            report['errors'] = self.stats['errors']

        return report

    def save_validation_report(self, report):
        """
        Saves the validation report to a JSON file.
        
        Args:
            report: Dictionary containing validation statistics
        """
        if self.output_report_path is None:
            logger.info("No output report path specified, skipping report generation")
            return

        try:
            self.output_report_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.output_report_path, 'w') as f:
                json.dump(report, f, indent=2)
            logger.info(f"✅ Validation report saved to {self.output_report_path}")
        except Exception as e:
            logger.error(f"Failed to save validation report: {e}")

    def print_validation_summary(self, report):
        """
        Prints a human-readable summary of the validation report.
        
        Args:
            report: Dictionary containing validation statistics
        """
        logger.info("\n" + "=" * 80)
        logger.info("VALIDATION REPORT SUMMARY")
        logger.info("=" * 80)
        
        summary = report['summary']
        logger.info(f"\nOverall Statistics:")
        logger.info(f"  Total cases processed: {summary['total_cases_processed']}")
        logger.info(f"  Total slices processed: {summary['total_slices_processed']}")
        logger.info(f"  Total cases skipped: {summary['total_cases_skipped']}")
        logger.info(f"  Total slices skipped: {summary['total_slices_skipped']}")
        
        logger.info(f"\nPer-Split Statistics:")
        for split, stats in report['split_statistics'].items():
            if 'note' in stats:
                logger.info(f"\n  {split.upper()}: {stats['note']}")
            else:
                logger.info(f"\n  {split.upper()}:")
                logger.info(f"    Cases: {stats['cases']}")
                logger.info(f"    Slices: {stats['slices']}")
                
                cont_stats = stats['continuous_value_stats']
                logger.info(f"    Continuous Value Range: [{cont_stats['min']:.4f}, {cont_stats['max']:.4f}]")
                logger.info(f"    Mean: {cont_stats['mean']:.4f}, Std: {cont_stats['std']:.4f}")
                logger.info(f"    Median: {cont_stats['median']:.4f}")
                logger.info(f"    Q25-Q75: [{cont_stats['q25']:.4f}, {cont_stats['q75']:.4f}]")
                
                cat_dist = stats['category_distribution']
                logger.info(f"    Category Distribution:")
                logger.info(f"      Superior (0.0-0.333): {cat_dist['superior']} slices")
                logger.info(f"      Middle (0.333-0.667): {cat_dist['middle']} slices")
                logger.info(f"      Inferior (0.667-1.0): {cat_dist['inferior']} slices")
        
        if 'errors' in report and report['errors']:
            logger.warning(f"\nErrors encountered ({len(report['errors'])}):")
            for error in report['errors'][:10]:  # Show first 10 errors
                logger.warning(f"  - {error}")
            if len(report['errors']) > 10:
                logger.warning(f"  ... and {len(report['errors']) - 10} more errors")
        
        logger.info("\n" + "=" * 80)


def main(args):
    """
    Main execution function.
    """
    logger.info("Initializing Continuous Location Label Generator...")
    
    generator = ContinuousLocationLabelGenerator(
        data_dir=args.data_dir,
        original_ct_dir=args.original_ct_dir,
        output_report_path=args.output_report
    )
    
    # Process the dataset
    generator.process_dataset()
    
    # Generate validation report
    report = generator.generate_validation_report()
    generator.print_validation_summary(report)
    generator.save_validation_report(report)
    
    logger.info("\n✅ All done! The dataset has been updated with continuous location labels.")
    logger.info("Original 'anatomical_location' field has been preserved for backward compatibility.")
    logger.info("New fields added:")
    logger.info("  - 'anatomical_location_continuous': Float value in [0.0, 1.0]")
    logger.info("  - 'anatomical_location_category': String ('superior', 'middle', 'inferior')")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate continuous anatomical location labels for existing dataset"
    )
    
    parser.add_argument(
        '--data_dir',
        type=str,
        default='/vol/bitbucket/mz325/totalseg_location_recognition_data/',
        help='Path to the existing location recognition dataset'
    )
    parser.add_argument(
        '--original_ct_dir',
        type=str,
        default='/vol/bitbucket/mz325/totalseg_data',
        help='Root directory of the original TotalSegmentator data'
    )
    parser.add_argument(
        '--output_report',
        type=str,
        default='/vol/bitbucket/mz325/projects/dinov3-main/validation_report_continuous_labels.json',
        help='Path to save the validation report (optional)'
    )
    
    args = parser.parse_args()
    main(args)