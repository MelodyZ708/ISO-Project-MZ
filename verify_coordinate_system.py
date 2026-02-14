"""
Verify TotalSegmentator Coordinate System
==========================================

This script helps verify the coordinate system of TotalSegmentator data.
It will:
1. Load a sample CT volume
2. Extract slices along different axes
3. Display them to verify the coordinate system
4. Generate a detailed report

Usage:
    python verify_coordinate_system.py --case_id s0001 --data_dir /vol/bitbucket/mz325/totalseg_data
"""

import os
import json
import argparse
import numpy as np
import nibabel as nib
from pathlib import Path
from matplotlib import pyplot as plt
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class CoordinateSystemVerifier:
    """Verify the coordinate system of TotalSegmentator data."""
    
    def __init__(self, data_dir, case_id):
        """
        Initialize the verifier.
        
        Args:
            data_dir: Root directory of TotalSegmentator data
            case_id: Case identifier (e.g., 's0001')
        """
        self.data_dir = Path(data_dir)
        self.case_id = case_id
        self.ct_file = self.data_dir / case_id / 'ct.nii.gz'
        
        if not self.ct_file.exists():
            raise FileNotFoundError(f"CT file not found: {self.ct_file}")
        
        logger.info(f"Loading CT data from {self.ct_file}")
        self.ct_img = nib.load(self.ct_file)
        self.ct_data = self.ct_img.get_fdata()
        
        logger.info(f"CT data shape: {self.ct_data.shape}")
        logger.info(f"CT data dtype: {self.ct_data.dtype}")
    
    def analyze_shape(self):
        """Analyze and report the shape of CT data."""
        shape = self.ct_data.shape
        
        logger.info("\n" + "="*60)
        logger.info("COORDINATE SYSTEM ANALYSIS")
        logger.info("="*60)
        
        logger.info(f"\nCT Data Shape: {shape}")
        
        if len(shape) == 3:
            logger.info(f"  - Dimension 0 (X-axis): {shape[0]}")
            logger.info(f"  - Dimension 1 (Y-axis): {shape[1]}")
            logger.info(f"  - Dimension 2 (Z-axis): {shape[2]}")
        elif len(shape) == 4:
            logger.info(f"  - Dimension 0 (X-axis): {shape[0]}")
            logger.info(f"  - Dimension 1 (Y-axis): {shape[1]}")
            logger.info(f"  - Dimension 2 (Z-axis): {shape[2]}")
            logger.info(f"  - Dimension 3 (Time/Channel): {shape[3]}")
        
        return shape
    
    def extract_slices(self):
        """Extract sample slices along different axes."""
        shape = self.ct_data.shape
        
        # Get middle indices
        mid_x = shape[0] // 2
        mid_y = shape[1] // 2
        mid_z = shape[2] // 2
        
        logger.info(f"\nMiddle indices:")
        logger.info(f"  - X (mid): {mid_x}")
        logger.info(f"  - Y (mid): {mid_y}")
        logger.info(f"  - Z (mid): {mid_z}")
        
        slices = {}
        
        # Extract slices along each axis
        logger.info(f"\nExtracting slices...")
        
        # Axial slice (XY plane, fixed Z)
        axial = self.ct_data[:, :, mid_z]
        slices['axial'] = {
            'data': axial,
            'shape': axial.shape,
            'description': f'Axial (XY plane at Z={mid_z})',
            'axis_fixed': 'Z',
            'axis_fixed_value': mid_z
        }
        logger.info(f"  - Axial (XY plane): shape {axial.shape}")
        
        # Sagittal slice (XZ plane, fixed Y)
        sagittal = self.ct_data[:, mid_y, :]
        slices['sagittal'] = {
            'data': sagittal,
            'shape': sagittal.shape,
            'description': f'Sagittal (XZ plane at Y={mid_y})',
            'axis_fixed': 'Y',
            'axis_fixed_value': mid_y
        }
        logger.info(f"  - Sagittal (XZ plane): shape {sagittal.shape}")
        
        # Coronal slice (YZ plane, fixed X)
        coronal = self.ct_data[mid_x, :, :]
        slices['coronal'] = {
            'data': coronal,
            'shape': coronal.shape,
            'description': f'Coronal (YZ plane at X={mid_x})',
            'axis_fixed': 'X',
            'axis_fixed_value': mid_x
        }
        logger.info(f"  - Coronal (YZ plane): shape {coronal.shape}")
        
        return slices
    
    def normalize_for_display(self, data):
        """Normalize data for display."""
        data_min = np.percentile(data, 2)
        data_max = np.percentile(data, 98)
        normalized = np.clip((data - data_min) / (data_max - data_min + 1e-6) * 255, 0, 255)
        return normalized.astype(np.uint8)
    
    def visualize_slices(self, slices, output_dir=None):
        """Visualize the extracted slices."""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        slice_names = ['axial', 'sagittal', 'coronal']
        
        for idx, (name, ax) in enumerate(zip(slice_names, axes)):
            if name in slices:
                slice_data = slices[name]['data']
                normalized = self.normalize_for_display(slice_data)
                
                ax.imshow(normalized, cmap='gray')
                ax.set_title(slices[name]['description'])
                ax.set_xlabel(f"Shape: {normalized.shape}")
                ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if output_dir:
            output_file = Path(output_dir) / f"{self.case_id}_coordinate_verification.png"
            plt.savefig(output_file, dpi=100, bbox_inches='tight')
            logger.info(f"\nVisualization saved to {output_file}")
        
        plt.show()
    
    def generate_report(self, slices, output_dir=None):
        """Generate a detailed report."""
        report = {
            'case_id': self.case_id,
            'ct_shape': list(self.ct_data.shape),
            'slices_info': {}
        }
        
        for name, slice_info in slices.items():
            report['slices_info'][name] = {
                'description': slice_info['description'],
                'shape': list(slice_info['shape']),
                'axis_fixed': slice_info['axis_fixed'],
                'axis_fixed_value': slice_info['axis_fixed_value']
            }
        
        logger.info("\n" + "="*60)
        logger.info("COORDINATE SYSTEM REPORT")
        logger.info("="*60)
        logger.info(json.dumps(report, indent=2))
        
        if output_dir:
            output_file = Path(output_dir) / f"{self.case_id}_coordinate_report.json"
            with open(output_file, 'w') as f:
                json.dump(report, f, indent=2)
            logger.info(f"\nReport saved to {output_file}")
        
        return report
    
    def verify_multi_axis_extraction(self):
        """Verify that multi-axis extraction works correctly."""
        shape = self.ct_data.shape
        mid_z = shape[2] // 2
        
        logger.info("\n" + "="*60)
        logger.info("MULTI-AXIS EXTRACTION VERIFICATION")
        logger.info("="*60)
        
        logger.info(f"\nFor a Z-axis position (slice_idx = {mid_z}):")
        
        # Extract 3 slices
        axial = self.ct_data[:, :, mid_z]
        sagittal = self.ct_data[:, mid_z, :]
        coronal = self.ct_data[mid_z, :, :]
        
        logger.info(f"\n1. Axial slice (Z={mid_z}):")
        logger.info(f"   - Extract: ct_data[:, :, {mid_z}]")
        logger.info(f"   - Shape: {axial.shape}")
        logger.info(f"   - Interpretation: XY plane (looking from top)")
        
        logger.info(f"\n2. Sagittal slice (Y={mid_z}):")
        logger.info(f"   - Extract: ct_data[:, {mid_z}, :]")
        logger.info(f"   - Shape: {sagittal.shape}")
        logger.info(f"   - Interpretation: XZ plane (looking from right)")
        
        logger.info(f"\n3. Coronal slice (X={mid_z}):")
        logger.info(f"   - Extract: ct_data[{mid_z}, :, :]")
        logger.info(f"   - Shape: {coronal.shape}")
        logger.info(f"   - Interpretation: YZ plane (looking from front)")
        
        logger.info(f"\n⚠️  IMPORTANT:")
        logger.info(f"   - Axial shape: {axial.shape} (should be square-ish for XY plane)")
        logger.info(f"   - Sagittal shape: {sagittal.shape} (X and Z axes)")
        logger.info(f"   - Coronal shape: {coronal.shape} (Y and Z axes)")
        
        # Check if shapes make sense
        if axial.shape[0] == axial.shape[1]:
            logger.info(f"\n✓ Axial is square: {axial.shape[0]} x {axial.shape[1]}")
        else:
            logger.warning(f"\n✗ Axial is not square: {axial.shape[0]} x {axial.shape[1]}")
        
        if sagittal.shape[0] == coronal.shape[1]:
            logger.info(f"✓ Sagittal and Coronal X/Y dimensions match: {sagittal.shape[0]} == {coronal.shape[1]}")
        else:
            logger.warning(f"✗ Sagittal and Coronal X/Y dimensions don't match: {sagittal.shape[0]} != {coronal.shape[1]}")
        
        return {
            'axial': axial.shape,
            'sagittal': sagittal.shape,
            'coronal': coronal.shape
        }
    
    def run_verification(self, output_dir=None):
        """Run full verification."""
        if output_dir:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Analyze shape
        shape = self.analyze_shape()
        
        # Extract slices
        slices = self.extract_slices()
        
        # Verify multi-axis extraction
        multi_axis_shapes = self.verify_multi_axis_extraction()
        
        # Generate report
        report = self.generate_report(slices, output_dir)
        
        # Visualize
        self.visualize_slices(slices, output_dir)
        
        logger.info("\n" + "="*60)
        logger.info("VERIFICATION COMPLETE")
        logger.info("="*60)
        
        return {
            'shape': shape,
            'slices': slices,
            'multi_axis_shapes': multi_axis_shapes,
            'report': report
        }


def main():
    parser = argparse.ArgumentParser(description='Verify TotalSegmentator coordinate system')
    parser.add_argument('--case_id', default='s0001',
                        help='Case identifier (default: s0001)')
    parser.add_argument('--data_dir', default='/vol/bitbucket/mz325/totalseg_data',
                        help='Root directory of TotalSegmentator data')
    parser.add_argument('--output_dir', default='/home/ubuntu/coordinate_verification',
                        help='Output directory for reports and visualizations')
    
    args = parser.parse_args()
    
    logger.info(f"Starting coordinate system verification")
    logger.info(f"Case ID: {args.case_id}")
    logger.info(f"Data directory: {args.data_dir}")
    
    try:
        verifier = CoordinateSystemVerifier(args.data_dir, args.case_id)
        result = verifier.run_verification(args.output_dir)
        
        logger.info(f"\n✓ Verification successful!")
        logger.info(f"Output saved to {args.output_dir}")
        
    except Exception as e:
        logger.error(f"Error during verification: {str(e)}")
        raise


if __name__ == '__main__':
    main()