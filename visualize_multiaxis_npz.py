#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
================================================================================
Multi-Axis Organ Data Visualization Script (v2)
================================================================================

This script visualizes the multi-axis organ recognition data stored in .npz files.
It displays Axial, Sagittal, and Coronal views side by side.

The .npz file contains a single 'image' key with shape (3, 224, 224)
where the 3 channels represent [Axial, Sagittal, Coronal] views.

Usage:
    python visualize_multiaxis_npz_v2.py \
        --npz_path /vol/bitbucket/mz325/totalseg_organ_recognition_data_multiaxis/train/s0001/s0001_slice_0000.npz \
        --output_dir /vol/bitbucket/mz325/visualization_results/

Or visualize all slices in a case:
    python visualize_multiaxis_npz_v2.py \
        --case_dir /vol/bitbucket/mz325/totalseg_organ_recognition_data_multiaxis/train/s0001/ \
        --output_dir /vol/bitbucket/mz325/visualization_results/
"""

import argparse
import json
import logging
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class MultiAxisNPZVisualizer:
    """Visualize multi-axis organ recognition data from .npz files."""
    
    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def load_npz(self, npz_path):
        """
        Load and inspect .npz file.
        
        Args:
            npz_path: Path to .npz file
            
        Returns:
            Dictionary with file contents and metadata
        """
        npz_path = Path(npz_path)
        
        if not npz_path.exists():
            logger.error(f"File not found: {npz_path}")
            return None
        
        try:
            data = np.load(npz_path)
            
            logger.info(f"\n{'='*80}")
            logger.info(f"NPZ File: {npz_path.name}")
            logger.info(f"{'='*80}")
            logger.info(f"\nFile contents:")
            
            result = {}
            for key in data.files:
                value = data[key]
                logger.info(f"  {key}: shape={value.shape}, dtype={value.dtype}")
                result[key] = value
            
            return result
        
        except Exception as e:
            logger.error(f"Error loading {npz_path}: {e}")
            return None
    
    def normalize_image(self, img):
        """Normalize image for better visualization."""
        img_min = np.percentile(img, 2)
        img_max = np.percentile(img, 98)
        normalized = np.clip((img - img_min) / (img_max - img_min + 1e-8), 0, 1)
        return normalized
    
    def visualize_single_slice(self, npz_path, save_path=None):
        """
        Visualize a single slice with all 3 axes.
        
        Args:
            npz_path: Path to .npz file
            save_path: Path to save the visualization (optional)
        """
        data = self.load_npz(npz_path)
        
        if data is None:
            return
        
        # Extract image data
        image = data.get('image')
        
        if image is None:
            logger.error("Missing 'image' key in .npz file")
            logger.info(f"Available keys: {list(data.keys())}")
            return
        
        logger.info(f"Image shape: {image.shape}")
        
        # Check if image has 3 channels
        if image.ndim != 3 or image.shape[0] != 3:
            logger.error(f"Unexpected image shape: {image.shape}")
            logger.info("Expected shape: (3, 224, 224) for [Axial, Sagittal, Coronal]")
            return
        
        # Split into 3 views
        axial = image[0]      # (224, 224)
        sagittal = image[1]   # (224, 224)
        coronal = image[2]    # (224, 224)
        
        logger.info(f"Axial shape: {axial.shape}")
        logger.info(f"Sagittal shape: {sagittal.shape}")
        logger.info(f"Coronal shape: {coronal.shape}")
        
        # Normalize images
        axial_norm = self.normalize_image(axial)
        sagittal_norm = self.normalize_image(sagittal)
        coronal_norm = self.normalize_image(coronal)
        
        # Create figure
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Plot Axial
        axes[0].imshow(axial_norm, cmap='gray')
        axes[0].set_title('Axial (XY plane)', fontsize=12, fontweight='bold')
        axes[0].set_xlabel('X')
        axes[0].set_ylabel('Y')
        axes[0].grid(True, alpha=0.3)
        
        # Plot Sagittal
        axes[1].imshow(sagittal_norm, cmap='gray')
        axes[1].set_title('Sagittal (XZ plane)', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('X')
        axes[1].set_ylabel('Z')
        axes[1].grid(True, alpha=0.3)
        
        # Plot Coronal
        axes[2].imshow(coronal_norm, cmap='gray')
        axes[2].set_title('Coronal (YZ plane)', fontsize=12, fontweight='bold')
        axes[2].set_xlabel('Y')
        axes[2].set_ylabel('Z')
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save figure
        if save_path is None:
            npz_name = Path(npz_path).stem
            save_path = self.output_dir / f"{npz_name}_visualization.png"
        
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"✓ Visualization saved to: {save_path}")
        plt.close()
    
    def visualize_case(self, case_dir, max_slices=10):
        """
        Visualize multiple slices from a case.
        
        Args:
            case_dir: Directory containing .npz files for a case
            max_slices: Maximum number of slices to visualize
        """
        case_dir = Path(case_dir)
        
        if not case_dir.exists():
            logger.error(f"Directory not found: {case_dir}")
            return
        
        # Find all .npz files
        npz_files = sorted(list(case_dir.glob('*.npz')))
        
        if not npz_files:
            logger.error(f"No .npz files found in {case_dir}")
            return
        
        logger.info(f"\nFound {len(npz_files)} .npz files")
        logger.info(f"Visualizing first {min(max_slices, len(npz_files))} slices...")
        
        # Visualize a subset
        for i, npz_file in enumerate(npz_files[:max_slices]):
            logger.info(f"\n[{i+1}/{min(max_slices, len(npz_files))}] Processing {npz_file.name}")
            self.visualize_single_slice(npz_file)
    
    def inspect_npz(self, npz_path):
        """
        Inspect .npz file contents without visualization.
        
        Args:
            npz_path: Path to .npz file
        """
        data = self.load_npz(npz_path)
        
        if data is None:
            return
        
        logger.info(f"\nDetailed inspection:")
        
        for key, value in data.items():
            logger.info(f"\n{key}:")
            logger.info(f"  Shape: {value.shape}")
            logger.info(f"  Dtype: {value.dtype}")
            logger.info(f"  Min: {np.min(value):.4f}, Max: {np.max(value):.4f}")
            logger.info(f"  Mean: {np.mean(value):.4f}, Std: {np.std(value):.4f}")
            
            # For string data, print the content
            if value.dtype == object or value.dtype.kind == 'U':
                logger.info(f"  Content: {value}")


def main(args):
    """Main visualization function."""
    visualizer = MultiAxisNPZVisualizer(output_dir=args.output_dir)
    
    if args.npz_path:
        # Visualize single file
        logger.info(f"Visualizing single file: {args.npz_path}")
        visualizer.visualize_single_slice(args.npz_path)
        
        if args.inspect:
            visualizer.inspect_npz(args.npz_path)
    
    elif args.case_dir:
        # Visualize all files in a case
        logger.info(f"Visualizing case: {args.case_dir}")
        visualizer.visualize_case(args.case_dir, max_slices=args.max_slices)
    
    else:
        logger.error("Please provide either --npz_path or --case_dir")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Visualize multi-axis organ recognition data from .npz files"
    )
    
    parser.add_argument(
        '--npz_path',
        type=str,
        default=None,
        help='Path to a single .npz file to visualize'
    )
    parser.add_argument(
        '--case_dir',
        type=str,
        default=None,
        help='Path to a case directory containing .npz files'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help='Output directory to save visualizations'
    )
    parser.add_argument(
        '--max_slices',
        type=int,
        default=10,
        help='Maximum number of slices to visualize (for case_dir)'
    )
    parser.add_argument(
        '--inspect',
        action='store_true',
        help='Print detailed inspection of .npz file contents'
    )
    
    args = parser.parse_args()
    main(args)