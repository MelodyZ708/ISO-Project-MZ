"""
Visualize NPZ Slices to PNG Images
==================================

This script converts NPZ files (medical imaging slices) to PNG images for visualization.
You can visualize a single slice, all slices in a case, or all slices in a split.

Usage:
    # Visualize a single slice
    python visualize_npz_slices.py --npz_file /path/to/slice_0311.npz
    
    # Visualize all slices in a case
    python visualize_npz_slices.py --case_dir /path/to/s1366/
    
    # Visualize all slices in a split
    python visualize_npz_slices.py --split_dir /path/to/train/
"""

import os
import json
import argparse
import numpy as np
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class NPZVisualizer:
    """Visualize NPZ medical imaging slices."""
    
    @staticmethod
    def load_npz(npz_file):
        """Load NPZ file and extract image."""
        data = np.load(npz_file)
        image = data['image']
        return image
    
    @staticmethod
    def normalize_image(image, method='minmax'):
        """
        Normalize image to 0-255 range.
        
        Args:
            image: Input image array
            method: 'minmax' or 'percentile'
        """
        if method == 'minmax':
            img_min, img_max = image.min(), image.max()
        elif method == 'percentile':
            img_min, img_max = np.percentile(image, [2, 98])
        else:
            raise ValueError(f"Unknown normalization method: {method}")
        
        normalized = np.clip((image - img_min) / (img_max - img_min + 1e-6) * 255, 0, 255)
        return normalized.astype(np.uint8)
    
    @staticmethod
    def save_as_png(image, output_path, normalize=True):
        """
        Save image as PNG file.
        
        Args:
            image: Input image array (2D)
            output_path: Path to save PNG file
            normalize: Whether to normalize image
        """
        if normalize:
            image = NPZVisualizer.normalize_image(image)
        
        # Convert to PIL Image and save
        pil_image = Image.fromarray(image, mode='L')  # 'L' for grayscale
        pil_image.save(output_path)
        logger.info(f"Saved: {output_path}")
    
    @staticmethod
    def visualize_single_slice(npz_file, output_dir=None):
        """
        Visualize a single NPZ slice.
        
        Args:
            npz_file: Path to NPZ file
            output_dir: Directory to save PNG (default: same as NPZ file)
        """
        npz_file = Path(npz_file)
        
        if not npz_file.exists():
            logger.error(f"NPZ file not found: {npz_file}")
            return
        
        # Load image
        image = NPZVisualizer.load_npz(npz_file)
        logger.info(f"Loaded image shape: {image.shape}, dtype: {image.dtype}")
        
        # Determine output path
        if output_dir is None:
            output_dir = npz_file.parent
        else:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
        
        # Fix: Properly construct the output path
        output_filename = npz_file.stem.replace('.nii', '') + '.png'
        output_path = output_dir / output_filename
        
        # Save as PNG
        NPZVisualizer.save_as_png(image, output_path)
        logger.info(f"Visualization complete: {output_path}")
    
    @staticmethod
    def visualize_case(case_dir, output_dir=None):
        """
        Visualize all slices in a case.
        
        Args:
            case_dir: Directory containing slice_*.npz files
            output_dir: Directory to save PNGs (default: same as case_dir)
        """
        case_dir = Path(case_dir)
        
        if not case_dir.exists():
            logger.error(f"Case directory not found: {case_dir}")
            return
        
        # Find all NPZ files
        npz_files = sorted(case_dir.glob('slice_*.npz'))
        
        if not npz_files:
            logger.warning(f"No NPZ files found in {case_dir}")
            return
        
        logger.info(f"Found {len(npz_files)} slices in {case_dir}")
        
        # Determine output directory
        if output_dir is None:
            output_dir = case_dir
        else:
            output_dir = Path(output_dir)
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Visualize each slice
        for npz_file in tqdm(npz_files, desc="Visualizing slices"):
            try:
                image = NPZVisualizer.load_npz(npz_file)
                output_filename = npz_file.stem.replace('.nii', '') + '.png'
                output_path = output_dir / output_filename
                NPZVisualizer.save_as_png(image, output_path)
            except Exception as e:
                logger.error(f"Error processing {npz_file}: {str(e)}")
        
        logger.info(f"Visualization complete! Saved to {output_dir}")
    
    @staticmethod
    def visualize_split(split_dir, output_base_dir=None, max_cases=None):
        """
        Visualize all slices in a split (train/val/test).
        
        Args:
            split_dir: Directory containing case subdirectories
            output_base_dir: Base directory to save PNGs (default: same as split_dir)
            max_cases: Maximum number of cases to process (None for all)
        """
        split_dir = Path(split_dir)
        
        if not split_dir.exists():
            logger.error(f"Split directory not found: {split_dir}")
            return
        
        # Find all case directories
        case_dirs = sorted([d for d in split_dir.iterdir() if d.is_dir()])
        
        if max_cases is not None:
            case_dirs = case_dirs[:max_cases]
        
        logger.info(f"Found {len(case_dirs)} cases in {split_dir}")
        
        # Visualize each case
        for case_dir in tqdm(case_dirs, desc="Processing cases"):
            if output_base_dir is None:
                case_output_dir = case_dir
            else:
                case_output_dir = Path(output_base_dir) / case_dir.name
            
            NPZVisualizer.visualize_case(case_dir, output_dir=case_output_dir)
        
        logger.info(f"All visualizations complete!")


def main():
    parser = argparse.ArgumentParser(description='Visualize NPZ medical imaging slices')
    
    # Create mutually exclusive group for input options
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('--npz_file', type=str,
                            help='Path to a single NPZ file')
    input_group.add_argument('--case_dir', type=str,
                            help='Path to case directory containing slice_*.npz files')
    input_group.add_argument('--split_dir', type=str,
                            help='Path to split directory (train/val/test)')
    
    parser.add_argument('--output_dir', type=str, default=None,
                       help='Output directory for PNG files (default: same as input)')
    parser.add_argument('--max_cases', type=int, default=None,
                       help='Maximum number of cases to process (for split_dir only)')
    
    args = parser.parse_args()
    
    logger.info("Starting NPZ visualization...")
    
    if args.npz_file:
        logger.info(f"Visualizing single slice: {args.npz_file}")
        NPZVisualizer.visualize_single_slice(args.npz_file, args.output_dir)
    
    elif args.case_dir:
        logger.info(f"Visualizing case: {args.case_dir}")
        NPZVisualizer.visualize_case(args.case_dir, args.output_dir)
    
    elif args.split_dir:
        logger.info(f"Visualizing split: {args.split_dir}")
        NPZVisualizer.visualize_split(args.split_dir, args.output_dir, args.max_cases)


if __name__ == '__main__':
    main()