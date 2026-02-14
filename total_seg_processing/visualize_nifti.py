"""
Visualize NIfTI Medical Imaging Files
=====================================

This script converts NIfTI files (3D medical imaging volumes) to PNG slices for visualization.
Supports both CT and MRI volumes.

Usage:
    # Visualize all slices from a NIfTI file
    python visualize_nifti.py --nifti_file /path/to/ct.nii.gz --output_dir /path/to/output/
    
    # Visualize specific slices
    python visualize_nifti.py --nifti_file /path/to/ct.nii.gz --output_dir /path/to/output/ --start_slice 100 --end_slice 150
    
    # Create a montage of slices
    python visualize_nifti.py --nifti_file /path/to/ct.nii.gz --output_dir /path/to/output/ --montage --montage_cols 5
"""

import os
import argparse
import numpy as np
import nibabel as nib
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


class NIfTIVisualizer:
    """Visualize NIfTI medical imaging volumes."""
    
    @staticmethod
    def load_nifti(nifti_file):
        """Load NIfTI file and extract data."""
        img = nib.load(nifti_file)
        data = img.get_fdata()
        return data, img
    
    @staticmethod
    def normalize_image(image, method='percentile'):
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
        
        # Handle case where all values are the same
        if img_max == img_min:
            normalized = np.zeros_like(image, dtype=np.uint8)
        else:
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
            image = NIfTIVisualizer.normalize_image(image)
        
        # Convert to PIL Image and save
        pil_image = Image.fromarray(image, mode='L')  # 'L' for grayscale
        pil_image.save(output_path)
    
    @staticmethod
    def visualize_nifti(nifti_file, output_dir, start_slice=None, end_slice=None, axis=2):
        """
        Visualize all slices from a NIfTI file.
        
        Args:
            nifti_file: Path to NIfTI file
            output_dir: Directory to save PNG files
            start_slice: Starting slice index (default: 0)
            end_slice: Ending slice index (default: last slice)
            axis: Axis along which to slice (0=X, 1=Y, 2=Z)
        """
        nifti_file = Path(nifti_file)
        output_dir = Path(output_dir)
        
        if not nifti_file.exists():
            logger.error(f"NIfTI file not found: {nifti_file}")
            return
        
        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load NIfTI file
        logger.info(f"Loading NIfTI file: {nifti_file}")
        data, img = NIfTIVisualizer.load_nifti(nifti_file)
        logger.info(f"Volume shape: {data.shape}, dtype: {data.dtype}")
        
        # Determine slice range
        num_slices = data.shape[axis]
        if start_slice is None:
            start_slice = 0
        if end_slice is None:
            end_slice = num_slices
        
        logger.info(f"Extracting slices {start_slice} to {end_slice} (axis={axis})")
        
        # Extract and save slices
        for slice_idx in tqdm(range(start_slice, end_slice), desc="Saving slices"):
            try:
                # Extract 2D slice
                if axis == 0:
                    slice_2d = data[slice_idx, :, :]
                elif axis == 1:
                    slice_2d = data[:, slice_idx, :]
                elif axis == 2:
                    slice_2d = data[:, :, slice_idx]
                else:
                    raise ValueError(f"Invalid axis: {axis}")
                
                # Save as PNG
                output_path = output_dir / f'slice_{slice_idx:04d}.png'
                NIfTIVisualizer.save_as_png(slice_2d, output_path)
                
            except Exception as e:
                logger.error(f"Error processing slice {slice_idx}: {str(e)}")
        
        logger.info(f"Visualization complete! Saved to {output_dir}")
        logger.info(f"Total slices saved: {end_slice - start_slice}")
    
    @staticmethod
    def create_montage(nifti_file, output_path, num_slices=20, axis=2):
        """
        Create a montage (grid) of slices from a NIfTI file.
        
        Args:
            nifti_file: Path to NIfTI file
            output_path: Path to save montage image
            num_slices: Number of slices to include in montage
            axis: Axis along which to slice
        """
        nifti_file = Path(nifti_file)
        output_path = Path(output_path)
        
        if not nifti_file.exists():
            logger.error(f"NIfTI file not found: {nifti_file}")
            return
        
        # Load NIfTI file
        logger.info(f"Loading NIfTI file: {nifti_file}")
        data, img = NIfTIVisualizer.load_nifti(nifti_file)
        
        # Get evenly spaced slice indices
        total_slices = data.shape[axis]
        slice_indices = np.linspace(0, total_slices - 1, num_slices, dtype=int)
        
        logger.info(f"Creating montage with {num_slices} slices")
        
        # Extract slices
        slices = []
        for slice_idx in slice_indices:
            if axis == 0:
                slice_2d = data[slice_idx, :, :]
            elif axis == 1:
                slice_2d = data[:, slice_idx, :]
            elif axis == 2:
                slice_2d = data[:, :, slice_idx]
            
            # Normalize
            slice_normalized = NIfTIVisualizer.normalize_image(slice_2d)
            slices.append(slice_normalized)
        
        # Create montage using matplotlib
        cols = 5
        rows = (num_slices + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(15, 3 * rows))
        axes = axes.flatten()
        
        for idx, (ax, slice_2d) in enumerate(zip(axes, slices)):
            ax.imshow(slice_2d, cmap='gray')
            ax.set_title(f'Slice {slice_indices[idx]}')
            ax.axis('off')
        
        # Hide unused subplots
        for idx in range(len(slices), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"Montage saved to {output_path}")
        plt.close()


def main():
    parser = argparse.ArgumentParser(description='Visualize NIfTI medical imaging files')
    
    parser.add_argument('--nifti_file', type=str, required=True,
                       help='Path to NIfTI file (.nii or .nii.gz)')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory for PNG files')
    parser.add_argument('--start_slice', type=int, default=None,
                       help='Starting slice index (default: 0)')
    parser.add_argument('--end_slice', type=int, default=None,
                       help='Ending slice index (default: last slice)')
    parser.add_argument('--axis', type=int, default=2,
                       help='Axis along which to slice (0=X, 1=Y, 2=Z, default: 2)')
    parser.add_argument('--montage', action='store_true',
                       help='Create a montage image instead of individual slices')
    parser.add_argument('--montage_num', type=int, default=20,
                       help='Number of slices in montage (default: 20)')
    
    args = parser.parse_args()
    
    logger.info("Starting NIfTI visualization...")
    
    if args.montage:
        montage_output = Path(args.output_dir) / 'montage.png'
        NIfTIVisualizer.create_montage(
            args.nifti_file,
            montage_output,
            num_slices=args.montage_num,
            axis=args.axis
        )
    else:
        NIfTIVisualizer.visualize_nifti(
            args.nifti_file,
            args.output_dir,
            start_slice=args.start_slice,
            end_slice=args.end_slice,
            axis=args.axis
        )


if __name__ == '__main__':
    main()