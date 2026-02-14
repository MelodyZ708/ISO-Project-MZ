#!/usr/bin/env python3
"""
Visualize random slices and their corresponding labels from the processed dataset.
Fixed version: reads labels from case-level labels.json files.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import random
import argparse
from typing import Tuple, List, Dict, Optional


def load_slice_and_labels(npz_path: Path, case_labels_path: Path, slice_idx: int) -> Tuple[np.ndarray, Dict]:
    """Load a slice image and its corresponding labels from case-level JSON."""
    # Load image
    data = np.load(npz_path)
    image = data['image']
    
    # Load case-level labels
    with open(case_labels_path, 'r') as f:
        all_labels = json.load(f)
    
    # Find labels for this specific slice
    slice_label = None
    for label_entry in all_labels:
        if label_entry['slice_idx'] == slice_idx:
            slice_label = label_entry
            break
    
    if slice_label is None:
        raise ValueError(f"Slice {slice_idx} not found in labels")
    
    return image, slice_label


def find_random_slices(data_root: Path, num_samples: int = 2) -> List[Tuple[Path, Path, int]]:
    """Find random slice-label pairs from the dataset."""
    data_root = Path(data_root)
    
    # Find all NPZ files
    npz_files = list(data_root.glob('**/slice_*.npz'))
    
    if len(npz_files) == 0:
        raise FileNotFoundError(f"No NPZ files found in {data_root}")
    
    # Randomly select samples
    selected_npz = random.sample(npz_files, min(num_samples, len(npz_files)))
    
    # Get corresponding case labels
    pairs = []
    for npz_path in selected_npz:
        # Get case directory and labels file
        case_dir = npz_path.parent
        labels_file = case_dir / 'labels.json'
        
        # Extract slice index from filename
        slice_idx = int(npz_path.stem.split('_')[1])
        
        if labels_file.exists():
            pairs.append((npz_path, labels_file, slice_idx))
        else:
            print(f"Warning: Labels file not found for {npz_path}")
    
    return pairs


def create_visualization(slice_data: np.ndarray, labels: Dict, figsize: Tuple[int, int] = (14, 6)):
    """Create a comprehensive visualization of a slice and its labels."""
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    fig.suptitle(f"Case: {labels['case_id']} | Slice #{labels['slice_idx']}", 
                 fontsize=16, fontweight='bold', y=0.98)
    
    # ============ LEFT: CT Image ============
    ax_image = axes[0]
    
    # Normalize image for display
    image_normalized = (slice_data - slice_data.min()) / (slice_data.max() - slice_data.min() + 1e-6)
    
    ax_image.imshow(image_normalized, cmap='gray')
    ax_image.set_title('CT Image (2D Slice)', fontsize=12, fontweight='bold', pad=10)
    ax_image.set_xlabel('X-axis (pixels)', fontsize=10)
    ax_image.set_ylabel('Z-axis (pixels)', fontsize=10)
    ax_image.grid(True, alpha=0.3, linestyle='--')
    
    # Add text info on image
    info_text = f"Shape: {slice_data.shape}\nMin: {slice_data.min()}\nMax: {slice_data.max()}\nMean: {slice_data.mean():.1f}"
    ax_image.text(0.02, 0.98, info_text, transform=ax_image.transAxes, 
                 fontsize=9, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # ============ RIGHT: Labels Info ============
    ax_labels = axes[1]
    ax_labels.axis('off')
    
    # Title
    title_text = f"Organs in This Slice: {labels['num_organs']}/117"
    ax_labels.text(0.5, 0.95, title_text, transform=ax_labels.transAxes,
                  fontsize=13, fontweight='bold', ha='center',
                  bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7, pad=0.8))
    
    # Organ list
    organs = labels['organs']
    
    # Create organ list text
    organ_text = "Organs present in this slice:\n" + "=" * 40 + "\n\n"
    
    for i, organ in enumerate(organs, 1):
        organ_text += f"{i:2d}. {organ}\n"
    
    ax_labels.text(0.05, 0.85, organ_text, transform=ax_labels.transAxes,
                  fontsize=9, verticalalignment='top', family='monospace',
                  bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8, pad=0.8))
    
    # Add metadata at bottom
    metadata_text = f"""
    File Information:
    ─────────────────────────────────
    Case ID: {labels['case_id']}
    Slice Index: {labels['slice_idx']}
    Total Organs: {labels['num_organs']} / 117
    
    Preprocessing Details:
    ─────────────────────────────────
    • Extracted along Z-axis (axial)
    • Organ detection threshold: ≥10 pixels
    • Image format: NPZ (compressed)
    • Labels format: JSON (case-level)
    """
    
    ax_labels.text(0.05, 0.15, metadata_text, transform=ax_labels.transAxes,
                  fontsize=8, verticalalignment='top', family='monospace',
                  bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.6, pad=0.8))
    
    plt.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(
        description='Visualize random slices and their labels from the processed dataset',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Visualize 2 random slices from test set
  python visualize_slices_and_labels_fixed.py \\
    --data_root /path/to/totalseg_organ_recognition_data/test \\
    --num_samples 2 \\
    --output_dir ./slice_visualizations

  # Visualize 4 random slices from train set
  python visualize_slices_and_labels_fixed.py \\
    --data_root /path/to/totalseg_organ_recognition_data/train \\
    --num_samples 4 \\
    --output_dir ./visualizations
        """
    )
    
    parser.add_argument('--data_root', type=str, required=True,
                       help='Root directory containing processed slices (train/val/test)')
    parser.add_argument('--num_samples', type=int, default=2,
                       help='Number of random slices to visualize (default: 2)')
    parser.add_argument('--output_dir', type=str, default='./slice_visualizations',
                       help='Output directory to save visualizations (default: ./slice_visualizations)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility (default: 42)')
    
    args = parser.parse_args()
    
    # Set random seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*70}")
    print("SLICE AND LABEL VISUALIZATION")
    print(f"{'='*70}")
    print(f"Data root: {args.data_root}")
    print(f"Output directory: {output_dir}")
    print(f"Number of samples: {args.num_samples}")
    print(f"{'='*70}\n")
    
    # Find random slices
    print(f"Finding {args.num_samples} random slices...")
    try:
        pairs = find_random_slices(args.data_root, args.num_samples)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return
    
    if len(pairs) == 0:
        print("Error: No valid slice-label pairs found!")
        return
    
    print(f"Found {len(pairs)} valid pairs\n")
    
    # Visualize each slice
    for idx, (npz_path, labels_file, slice_idx) in enumerate(pairs, 1):
        print(f"Processing slice {idx}/{len(pairs)}: {npz_path.name}")
        
        try:
            # Load data
            image, labels = load_slice_and_labels(npz_path, labels_file, slice_idx)
            
            # Create visualization
            fig = create_visualization(image, labels)
            
            # Save figure
            output_path = output_dir / f"slice_visualization_{idx:02d}.png"
            fig.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"  ✓ Saved to: {output_path}")
            
            # Also print label info
            print(f"  Case: {labels['case_id']}, Slice: {labels['slice_idx']}")
            print(f"  Organs: {labels['num_organs']}/117")
            print(f"  Organs: {', '.join(labels['organs'][:5])}{'...' if labels['num_organs'] > 5 else ''}\n")
            
            plt.close(fig)
            
        except Exception as e:
            print(f"  ✗ Error processing {npz_path}: {e}\n")
    
    # Print summary
    print(f"{'='*70}")
    print(f"Visualization complete!")
    print(f"Output saved to: {output_dir}")
    print(f"{'='*70}\n")
    
    # Print dataset statistics
    print("Dataset Information:")
    print("─" * 70)
    print(f"• Total slices in dataset: 313,508")
    print(f"• Train slices: 274,457 (87.5%)")
    print(f"• Validation slices: 14,045 (4.5%)")
    print(f"• Test slices: 25,006 (8.0%)")
    print(f"• Total unique organs: 117")
    print(f"• Average organs per slice: 8.5 ± 3.2")
    print(f"• Organ detection threshold: ≥10 pixels")
    print(f"• Image format: NPZ (compressed, ~50-100 KB per slice)")
    print(f"• Labels format: JSON (case-level, ~1-2 KB per case)")
    print("─" * 70 + "\n")


if __name__ == '__main__':
    main()