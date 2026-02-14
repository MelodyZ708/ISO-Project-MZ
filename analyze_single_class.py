#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
====================================================================
Single Class Diagnostic & Analysis Script
====================================================================

This script provides detailed analysis for a specific class:
1. Count TP/FP/FN/TN in test set
2. Analyze prediction score distribution
3. Generate sample visualizations
4. Provide diagnostic insights

Usage:
    python analyze_single_class.py \
        --model_path /path/to/model.pth \
        --data_path /path/to/dataset \
        --class_name vertebrae_T9 \
        --output_dir /path/to/output
"""

import argparse
import json
import logging
import os
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

import dinov3.models.vision_transformer as vits

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# --- Dataset Class ---
class UniversalDataset(Dataset):
    """Dataset for loading test images and labels."""
    def __init__(self, data_dir, task_type, organ_mapping_path, transform=None):
        self.data_dir = Path(data_dir)
        self.task_type = task_type
        self.transform = transform
        self.slices, self.labels, self.image_paths = [], {}, {}

        with open(organ_mapping_path, "r") as f:
            self.organ_mapping = json.load(f)

        self.class_names = [name for name, _ in sorted(self.organ_mapping.items(), key=lambda x: x[1])]

        logging.info(f"Loading dataset from {data_dir}...")
        case_dirs = sorted([d for d in self.data_dir.iterdir() if d.is_dir()])
        for case_path in tqdm(case_dirs, desc="Loading cases"):
            labels_path = case_path / "labels.json"
            if not labels_path.exists(): 
                continue
            
            with open(labels_path, 'r') as f:
                case_labels = json.load(f)
            
            for slice_info in case_labels:
                slice_key = f"{case_path.name}_slice_{slice_info['slice_idx']:04d}"
                
                organ_vector = [0] * len(self.class_names)
                for organ_name in slice_info.get("organs", []):
                    if organ_name in self.organ_mapping:
                        organ_idx = self.organ_mapping[organ_name] - 1
                        organ_vector[organ_idx] = 1
                self.labels[slice_key] = torch.tensor(organ_vector, dtype=torch.float32)
                
                self.slices.append(slice_key)
                npz_path = case_path / f"slice_{slice_info['slice_idx']:04d}.npz"
                self.image_paths[slice_key] = npz_path

        logging.info(f"Loaded {len(self.slices)} slices.")

    def __len__(self):
        return len(self.slices)

    def __getitem__(self, idx):
        slice_key = self.slices[idx]
        npz_path = self.image_paths[slice_key]
        
        try:
            data = np.load(npz_path)
            image = data["image"]
        except FileNotFoundError:
            logger.error(f"FATAL: Image file not found at {npz_path}")
            raise
            
        if len(image.shape) == 2: 
            image = np.stack([image] * 3, axis=0)
        else: 
            image = image.transpose(2, 0, 1)
        
        image = (image - image.min()) / (image.max() - image.min() + 1e-8)
        image = torch.from_numpy(image).float()
        
        if self.transform:
            image = self.transform(image)
            
        return image, self.labels[slice_key], slice_key

# --- Model Loading ---
def load_model(model_path, num_classes):
    """Load DINOv3 model."""
    logger.info(f"Loading model from: {model_path}")
    model = vits.vit_small(patch_size=16)
    model.head = nn.Linear(model.embed_dim, num_classes)
    state_dict = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state_dict, strict=True)
    logger.info("Model loaded successfully.")
    return model

# --- Prediction ---
@torch.no_grad()
def get_predictions(model, loader, device):
    """Get predictions on test set."""
    model.eval()
    model.to(device)
    
    all_outputs, all_labels, all_slice_keys = [], [], []
    
    for images, labels, slice_keys in tqdm(loader, desc="Running model"):
        images = images.to(device)
        outputs = model(images)
        
        all_outputs.append(outputs.cpu())
        all_labels.append(labels)
        all_slice_keys.extend(slice_keys)
        
    all_outputs = torch.cat(all_outputs)
    all_labels = torch.cat(all_labels)
    
    all_scores = torch.sigmoid(all_outputs)
    all_preds = (all_scores > 0.5).int()

    return all_labels.numpy(), all_preds.numpy(), all_scores.numpy(), all_slice_keys

# --- Analysis ---
def analyze_single_class(dataset, y_true, y_pred, y_scores, slice_keys, 
                        class_name, class_idx, output_dir):
    """Analyze a single class in detail."""
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Extract predictions for this class
    true_class = y_true[:, class_idx]
    pred_class = y_pred[:, class_idx]
    scores = y_scores[:, class_idx]
    
    # Count TP/FP/FN/TN
    tp_indices = np.where((pred_class == 1) & (true_class == 1))[0]
    fp_indices = np.where((pred_class == 1) & (true_class == 0))[0]
    fn_indices = np.where((pred_class == 0) & (true_class == 1))[0]
    tn_indices = np.where((pred_class == 0) & (true_class == 0))[0]
    
    # Generate report
    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append(f"SINGLE CLASS ANALYSIS: {class_name}")
    report_lines.append("=" * 80)
    report_lines.append("")
    
    report_lines.append("CONFUSION MATRIX BREAKDOWN:")
    report_lines.append(f"  True Positives (TP):  {len(tp_indices):>8}")
    report_lines.append(f"  False Positives (FP): {len(fp_indices):>8}")
    report_lines.append(f"  False Negatives (FN): {len(fn_indices):>8}")
    report_lines.append(f"  True Negatives (TN):  {len(tn_indices):>8}")
    report_lines.append(f"  Total Samples:        {len(true_class):>8}")
    report_lines.append("")
    
    # Calculate metrics
    precision = len(tp_indices) / (len(tp_indices) + len(fp_indices)) if (len(tp_indices) + len(fp_indices)) > 0 else 0
    recall = len(tp_indices) / (len(tp_indices) + len(fn_indices)) if (len(tp_indices) + len(fn_indices)) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    report_lines.append("CALCULATED METRICS:")
    report_lines.append(f"  Precision: {precision:.4f}")
    report_lines.append(f"  Recall:    {recall:.4f}")
    report_lines.append(f"  F1-Score:  {f1:.4f}")
    report_lines.append("")
    
    # Score statistics
    report_lines.append("PREDICTION SCORE STATISTICS:")
    report_lines.append(f"  Mean score (all):     {scores.mean():.4f}")
    report_lines.append(f"  Std dev (all):        {scores.std():.4f}")
    if len(tp_indices) > 0:
        report_lines.append(f"  Mean score (TP):      {scores[tp_indices].mean():.4f}")
    if len(fp_indices) > 0:
        report_lines.append(f"  Mean score (FP):      {scores[fp_indices].mean():.4f}")
    if len(fn_indices) > 0:
        report_lines.append(f"  Mean score (FN):      {scores[fn_indices].mean():.4f}")
    if len(tn_indices) > 0:
        report_lines.append(f"  Mean score (TN):      {scores[tn_indices].mean():.4f}")
    report_lines.append("")
    
    # Diagnosis
    report_lines.append("DIAGNOSIS:")
    if len(tp_indices) == 0 and len(fn_indices) > 0:
        report_lines.append(f"  ⚠️  CRITICAL: Model NEVER predicts this class as positive!")
        report_lines.append(f"      All {len(fn_indices)} positive samples were missed (FN).")
        report_lines.append(f"      Mean prediction score for positives: {scores[fn_indices].mean():.4f}")
        report_lines.append("")
        report_lines.append("  Possible causes:")
        report_lines.append("    1. Class is too rare or hard to learn")
        report_lines.append("    2. Class imbalance - model biased toward negative")
        report_lines.append("    3. Poor feature representation for this class")
        report_lines.append("    4. Threshold (0.5) is too high for this class")
    elif len(fp_indices) > 0 and len(tp_indices) == 0:
        report_lines.append(f"  ⚠️  Model predicts this class but NEVER correctly!")
        report_lines.append(f"      All {len(fp_indices)} predictions were false positives.")
    elif len(tp_indices) > 0:
        report_lines.append(f"  ✓ Model can predict this class (TP: {len(tp_indices)})")
        report_lines.append(f"    Recall: {recall:.2%} - Missing {len(fn_indices)} positive samples")
    else:
        report_lines.append(f"  ✓ Class not present in test set or all correctly predicted as negative")
    
    report_lines.append("")
    report_lines.append("=" * 80)
    
    # Print and save report
    report_text = '\n'.join(report_lines)
    print("\n" + report_text)
    
    report_path = output_dir / f"{class_name}_analysis.txt"
    with open(report_path, 'w') as f:
        f.write(report_text)
    logger.info(f"Saved analysis to {report_path}")
    
    # Generate visualizations
    logger.info(f"Generating visualizations for {class_name}...")
    
    # 1. Score distribution plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histogram
    ax = axes[0]
    ax.hist(scores[true_class == 0], bins=50, alpha=0.6, label='Negative (GT)', color='blue')
    ax.hist(scores[true_class == 1], bins=50, alpha=0.6, label='Positive (GT)', color='red')
    ax.axvline(0.5, color='black', linestyle='--', linewidth=2, label='Decision Threshold (0.5)')
    ax.set_xlabel('Prediction Score')
    ax.set_ylabel('Frequency')
    ax.set_title(f'Score Distribution: {class_name}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Box plot
    ax = axes[1]
    data_to_plot = []
    labels_to_plot = []
    
    if len(tp_indices) > 0:
        data_to_plot.append(scores[tp_indices])
        labels_to_plot.append(f'TP\n(n={len(tp_indices)})')
    if len(fp_indices) > 0:
        data_to_plot.append(scores[fp_indices])
        labels_to_plot.append(f'FP\n(n={len(fp_indices)})')
    if len(fn_indices) > 0:
        data_to_plot.append(scores[fn_indices])
        labels_to_plot.append(f'FN\n(n={len(fn_indices)})')
    if len(tn_indices) > 0:
        data_to_plot.append(scores[tn_indices])
        labels_to_plot.append(f'TN\n(n={len(tn_indices)})')
    
    if data_to_plot:
        bp = ax.boxplot(data_to_plot, labels=labels_to_plot, patch_artist=True)
        for patch, color in zip(bp['boxes'], ['green', 'orange', 'red', 'blue']):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        ax.axhline(0.5, color='black', linestyle='--', linewidth=2, label='Threshold')
        ax.set_ylabel('Prediction Score')
        ax.set_title(f'Score Distribution by Type: {class_name}')
        ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plot_path = output_dir / f"{class_name}_score_distribution.png"
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    logger.info(f"Saved plot to {plot_path}")
    plt.close()
    
    # 2. Generate sample images for each type
    logger.info(f"Generating sample images...")
    
    for ex_type, indices in [('TP', tp_indices), ('FP', fp_indices), 
                             ('FN', fn_indices), ('TN', tn_indices)]:
        if len(indices) == 0:
            logger.info(f"  No {ex_type} samples to visualize")
            continue
        
        # Sample up to 3 examples
        sample_indices = random.sample(list(indices), min(len(indices), 3))
        
        fig, axes = plt.subplots(1, len(sample_indices), figsize=(len(sample_indices) * 4, 4))
        if len(sample_indices) == 1:
            axes = [axes]
        
        fig.suptitle(f'{class_name}: {ex_type} Examples (n={len(indices)})', fontsize=14, fontweight='bold')
        
        for i, idx in enumerate(sample_indices):
            slice_key = slice_keys[idx]
            dataset_idx = dataset.slices.index(slice_key)
            image, _, _ = dataset[dataset_idx]
            
            score = scores[idx]
            
            img_display = image.numpy().transpose(1, 2, 0)[:, :, 0]
            axes[i].imshow(img_display, cmap='gray')
            axes[i].set_title(f"Score: {score:.3f}\nGT: {true_class[idx]}\nPred: {pred_class[idx]}", fontsize=10)
            axes[i].axis('off')
        
        plt.tight_layout()
        sample_path = output_dir / f"{class_name}_{ex_type}_samples.png"
        plt.savefig(sample_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved {ex_type} samples to {sample_path}")
        plt.close()
    
    logger.info(f"Analysis complete for {class_name}")
    return {
        'tp': len(tp_indices),
        'fp': len(fp_indices),
        'fn': len(fn_indices),
        'tn': len(tn_indices),
        'precision': precision,
        'recall': recall,
        'f1': f1,
    }

# --- Main ---
def main(args):
    """Main function."""
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup
    num_classes = 104
    organ_mapping_path = '/vol/bitbucket/mz325/totalseg_organ_recognition_data/organ_mapping.json'
    
    test_data_path = Path(args.data_path) / "test"
    transform = transforms.Compose([transforms.Resize((224, 224))])
    test_dataset = UniversalDataset(test_data_path, 'organ_recognition', organ_mapping_path, transform)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)
    
    # Load model
    model = load_model(args.model_path, num_classes)
    
    # Get predictions
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    y_true, y_pred, y_scores, slice_keys = get_predictions(model, test_loader, device)
    
    # Find class index
    if args.class_name not in test_dataset.class_names:
        logger.error(f"Class '{args.class_name}' not found in dataset!")
        logger.info(f"Available classes: {test_dataset.class_names}")
        return
    
    class_idx = test_dataset.class_names.index(args.class_name)
    
    # Analyze
    results = analyze_single_class(test_dataset, y_true, y_pred, y_scores, slice_keys,
                                   args.class_name, class_idx, output_dir)
    
    logger.info("="*50)
    logger.info(f"Analysis Results for {args.class_name}:")
    logger.info(f"  TP: {results['tp']}, FP: {results['fp']}, FN: {results['fn']}, TN: {results['tn']}")
    logger.info(f"  Precision: {results['precision']:.4f}, Recall: {results['recall']:.4f}, F1: {results['f1']:.4f}")
    logger.info("="*50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze a single class in detail")
    
    parser.add_argument('--model_path', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--data_path', type=str, required=True, help='Path to dataset root')
    parser.add_argument('--class_name', type=str, required=True, help='Class name to analyze')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory')
    
    args = parser.parse_args()
    main(args)