#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
====================================================================
Comprehensive Visualization Report Generator for Task 2 Linear Probe
Location Recognition (Multiclass Classification)
====================================================================

This script generates:
1. Classification report with per-class metrics
2. Confusion matrix
3. Performance curves (accuracy, loss)
4. Per-class performance comparison
5. Qualitative examples (Correct/Incorrect predictions for each class)
"""

import argparse
import json
import logging
import os
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Rectangle
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import dinov3.models.vision_transformer as vits

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Location class names
LOCATION_NAMES = ["thorax", "abdomen", "pelvis"]

class LocationRecognitionDataset(Dataset):
    """Dataset for location recognition task."""
    def __init__(self, data_dir, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.slices, self.labels = [], {}
        
        logger.info(f"Loading dataset from {data_dir}...")
        case_dirs = [d for d in self.data_dir.iterdir() if d.is_dir()]
        
        for case_path in tqdm(case_dirs, desc="Loading cases"):
            labels_path = case_path / "labels.json"
            if not labels_path.exists():
                continue
            
            with open(labels_path, 'r') as f:
                case_labels = json.load(f)
            
            for slice_info in case_labels:
                if 'anatomical_location' not in slice_info:
                    continue
                
                slice_key = f"{case_path.name}_slice_{slice_info['slice_idx']:04d}"
                location_one_hot = slice_info['anatomical_location']
                location_index = np.argmax(location_one_hot)
                
                self.labels[slice_key] = location_index
                self.slices.append(slice_key)
        
        logger.info(f"Loaded {len(self.slices)} slices for location recognition.")
    
    def __len__(self):
        return len(self.slices)
    
    def __getitem__(self, idx):
        slice_key = self.slices[idx]
        case_id, _, slice_idx_str = slice_key.rpartition('_slice_')
        slice_idx = int(slice_idx_str)
        case_path = self.data_dir / case_id
        npz_path = case_path / f"slice_{slice_idx:04d}.npz"
        
        data = np.load(npz_path)
        image = data["image"]
        
        if len(image.shape) == 2:
            image = np.stack([image] * 3, axis=0)
        else:
            image = image.transpose(2, 0, 1)
        
        image = (image - image.min()) / (image.max() - image.min() + 1e-8)
        image = torch.from_numpy(image).float()
        
        if self.transform:
            image = self.transform(image)
        
        return image, self.labels[slice_key], slice_key


def build_model_for_linear_probe(pretrained_path, num_classes=3):
    """Build model for linear probe evaluation."""
    logger.info(f"Loading pretrained weights from {pretrained_path}")
    model = vits.vit_small(patch_size=16)
    state_dict = torch.load(pretrained_path, map_location="cpu")
    model.load_state_dict(state_dict, strict=False)
    logger.info("Freezing backbone model parameters...")
    
    for name, param in model.named_parameters():
        if 'head' not in name:
            param.requires_grad = False
    
    model.head = nn.Linear(model.embed_dim, num_classes)
    logger.info(f"Built linear probe head for {num_classes} classes")
    return model


def evaluate_model(model, test_loader, device):
    """Evaluate model and collect predictions."""
    model.eval()
    y_true, y_pred, y_scores = [], [], []
    slice_keys = []
    
    logger.info("Running model on test set...")
    with torch.no_grad():
        for images, labels, keys in tqdm(test_loader, desc="Evaluating"):
            images = images.to(device)
            outputs = model(images)
            
            # Get predictions and scores
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(outputs, dim=1)
            
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
            y_scores.extend(probs.cpu().numpy())
            slice_keys.extend(keys)
    
    return np.array(y_true), np.array(y_pred), np.array(y_scores), slice_keys


def generate_classification_report(y_true, y_pred, output_dir):
    """Generate and save classification report."""
    report = classification_report(
        y_true, y_pred,
        target_names=LOCATION_NAMES,
        output_dict=True,
        digits=4
    )
    
    # Save as JSON
    report_path = Path(output_dir) / "classification_report.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    logger.info(f"Classification report saved to {report_path}")
    
    # Print to console
    logger.info("\n" + "="*80)
    logger.info("CLASSIFICATION REPORT - LINEAR PROBE")
    logger.info("="*80)
    print(classification_report(y_true, y_pred, target_names=LOCATION_NAMES, digits=4))
    
    return report


def generate_confusion_matrix(y_true, y_pred, output_dir):
    """Generate and visualize confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=LOCATION_NAMES, yticklabels=LOCATION_NAMES,
                cbar_kws={'label': 'Count'}, ax=ax, annot_kws={'size': 14})
    
    ax.set_xlabel('Predicted Location', fontsize=12, fontweight='bold')
    ax.set_ylabel('Ground Truth Location', fontsize=12, fontweight='bold')
    ax.set_title('Confusion Matrix - Location Recognition (Linear Probe)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    cm_path = Path(output_dir) / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=300, bbox_inches='tight')
    logger.info(f"Confusion matrix saved to {cm_path}")
    plt.close()


def generate_performance_comparison(report, output_dir):
    """Generate per-class performance comparison chart."""
    classes = LOCATION_NAMES
    metrics = ['precision', 'recall', 'f1-score']
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    for idx, metric in enumerate(metrics):
        values = [report[cls][metric] for cls in classes]
        colors = ['#2ecc71', '#3498db', '#e74c3c']
        
        bars = axes[idx].bar(classes, values, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
        axes[idx].set_ylabel(metric.replace('-', ' ').title(), fontsize=11, fontweight='bold')
        axes[idx].set_ylim([0, 1.0])
        axes[idx].set_title(f'{metric.replace("-", " ").title()} by Location', fontsize=12, fontweight='bold')
        axes[idx].grid(axis='y', alpha=0.3, linestyle='--')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            axes[idx].text(bar.get_x() + bar.get_width()/2., height,
                          f'{height:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    perf_path = Path(output_dir) / "performance_comparison.png"
    plt.savefig(perf_path, dpi=300, bbox_inches='tight')
    logger.info(f"Performance comparison saved to {perf_path}")
    plt.close()


def generate_qualitative_examples(test_dataset, y_true, y_pred, y_scores, slice_keys, output_dir, num_samples=5):
    """
    Generate qualitative examples for each class and prediction type.
    Each sample gets its own PNG with image on left, info on right.
    """
    output_dir = Path(output_dir) / "qualitative_examples"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Group samples by class and prediction type
    examples = defaultdict(lambda: defaultdict(list))
    
    for idx, (true_label, pred_label, score, slice_key) in enumerate(zip(y_true, y_pred, y_scores, slice_keys)):
        # Determine prediction type
        if true_label == pred_label:
            pred_type = "CorrectPredictions"
        else:
            pred_type = "IncorrectPredictions"
        
        examples[LOCATION_NAMES[true_label]][pred_type].append({
            'idx': idx,
            'true_label': true_label,
            'pred_label': pred_label,
            'score': score[pred_label],
            'slice_key': slice_key
        })
    
    # Generate visualizations for each class
    for class_idx, class_name in enumerate(LOCATION_NAMES):
        class_dir = output_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Generating examples for class: {class_name}")
        
        # Process correct predictions
        correct_dir = class_dir / "CorrectPredictions"
        correct_dir.mkdir(parents=True, exist_ok=True)
        
        correct_samples = examples[class_name]["CorrectPredictions"][:num_samples]
        for sample_idx, sample in enumerate(correct_samples, 1):
            _generate_single_example(
                test_dataset, sample, correct_dir, sample_idx, class_name
            )
        
        # Process incorrect predictions
        incorrect_dir = class_dir / "IncorrectPredictions"
        incorrect_dir.mkdir(parents=True, exist_ok=True)
        
        incorrect_samples = examples[class_name]["IncorrectPredictions"][:num_samples]
        for sample_idx, sample in enumerate(incorrect_samples, 1):
            _generate_single_example(
                test_dataset, sample, incorrect_dir, sample_idx, class_name
            )
    
    logger.info(f"Qualitative examples saved to {output_dir}")


def _generate_single_example(test_dataset, sample, output_dir, sample_idx, class_name):
    """Generate a single example visualization."""
    # Load image
    case_id, _, slice_idx_str = sample['slice_key'].rpartition('_slice_')
    slice_idx = int(slice_idx_str)
    case_path = test_dataset.data_dir / case_id
    npz_path = case_path / f"slice_{slice_idx:04d}.npz"
    
    data = np.load(npz_path)
    image = data["image"]
    
    if len(image.shape) == 2:
        image_display = image
    else:
        image_display = image[:, :, 0]  # Use first channel for display
    
    # Normalize for display
    image_display = (image_display - image_display.min()) / (image_display.max() - image_display.min() + 1e-8)
    
    # Create figure
    fig = plt.figure(figsize=(14, 6))
    
    # Left: Image
    ax_img = plt.subplot(1, 2, 1)
    ax_img.imshow(image_display, cmap='gray')
    ax_img.axis('off')
    ax_img.set_title('CT Slice', fontsize=12, fontweight='bold')
    
    # Right: Information
    ax_info = plt.subplot(1, 2, 2)
    ax_info.axis('off')
    
    # Create text information
    true_class = LOCATION_NAMES[sample['true_label']]
    pred_class = LOCATION_NAMES[sample['pred_label']]
    score = sample['score']
    is_correct = sample['true_label'] == sample['pred_label']
    
    info_text = f"""
=== Ground Truth ===
Location: {true_class}

=== Prediction ===
Location: {pred_class}
Confidence: {score:.4f}

=== Result ===
{"✓ CORRECT" if is_correct else "✗ INCORRECT"}
"""
    
    ax_info.text(0.05, 0.95, info_text, transform=ax_info.transAxes,
                fontsize=11, verticalalignment='top', family='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    
    # Save
    result_type = "Correct" if is_correct else "Incorrect"
    filename = f"{class_name}_{result_type}_sample_{sample_idx:03d}.png"
    filepath = output_dir / filename
    
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()


def main(args):
    """Main function."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model
    model = build_model_for_linear_probe(args.model_path, num_classes=3).to(device)
    
    # Load checkpoint
    if args.checkpoint_path:
        logger.info(f"Loading checkpoint from {args.checkpoint_path}")
        checkpoint = torch.load(args.checkpoint_path, map_location=device)
        model.head.load_state_dict(checkpoint)
    
    # Load test dataset
    transform = transforms.Compose([transforms.Resize((args.img_size, args.img_size))])
    test_dataset = LocationRecognitionDataset(
        data_dir=Path(args.data_path) / "test",
        transform=transform
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )
    
    # Evaluate model
    y_true, y_pred, y_scores, slice_keys = evaluate_model(model, test_loader, device)
    
    # Generate reports
    logger.info("\n" + "="*80)
    logger.info("GENERATING VISUALIZATIONS - LINEAR PROBE")
    logger.info("="*80)
    
    # Classification report
    report = generate_classification_report(y_true, y_pred, output_dir)
    
    # Confusion matrix
    generate_confusion_matrix(y_true, y_pred, output_dir)
    
    # Performance comparison
    generate_performance_comparison(report, output_dir)
    
    # Qualitative examples
    generate_qualitative_examples(
        test_dataset, y_true, y_pred, y_scores, slice_keys, output_dir,
        num_samples=args.num_samples
    )
    
    # Overall accuracy
    accuracy = accuracy_score(y_true, y_pred)
    logger.info(f"\nOverall Accuracy: {accuracy:.4f}")
    
    logger.info("\n" + "="*80)
    logger.info("VISUALIZATION GENERATION COMPLETED - LINEAR PROBE")
    logger.info(f"Results saved to: {output_dir}")
    logger.info("="*80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate comprehensive visualization report for Task 2 Linear Probe (Location Recognition)"
    )
    
    parser.add_argument(
        '--data_path',
        type=str,
        default='/vol/bitbucket/mz325/totalseg_location_recognition_data/',
        help='Path to location recognition dataset'
    )
    
    parser.add_argument(
        '--model_path',
        type=str,
        default='/vol/bitbucket/mz325/projects/dinov3-main/dinov3_vits16_pretrain_lvd1689m-08c60483.pth',
        help='Path to pretrained DINOv3 model'
    )
    
    parser.add_argument(
        '--checkpoint_path',
        type=str,
        default='/vol/bitbucket/mz325/projects/dinov3-main/output_location_linear_probe_v2/best_linear_probe_location_model_v2.pth',
        help='Path to linear probe checkpoint'
    )
    
    parser.add_argument(
        '--output_dir',
        type=str,
        default='/vol/bitbucket/mz325/projects/dinov3-main/analysis_reports/task2_location_recognition_linear_probe',
        help='Output directory for visualizations'
    )
    
    parser.add_argument(
        '--img_size',
        type=int,
        default=224,
        help='Image size for model input'
    )
    
    parser.add_argument(
        '--batch_size',
        type=int,
        default=32,
        help='Batch size for evaluation'
    )
    
    parser.add_argument(
        '--num_workers',
        type=int,
        default=4,
        help='Number of workers for data loading'
    )
    
    parser.add_argument(
        '--num_samples',
        type=int,
        default=5,
        help='Number of samples per class and prediction type'
    )
    
    args = parser.parse_args()
    main(args)