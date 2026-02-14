#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
====================================================================
Comprehensive Visualization Report Generator for Task 2 Optimized
Location Recognition (Regression as Classification)
====================================================================

This script generates:
1.  Training curves for MSE, MAE, and Classification Accuracy from logs.
2.  Classification report with per-class metrics.
3.  Confusion matrix.
4.  Overall metrics display (Accuracy, MSE, MAE, etc.)
5.  Qualitative examples (Correct/Incorrect predictions for each class).
"""

import argparse
import json
import logging
import os
import re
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
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, mean_squared_error, mean_absolute_error
import dinov3.models.vision_transformer as vits

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Location class names
LOCATION_NAMES = ["Superior", "Middle", "Inferior"]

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
            
            # Handle both list and dict formats
            if isinstance(case_labels, list):
                for slice_info in case_labels:
                    # Use continuous value for label if available (matches training)
                    if 'anatomical_location_continuous' in slice_info:
                        continuous_value = float(slice_info['anatomical_location_continuous'])
                        # Convert continuous to discrete category (same as training)
                        if continuous_value < 0.333:
                            location_label = 0  # superior
                        elif continuous_value < 0.667:
                            location_label = 1  # middle
                        else:
                            location_label = 2  # inferior
                    else:
                        # Fallback: use one-hot encoding
                        if 'anatomical_location' in slice_info:
                            location_one_hot = slice_info['anatomical_location']
                        elif 'anatomical_location_regression' in slice_info:
                            location_one_hot = slice_info['anatomical_location_regression']
                        else:
                            continue
                        location_label = np.argmax(location_one_hot)
                    
                    slice_key = f"{case_path.name}_slice_{slice_info['slice_idx']:04d}"
                    self.labels[slice_key] = location_label
                    self.slices.append(slice_key)
            elif isinstance(case_labels, dict):
                # Handle dict format where keys are slice indices
                for slice_idx_str, slice_info in case_labels.items():
                    # Use continuous value for label if available (matches training)
                    if 'anatomical_location_continuous' in slice_info:
                        continuous_value = float(slice_info['anatomical_location_continuous'])
                        # Convert continuous to discrete category (same as training)
                        if continuous_value < 0.333:
                            location_label = 0  # superior
                        elif continuous_value < 0.667:
                            location_label = 1  # middle
                        else:
                            location_label = 2  # inferior
                    else:
                        # Fallback: use one-hot encoding
                        if 'anatomical_location' in slice_info:
                            location_one_hot = slice_info['anatomical_location']
                        elif 'anatomical_location_regression' in slice_info:
                            location_one_hot = slice_info['anatomical_location_regression']
                        else:
                            continue
                        location_label = np.argmax(location_one_hot)
                    
                    slice_key = f"{case_path.name}_slice_{slice_idx_str}"
                    self.labels[slice_key] = location_label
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

def build_model_for_regression(pretrained_path, num_outputs=3):
    """Build model for regression evaluation."""
    logger.info(f"Loading pretrained weights from {pretrained_path}")
    model = vits.vit_small(patch_size=16)
    
    # Load the state dict
    state_dict = torch.load(pretrained_path, map_location="cpu")
    
    # Check if this is only the head weights or full model
    if "weight" in state_dict and "bias" in state_dict and len(state_dict) == 2:
        # Only head weights are saved
        logger.info("Loading only head weights (fine-tuned head)...")
        model.head = nn.Linear(model.embed_dim, num_outputs)
        model.head.load_state_dict(state_dict)
    else:
        # Full model weights are saved
        logger.info("Loading full model weights...")
        model.head = nn.Linear(model.embed_dim, num_outputs)
        model.load_state_dict(state_dict, strict=False)
    
    logger.info(f"Built regression model with {num_outputs} outputs and loaded fine-tuned weights.")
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
            
            # Convert regression output to classification prediction
            preds = torch.argmax(outputs, dim=1)
            
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
            y_scores.extend(outputs.cpu().numpy())
            slice_keys.extend(keys)
    
    return np.array(y_true), np.array(y_pred), np.array(y_scores), slice_keys

def generate_overall_metrics_report(y_true, y_pred, y_scores, output_dir):
    """Generate and visualize overall metrics report."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    
    # Per-class metrics
    report = classification_report(
        y_true, y_pred,
        target_names=LOCATION_NAMES,
        output_dict=True,
        digits=4
    )
    
    # Create metrics visualization
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Overall Performance Metrics - Task 2 Optimized Regression', fontsize=16, fontweight='bold')
    
    # 1. Overall Metrics (text)
    ax = axes[0, 0]
    ax.axis('off')
    metrics_text = f"""
OVERALL METRICS

Accuracy:          {accuracy:.4f}
Mean Squared Error (MSE):  {mse:.6f}
Mean Absolute Error (MAE): {mae:.6f}

Test Set Size:     {len(y_true)} samples
    """
    ax.text(0.1, 0.5, metrics_text, fontsize=12, verticalalignment='center',
            fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # 2. Per-class Accuracy
    ax = axes[0, 1]
    per_class_acc = [report[cls]['recall'] for cls in LOCATION_NAMES]
    colors = ['#2ecc71', '#3498db', '#e74c3c']
    bars = ax.bar(LOCATION_NAMES, per_class_acc, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
    ax.set_ylabel('Recall (Per-class Accuracy)', fontsize=11, fontweight='bold')
    ax.set_title('Per-class Recall', fontsize=12, fontweight='bold')
    ax.set_ylim([0, 1.0])
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # 3. Per-class Precision
    ax = axes[1, 0]
    per_class_prec = [report[cls]['precision'] for cls in LOCATION_NAMES]
    bars = ax.bar(LOCATION_NAMES, per_class_prec, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
    ax.set_ylabel('Precision', fontsize=11, fontweight='bold')
    ax.set_title('Per-class Precision', fontsize=12, fontweight='bold')
    ax.set_ylim([0, 1.0])
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # 4. Per-class F1-Score
    ax = axes[1, 1]
    per_class_f1 = [report[cls]['f1-score'] for cls in LOCATION_NAMES]
    bars = ax.bar(LOCATION_NAMES, per_class_f1, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
    ax.set_ylabel('F1-Score', fontsize=11, fontweight='bold')
    ax.set_title('Per-class F1-Score', fontsize=12, fontweight='bold')
    ax.set_ylim([0, 1.0])
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    metrics_path = Path(output_dir) / "overall_metrics.png"
    plt.savefig(metrics_path, dpi=300, bbox_inches='tight')
    logger.info(f"Overall metrics visualization saved to {metrics_path}")
    plt.close()
    
    # Save metrics as JSON
    metrics_dict = {
        'overall': {
            'accuracy': float(accuracy),
            'mse': float(mse),
            'mae': float(mae),
            'test_set_size': int(len(y_true))
        },
        'per_class': report
    }
    metrics_json_path = Path(output_dir) / "overall_metrics.json"
    with open(metrics_json_path, 'w') as f:
        json.dump(metrics_dict, f, indent=2)
    logger.info(f"Overall metrics JSON saved to {metrics_json_path}")
    
    return accuracy, mse, mae, report

def generate_classification_report(y_true, y_pred, output_dir):
    """Generate and save classification report."""
    report = classification_report(
        y_true, y_pred,
        target_names=LOCATION_NAMES,
        output_dict=True,
        digits=4
    )
    
    report_path = Path(output_dir) / "classification_report.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    logger.info(f"Classification report saved to {report_path}")
    
    logger.info("\n" + "="*80)
    logger.info("CLASSIFICATION REPORT - REGRESSION (OPTIMIZED)")
    logger.info("="*80)
    print(classification_report(y_true, y_pred, target_names=LOCATION_NAMES, digits=4))
    
    return report

def generate_confusion_matrix(y_true, y_pred, output_dir):
    """Generate and visualize confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=range(len(LOCATION_NAMES)))
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=LOCATION_NAMES, yticklabels=LOCATION_NAMES,
                cbar_kws={'label': 'Count'}, ax=ax, annot_kws={'size': 14})
    
    ax.set_xlabel('Predicted Location', fontsize=12, fontweight='bold')
    ax.set_ylabel('Ground Truth Location', fontsize=12, fontweight='bold')
    ax.set_title('Confusion Matrix - Location Recognition (Optimized Regression)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    cm_path = Path(output_dir) / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=300, bbox_inches='tight')
    logger.info(f"Confusion matrix saved to {cm_path}")
    plt.close()

def parse_log_file(log_file):
    """Extract training metrics from the optimized regression log file."""
    train_losses_mse = []
    val_mse = []
    val_mae = []
    val_class_acc = []
    epochs = []

    logger.info(f"Parsing log file: {log_file}")

    with open(log_file, 'r') as f:
        content = f.read()

    train_loss_pattern = r'Epoch (\d+) Train Loss \(MSE\): ([\d.]+)'
    train_matches = re.findall(train_loss_pattern, content)
    for epoch, loss in train_matches:
        train_losses_mse.append(float(loss))
        if int(epoch) not in epochs:
            epochs.append(int(epoch))

    val_pattern = r'Epoch (\d+) Val MSE: ([\d.]+) \| MAE: ([\d.]+) \| Rel\.Error: [\d.]+ \| Class\.Acc: ([\d.]+)'
    val_matches = re.findall(val_pattern, content)
    for epoch, mse, mae, acc in val_matches:
        val_mse.append(float(mse))
        val_mae.append(float(mae))
        val_class_acc.append(float(acc))

    logger.info(f"Parsed {len(train_losses_mse)} train losses and {len(val_mse)} validation metrics.")
    return epochs, train_losses_mse, val_mse, val_mae, val_class_acc

def generate_training_curves(epochs, train_losses_mse, val_mse, val_mae, val_class_acc, output_dir):
    """Generate training curves for the optimized regression model."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Optimized Regression Model Training Curves', fontsize=16, fontweight='bold')

    # MSE Loss
    axes[0, 0].plot(epochs, train_losses_mse, 'o-', label='Train MSE', color='#3498db', linewidth=2, markersize=6)
    axes[0, 0].plot(epochs, val_mse, 's-', label='Val MSE', color='#e74c3c', linewidth=2, markersize=6)
    axes[0, 0].set_xlabel("Epoch", fontsize=11, fontweight='bold')
    axes[0, 0].set_ylabel("MSE", fontsize=11, fontweight='bold')
    axes[0, 0].set_title("Train vs. Validation MSE", fontsize=12, fontweight='bold')
    axes[0, 0].legend(fontsize=10)
    axes[0, 0].grid(True, alpha=0.3, linestyle='--')

    # MAE
    axes[0, 1].plot(epochs, val_mae, 'o-', label='Val MAE', color='#2ecc71', linewidth=2, markersize=6)
    axes[0, 1].set_xlabel("Epoch", fontsize=11, fontweight='bold')
    axes[0, 1].set_ylabel("MAE", fontsize=11, fontweight='bold')
    axes[0, 1].set_title("Validation MAE", fontsize=12, fontweight='bold')
    axes[0, 1].legend(fontsize=10)
    axes[0, 1].grid(True, alpha=0.3, linestyle='--')

    # Classification Accuracy
    axes[1, 0].plot(epochs, val_class_acc, 'o-', label='Val Classification Accuracy', color='#9b59b6', linewidth=2, markersize=6)
    axes[1, 0].set_xlabel("Epoch", fontsize=11, fontweight='bold')
    axes[1, 0].set_ylabel("Accuracy", fontsize=11, fontweight='bold')
    axes[1, 0].set_title("Validation Classification Accuracy", fontsize=12, fontweight='bold')
    axes[1, 0].legend(fontsize=10)
    axes[1, 0].grid(True, alpha=0.3, linestyle='--')
    axes[1, 0].set_ylim([0, 1.0])

    # Empty plot for layout
    axes[1, 1].axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    curves_path = output_dir / "training_curves.png"
    plt.savefig(curves_path, dpi=300, bbox_inches='tight')
    logger.info(f"Training curves saved to {curves_path}")
    plt.close()

def main():
    parser = argparse.ArgumentParser(description="Task 2 Optimized Regression Visualization")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the trained model.")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to the test data directory.")
    parser.add_argument("--log_file", type=str, required=True, help="Path to the training log file.")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save visualizations.")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for evaluation.")
    args = parser.parse_args()

    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Device: {device}")
    logger.info(f"Output directory: {output_dir}")

    # 1. Generate Training Curves from Log
    logger.info("Generating training curves from log file...")
    epochs, train_losses_mse, val_mse, val_mae, val_class_acc = parse_log_file(args.log_file)
    generate_training_curves(epochs, train_losses_mse, val_mse, val_mae, val_class_acc, output_dir)

    # 2. Evaluate Model on Test Set
    logger.info("Loading and evaluating model on test set...")
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    test_dataset = LocationRecognitionDataset(data_dir=args.data_dir, transform=transform)
    
    # Check if dataset is empty
    if len(test_dataset) == 0:
        logger.warning("Test dataset is empty! Skipping model evaluation.")
        logger.info("Visualization generation complete (partial - training curves only).")
        return
    
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    model = build_model_for_regression(args.model_path)
    model.to(device)

    y_true, y_pred, y_scores, slice_keys = evaluate_model(model, test_loader, device)

    # 3. Generate Visualizations
    logger.info("Generating overall metrics report...")
    accuracy, mse, mae, report = generate_overall_metrics_report(y_true, y_pred, y_scores, output_dir)
    
    logger.info("Generating classification report...")
    generate_classification_report(y_true, y_pred, output_dir)
    
    logger.info("Generating confusion matrix...")
    generate_confusion_matrix(y_true, y_pred, output_dir)

    # Print summary
    logger.info("\n" + "="*80)
    logger.info("VISUALIZATION GENERATION COMPLETE")
    logger.info("="*80)
    logger.info(f"Test Set Accuracy: {accuracy:.4f}")
    logger.info(f"Test Set MSE: {mse:.6f}")
    logger.info(f"Test Set MAE: {mae:.6f}")
    logger.info(f"Output directory: {output_dir}")
    logger.info("="*80)

if __name__ == "__main__":
    main()