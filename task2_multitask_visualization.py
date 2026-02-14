#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
====================================================================
Comprehensive Visualization Report Generator for Task 2 Multi-Task
Location Recognition (Classification + Regression)
====================================================================

This script generates:
1.  Training curves for CE Loss, MSE Loss, and Classification Accuracy from logs.
2.  Classification report with per-class metrics.
3.  Confusion matrix.
4.  Overall metrics display (Accuracy, MSE, MAE, etc.).
5.  Per-class performance comparison (Recall, Precision, F1-Score).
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


class MultiTaskLocationModel(nn.Module):
    """Multi-task learning model for location recognition."""
    
    def __init__(self, backbone, embed_dim=384, hidden_dim=256):
        super().__init__()
        self.backbone = backbone
        
        # Shared feature extractor
        self.shared_feature = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # Classification head
        self.classification_head = nn.Linear(hidden_dim, 3)
        
        # Regression head
        self.regression_head = nn.Linear(hidden_dim, 1)
    
    def forward(self, images):
        """Forward pass for multi-task learning."""
        features = self.backbone(images)
        shared_features = self.shared_feature(features)
        logits = self.classification_head(shared_features)
        continuous = torch.sigmoid(self.regression_head(shared_features))
        return logits, continuous


def build_multitask_model(pretrained_path):
    """Build multi-task model for evaluation."""
    logger.info(f"Loading multi-task model from {pretrained_path}")
    
    # Load the saved state dict
    state_dict = torch.load(pretrained_path, map_location="cpu")
    logger.info(f"State dict keys: {len(state_dict)} parameters")
    
    # Create a new backbone (will be overwritten by state_dict)
    backbone = vits.vit_small(patch_size=16)
    
    # Create the multi-task model
    model = MultiTaskLocationModel(backbone, embed_dim=384, hidden_dim=256)
    
    # Load the complete state dict
    try:
        model.load_state_dict(state_dict, strict=True)
        logger.info("✓ Successfully loaded complete multi-task model")
    except RuntimeError as e:
        logger.warning(f"Strict loading failed, trying with strict=False: {e}")
        model.load_state_dict(state_dict, strict=False)
        logger.info("✓ Loaded model with strict=False")
    
    logger.info("Built multi-task model with shared feature extractor + classification + regression heads")
    return model


def evaluate_model(model, test_loader, device):
    """Evaluate model and collect predictions."""
    model.eval()
    y_true, y_pred = [], []
    y_continuous_pred = []
    slice_keys = []
    
    logger.info("Running model on test set...")
    with torch.no_grad():
        for images, labels, keys in tqdm(test_loader, desc="Evaluating"):
            images = images.to(device)
            logits, continuous_pred = model(images)
            
            # Classification prediction
            preds = torch.argmax(logits, dim=1)
            
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
            y_continuous_pred.extend(continuous_pred.cpu().numpy().flatten())
            slice_keys.extend(keys)
    
    return np.array(y_true), np.array(y_pred), np.array(y_continuous_pred), slice_keys


def parse_log_file(log_file):
    """Parse training log file to extract metrics."""
    epochs = []
    train_ce_losses = []
    train_mse_losses = []
    val_ce_losses = []
    val_mse_losses = []
    val_class_accs = []
    
    logger.info(f"Parsing log file: {log_file}")
    
    with open(log_file, 'r') as f:
        for line in f:
            # Parse training loss
            if "Epoch" in line and "[Train]" in line and "Loss:" in line:
                match = re.search(r'Epoch (\d+).*Loss: ([\d.]+).*CE: ([\d.]+).*MSE: ([\d.]+)', line)
                if match:
                    epoch = int(match.group(1))
                    total_loss = float(match.group(2))
                    ce_loss = float(match.group(3))
                    mse_loss = float(match.group(4))
                    
                    if epoch not in epochs:
                        epochs.append(epoch)
                    train_ce_losses.append(ce_loss)
                    train_mse_losses.append(mse_loss)
            
            # Parse validation loss
            if "Epoch" in line and "[Val]" in line and "Loss:" in line:
                match = re.search(r'Epoch (\d+).*Loss: ([\d.]+).*CE: ([\d.]+).*MSE: ([\d.]+).*Class\.Acc: ([\d.]+)', line)
                if match:
                    ce_loss = float(match.group(3))
                    mse_loss = float(match.group(4))
                    class_acc = float(match.group(5))
                    
                    val_ce_losses.append(ce_loss)
                    val_mse_losses.append(mse_loss)
                    val_class_accs.append(class_acc)
    
    logger.info(f"Parsed {len(epochs)} epochs from log file")
    return np.array(epochs), np.array(train_ce_losses), np.array(train_mse_losses), \
           np.array(val_ce_losses), np.array(val_mse_losses), np.array(val_class_accs)


def generate_training_curves(epochs, train_ce, train_mse, val_ce, val_mse, val_acc, output_dir):
    """Generate training curves visualization."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    fig.suptitle('Task 2 Multi-Task Learning - Training Curves', fontsize=14, fontweight='bold')
    
    # CE Loss
    ax = axes[0]
    ax.plot(range(len(train_ce)), train_ce, 'o-', label='Train CE Loss', linewidth=2, markersize=4)
    ax.plot(range(len(val_ce)), val_ce, 's-', label='Val CE Loss', linewidth=2, markersize=4)
    ax.set_xlabel('Epoch', fontsize=11, fontweight='bold')
    ax.set_ylabel('CE Loss', fontsize=11, fontweight='bold')
    ax.set_title('Classification Loss (CE)', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # MSE Loss
    ax = axes[1]
    ax.plot(range(len(train_mse)), train_mse, 'o-', label='Train MSE Loss', linewidth=2, markersize=4)
    ax.plot(range(len(val_mse)), val_mse, 's-', label='Val MSE Loss', linewidth=2, markersize=4)
    ax.set_xlabel('Epoch', fontsize=11, fontweight='bold')
    ax.set_ylabel('MSE Loss', fontsize=11, fontweight='bold')
    ax.set_title('Regression Loss (MSE)', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Classification Accuracy
    ax = axes[2]
    ax.plot(range(len(val_acc)), val_acc, 'o-', label='Val Classification Acc', linewidth=2, markersize=4, color='green')
    ax.set_xlabel('Epoch', fontsize=11, fontweight='bold')
    ax.set_ylabel('Accuracy', fontsize=11, fontweight='bold')
    ax.set_title('Classification Accuracy', fontsize=12, fontweight='bold')
    ax.set_ylim([0, 1.0])
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = output_dir / 'training_curves.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    logger.info(f"Training curves saved to {output_path}")
    plt.close()


def generate_overall_metrics_report(y_true, y_pred, y_continuous_pred, output_dir):
    """Generate overall metrics report."""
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
    fig.suptitle('Task 2 Multi-Task Learning - Overall Performance Metrics', fontsize=16, fontweight='bold')
    
    # 1. Overall Metrics (text)
    ax = axes[0, 0]
    ax.axis('off')
    metrics_text = f"""
OVERALL METRICS

Classification Accuracy:  {accuracy:.4f}
Mean Squared Error (MSE): {mse:.6f}
Mean Absolute Error (MAE): {mae:.6f}

Test Set Size:            {len(y_true)} samples
    """
    ax.text(0.1, 0.5, metrics_text, fontsize=12, verticalalignment='center',
            fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # 2. Per-class Recall
    ax = axes[0, 1]
    per_class_recall = [report[cls]['recall'] for cls in LOCATION_NAMES]
    colors = ['#2ecc71', '#3498db', '#e74c3c']
    bars = ax.bar(LOCATION_NAMES, per_class_recall, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
    ax.set_ylabel('Recall', fontsize=11, fontweight='bold')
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
    output_path = output_dir / 'overall_metrics.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    logger.info(f"Overall metrics saved to {output_path}")
    plt.close()
    
    # Save metrics as JSON
    metrics_dict = {
        'accuracy': float(accuracy),
        'mse': float(mse),
        'mae': float(mae),
        'test_set_size': int(len(y_true)),
        'per_class_metrics': report
    }
    
    json_path = output_dir / 'overall_metrics.json'
    with open(json_path, 'w') as f:
        json.dump(metrics_dict, f, indent=2)
    logger.info(f"Metrics JSON saved to {json_path}")


def generate_confusion_matrix(y_true, y_pred, output_dir):
    """Generate confusion matrix visualization."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=LOCATION_NAMES, 
                yticklabels=LOCATION_NAMES, ax=ax, cbar_kws={'label': 'Count'})
    ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
    ax.set_title('Task 2 Multi-Task Learning - Confusion Matrix', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    output_path = output_dir / 'confusion_matrix.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    logger.info(f"Confusion matrix saved to {output_path}")
    plt.close()


def generate_classification_report(y_true, y_pred, output_dir):
    """Generate classification report."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    report = classification_report(y_true, y_pred, target_names=LOCATION_NAMES, digits=4)
    
    report_path = output_dir / 'classification_report.txt'
    with open(report_path, 'w') as f:
        f.write(report)
    
    logger.info(f"Classification report saved to {report_path}")
    logger.info("\n" + report)


def main():
    parser = argparse.ArgumentParser(description='Visualization for Task 2 Multi-Task Learning')
    parser.add_argument('--model_path', type=str, required=True, help='Path to trained model')
    parser.add_argument('--data_dir', type=str, required=True, help='Path to validation data')
    parser.add_argument('--log_file', type=str, required=True, help='Path to training log file')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory for visualizations')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for evaluation')
    
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Generate Training Curves from Log
    epochs, train_ce, train_mse, val_ce, val_mse, val_acc = parse_log_file(args.log_file)
    generate_training_curves(epochs, train_ce, train_mse, val_ce, val_mse, val_acc, output_dir)
    
    # 2. Evaluate Model
    transform = transforms.Compose([
        transforms.Resize((224, 224))
    ])
    test_dataset = LocationRecognitionDataset(data_dir=args.data_dir, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    
    model = build_multitask_model(args.model_path)
    model.to(device)
    
    y_true, y_pred, y_continuous_pred, slice_keys = evaluate_model(model, test_loader, device)
    
    # 3. Generate Visualizations
    generate_overall_metrics_report(y_true, y_pred, y_continuous_pred, output_dir)
    generate_confusion_matrix(y_true, y_pred, output_dir)
    generate_classification_report(y_true, y_pred, output_dir)
    
    logger.info("\n" + "="*80)
    logger.info("VISUALIZATION GENERATION COMPLETE")
    logger.info("="*80)
    logger.info(f"Test Set Classification Accuracy: {accuracy_score(y_true, y_pred):.4f}")
    logger.info(f"Test Set MSE: {mean_squared_error(y_true, y_pred):.6f}")
    logger.info(f"Test Set MAE: {mean_absolute_error(y_true, y_pred):.6f}")
    logger.info(f"Output directory: {output_dir}")
    logger.info("="*80)


if __name__ == "__main__":
    main()