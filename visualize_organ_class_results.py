#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
====================================================================
COMPLETE Visualization & Analysis Script for DINOv3 Projects
Updated with Weighted Accuracy and Accuracy Bar Plots
OPTIMIZED: Parses existing report for train/val counts to avoid slow dataset reloading
====================================================================
"""

import argparse
import json
import logging
import os
import re
import random
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, multilabel_confusion_matrix, accuracy_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

# Assuming DINOv3 is in the python path
import dinov3.models.vision_transformer as vits

# --- Basic Setup ---
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", force=True)
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
logger = logging.getLogger(__name__)

# --- Universal Dataset ---
class UniversalDataset(Dataset):
    """A flexible dataset that works for both organ and location recognition."""
    def __init__(self, data_dir, task_type, organ_mapping, transform=None):
        self.data_dir = Path(data_dir)
        self.task_type = task_type
        self.transform = transform
        self.slices, self.labels, self.image_paths = [], {}, {}

        self.organ_mapping = organ_mapping
        self.class_names = [name for name, _ in sorted(self.organ_mapping.items(), key=lambda x: x[1])]
        self.num_classes = len(self.class_names)

        logging.info(f"Loading dataset for '{task_type}' task from {data_dir}...")
        logging.info(f"Number of classes: {self.num_classes}")
        case_dirs = sorted([d for d in self.data_dir.iterdir() if d.is_dir()])
        for case_path in tqdm(case_dirs, desc=f"Loading cases from {self.data_dir.name}"):
            labels_path = case_path / "labels.json"
            if not labels_path.exists(): continue

            with open(labels_path, 'r') as f:
                case_labels = json.load(f)

            for slice_info in case_labels:
                slice_key = f"{case_path.name}_slice_{slice_info['slice_idx']:04d}"

                if self.task_type == 'organ_recognition':
                    organ_vector = [0] * self.num_classes
                    for organ_name in slice_info.get("organs", []):
                        if organ_name in self.organ_mapping:
                            organ_idx = self.organ_mapping[organ_name] - 1
                            organ_vector[organ_idx] = 1
                    self.labels[slice_key] = torch.tensor(organ_vector, dtype=torch.float32)

                elif self.task_type == 'location_recognition':
                    if 'anatomical_location' not in slice_info: continue
                    location_one_hot = slice_info['anatomical_location']
                    location_index = torch.tensor(np.argmax(location_one_hot), dtype=torch.long)
                    self.labels[slice_key] = location_index

                self.slices.append(slice_key)
                npz_path = case_path / f"slice_{slice_info['slice_idx']:04d}.npz"
                self.image_paths[slice_key] = npz_path

        logging.info(f"Loaded {len(self.slices)} slices from {self.data_dir.name}.")
        if len(self.slices) == 0:
            logger.error(f"FATAL: No valid slices found in {self.data_dir}. Check if 'labels.json' exists in subdirectories.")
            raise ValueError(f"No valid slices found in {self.data_dir}")

    def __len__(self):
        return len(self.slices)

    def __getitem__(self, idx):
        slice_key = self.slices[idx]
        npz_path = self.image_paths[slice_key]

        try:
            data = np.load(npz_path)
            image = data["image"]
        except FileNotFoundError:
            logger.error(f"FATAL: Image file not found at {npz_path}. Check your data paths.")
            raise

        # Convert to 3-channel image
        if len(image.shape) == 2:
            image = np.stack([image] * 3, axis=-1) # H, W, C
        
        # Normalize to 0-255 uint8 for PIL
        image = (image - image.min()) / (image.max() - image.min() + 1e-8) * 255
        image = image.astype(np.uint8)
        image_pil = Image.fromarray(image)

        if self.transform:
            image_tensor = self.transform(image_pil)
        else:
            # Default transform if none provided
            image_tensor = transforms.ToTensor()(image_pil)

        return image_tensor, self.labels[slice_key], slice_key

# --- Model Loading ---
def load_model(model_path, num_classes, load_mode):
    """Loads a DINOv3 model, handling both full models and linear probe heads."""
    logger.info(f"Loading model from: {model_path}")
    model = vits.vit_small(patch_size=16)

    if load_mode == 'head_only':
        logger.info("Load Mode: 'head_only'. Loading saved head weights for Linear Probe.")
        head_state_dict = torch.load(model_path, map_location="cpu")
        model.head = nn.Linear(model.embed_dim, num_classes)
        model.head.load_state_dict(head_state_dict)
    else:  # 'full'
        logger.info("Load Mode: 'full'. Loading full model state dict for Finetuning.")
        model.head = nn.Linear(model.embed_dim, num_classes)
        state_dict = torch.load(model_path, map_location="cpu")
        model.load_state_dict(state_dict, strict=True)

    logger.info("Model loaded successfully.")
    return model

# --- Prediction & Evaluation ---
@torch.no_grad()
def get_predictions(model, loader, device, task_type):
    """Gets model predictions for a given data loader."""
    model.eval()
    model.to(device)

    all_outputs, all_labels, all_slice_keys = [], [], []

    for images, labels, slice_keys in tqdm(loader, desc="Running model on Test Set"):
        images = images.to(device)
        outputs = model(images)

        all_outputs.append(outputs.cpu())
        all_labels.append(labels)
        all_slice_keys.extend(slice_keys)

    all_outputs = torch.cat(all_outputs)
    all_labels = torch.cat(all_labels)

    if task_type == 'organ_recognition':
        all_scores = torch.sigmoid(all_outputs)
        all_preds = (all_scores > 0.5).int()
    else:  # location_recognition
        all_scores = torch.softmax(all_outputs, dim=1)
        all_preds = torch.argmax(all_scores, dim=1)

    return all_labels.numpy(), all_preds.numpy(), all_scores.numpy(), all_slice_keys

# --- Training Log Analysis (ROBUST LINE-BY-LINE PARSER) ---
def parse_training_log_robust(log_path):
    """
    Robust line-by-line parser for training log.
    Handles the actual log format where Train Loss and Val Loss are on separate lines.
    """
    logger.info(f"Parsing training log from {log_path} using robust line-by-line method...")
    
    metrics = {
        'epochs': [],
        'train_loss': [], 'val_loss': [],
        'val_f1_macro': [], 'val_f1_micro': [],
        'val_precision_macro': [], 'val_recall_macro': [],
    }
    
    epoch_data = {}
    
    try:
        with open(log_path, 'r') as f:
            for line in f:
                # Match Train Loss line
                train_match = re.search(
                    r"Epoch\s+(\d+)\s+Train\s+Loss:\s+([\d.]+)",
                    line, re.IGNORECASE
                )
                if train_match:
                    epoch = int(train_match.group(1))
                    if epoch not in epoch_data:
                        epoch_data[epoch] = {}
                    epoch_data[epoch]['train_loss'] = float(train_match.group(2))
                    continue

                # Match Val Loss line with all metrics
                val_match = re.search(
                    r"Epoch\s+(\d+)\s+Val\s+Loss:\s+([\d.]+)\s+\|\s+"
                    r"F1\s+\(Macro\):\s+([\d.]+)\s+\|\s+"
                    r"Precision\s+\(Macro\):\s+([\d.]+)\s+\|\s+"
                    r"Recall\s+\(Macro\):\s+([\d.]+)\s+\|\s+"
                    r"F1\s+\(Micro\):\s+([\d.]+)",
                    line, re.IGNORECASE
                )
                if val_match:
                    epoch = int(val_match.group(1))
                    if epoch not in epoch_data:
                        epoch_data[epoch] = {}
                    try:
                        epoch_data[epoch]['val_loss'] = float(val_match.group(2))
                        epoch_data[epoch]['val_f1_macro'] = float(val_match.group(3))
                        epoch_data[epoch]['val_precision_macro'] = float(val_match.group(4))
                        epoch_data[epoch]['val_recall_macro'] = float(val_match.group(5))
                        epoch_data[epoch]['val_f1_micro'] = float(val_match.group(6))
                    except (ValueError, IndexError) as e:
                        logger.warning(f"Failed to parse metrics for epoch {epoch}: {e}")
                    continue

        # Convert epoch_data dict to lists
        for epoch in sorted(epoch_data.keys()):
            data = epoch_data[epoch]
            if 'train_loss' in data and 'val_loss' in data:
                metrics['epochs'].append(epoch)
                metrics['train_loss'].append(data['train_loss'])
                metrics['val_loss'].append(data['val_loss'])
                metrics['val_f1_macro'].append(data.get('val_f1_macro', 0))
                metrics['val_f1_micro'].append(data.get('val_f1_micro', 0))
                metrics['val_precision_macro'].append(data.get('val_precision_macro', 0))
                metrics['val_recall_macro'].append(data.get('val_recall_macro', 0))

        logger.info(f"Successfully parsed {len(metrics['epochs'])} epochs from training log.")
        return metrics if metrics['epochs'] else None
        
    except FileNotFoundError:
        logger.error(f"Training log not found at {log_path}")
        return None

def plot_training_curves(log_metrics, output_dir):
    """Plots training curves from parsed log metrics."""
    logger.info("Plotting training curves...")
    
    epochs = log_metrics['epochs']
    
    # Find best epoch by val_f1_macro
    best_idx = np.argmax(log_metrics['val_f1_macro'])
    best_epoch = epochs[best_idx]
    best_f1 = log_metrics['val_f1_macro'][best_idx]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Loss
    axes[0, 0].plot(epochs, log_metrics['train_loss'], label='Train Loss', marker='o', markersize=3)
    axes[0, 0].plot(epochs, log_metrics['val_loss'], label='Val Loss', marker='s', markersize=3)
    axes[0, 0].axvline(best_epoch, color='red', linestyle='--', alpha=0.7, label=f'Best Epoch {best_epoch}')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # F1 Macro
    axes[0, 1].plot(epochs, log_metrics['val_f1_macro'], label='Val F1 (Macro)', marker='o', markersize=3, color='green')
    axes[0, 1].axvline(best_epoch, color='red', linestyle='--', alpha=0.7, label=f'Best: {best_f1:.4f}')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('F1 Score (Macro)')
    axes[0, 1].set_title('Validation F1 Score (Macro)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # F1 Micro
    axes[1, 0].plot(epochs, log_metrics['val_f1_micro'], label='Val F1 (Micro)', marker='o', markersize=3, color='blue')
    axes[1, 0].axvline(best_epoch, color='red', linestyle='--', alpha=0.7)
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('F1 Score (Micro)')
    axes[1, 0].set_title('Validation F1 Score (Micro)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Precision & Recall
    axes[1, 1].plot(epochs, log_metrics['val_precision_macro'], label='Val Precision (Macro)', marker='o', markersize=3)
    axes[1, 1].plot(epochs, log_metrics['val_recall_macro'], label='Val Recall (Macro)', marker='s', markersize=3)
    axes[1, 1].axvline(best_epoch, color='red', linestyle='--', alpha=0.7)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Score')
    axes[1, 1].set_title('Validation Precision & Recall (Macro)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / "training_curves.png", dpi=150)
    plt.close()
    logger.info(f"Training curves saved to {output_dir / 'training_curves.png'}")

def plot_confusion_matrix(y_true, y_pred, class_names, output_dir):
    """Plots confusion matrix for multi-class classification."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png")
    plt.close()

def plot_performance_bars(report_dict, output_dir, top_n=10):
    """Plots bar charts for top and bottom performing classes (F1-Score)."""
    # Filter out averages
    class_metrics = {k: v for k, v in report_dict.items() if k not in 
                     ['micro avg', 'macro avg', 'weighted avg', 'samples avg', 'accuracy', 'weighted_accuracy']}
    
    if not class_metrics:
        return

    sorted_metrics = sorted(class_metrics.items(), key=lambda x: x[1]['f1-score'], reverse=True)
    
    top_classes = sorted_metrics[:top_n]
    bottom_classes = sorted_metrics[-top_n:]
    
    # Prepare data
    top_names = [x[0] for x in top_classes]
    top_f1 = [x[1]['f1-score'] for x in top_classes]
    
    bottom_names = [x[0] for x in bottom_classes]
    bottom_f1 = [x[1]['f1-score'] for x in bottom_classes]
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Top N
    sns.barplot(x=top_f1, y=top_names, ax=axes[0], palette='viridis')
    axes[0].set_title(f'Top {top_n} Performing Classes (F1-Score)')
    axes[0].set_xlabel('F1 Score')
    
    # Bottom N
    sns.barplot(x=bottom_f1, y=bottom_names, ax=axes[1], palette='magma')
    axes[1].set_title(f'Bottom {top_n} Performing Classes (F1-Score)')
    axes[1].set_xlabel('F1 Score')
    
    plt.tight_layout()
    plt.savefig(output_dir / "performance_bars_f1.png")
    plt.close()

def plot_accuracy_bars(class_accuracies, output_dir, top_n=10):
    """Plots bar charts for top and bottom performing classes (Binary Accuracy)."""
    sorted_acc = sorted(class_accuracies.items(), key=lambda x: x[1], reverse=True)
    
    top_classes = sorted_acc[:top_n]
    bottom_classes = sorted_acc[-top_n:]
    
    # Prepare data
    top_names = [x[0] for x in top_classes]
    top_acc = [x[1] for x in top_classes]
    
    bottom_names = [x[0] for x in bottom_classes]
    bottom_acc = [x[1] for x in bottom_classes]
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Top N
    sns.barplot(x=top_acc, y=top_names, ax=axes[0], palette='Blues_r')
    axes[0].set_title(f'Top {top_n} Classes (Binary Accuracy)')
    axes[0].set_xlabel('Accuracy (TP+TN/N)')
    axes[0].set_xlim(0, 1.05)
    
    # Bottom N
    sns.barplot(x=bottom_acc, y=bottom_names, ax=axes[1], palette='Reds_r')
    axes[1].set_title(f'Bottom {top_n} Classes (Binary Accuracy)')
    axes[1].set_xlabel('Accuracy (TP+TN/N)')
    axes[1].set_xlim(0, 1.05)
    
    plt.tight_layout()
    plt.savefig(output_dir / "top_bottom_accuracy_bars.png")
    plt.close()

# --- Reporting Functions ---
def save_classification_report(y_true, y_pred, class_names, output_dir, weighted_acc=None):
    """Saves classification report to text and JSON."""
    report_dict = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    
    # 1. Add Weighted Accuracy to JSON
    if weighted_acc is not None:
        report_dict['weighted_accuracy'] = float(weighted_acc)  # Convert numpy float to Python float
    
    # Save JSON
    with open(output_dir / "classification_report.json", 'w') as f:
        json.dump(report_dict, f, indent=4)
        
    # Save Sorted Text Report
    # Sort classes by F1-score
    class_metrics = []
    for k, v in report_dict.items():
        if isinstance(v, dict) and k not in ['micro avg', 'macro avg', 'weighted avg', 'samples avg', 'accuracy']:
            v['name'] = k
            class_metrics.append(v)
            
    sorted_metrics = sorted(class_metrics, key=lambda x: x['f1-score'], reverse=True)
    
    with open(output_dir / "classification_report_sorted.txt", 'w') as f:
        f.write("Classification Report (Sorted by F1-Score)\n")
        f.write("=========================================\n\n")
        
        # Write Averages First
        if weighted_acc is not None:
             f.write(f"Weighted Accuracy (One-vs-Rest): {weighted_acc:.4f}\n")
        
        if 'macro avg' in report_dict:
            ma = report_dict['macro avg']
            f.write(f"Macro Avg:   F1={ma['f1-score']:.4f}, P={ma['precision']:.4f}, R={ma['recall']:.4f}\n")
        if 'micro avg' in report_dict:
            mi = report_dict['micro avg']
            f.write(f"Micro Avg:   F1={mi['f1-score']:.4f}, P={mi['precision']:.4f}, R={mi['recall']:.4f}\n")
        
        f.write("\n")
        f.write(f"{'Class Name':<30} {'F1':<10} {'Prec':<10} {'Recall':<10} {'Support':<10}\n")
        f.write("-" * 75 + "\n")
        
        for m in sorted_metrics:
            f.write(f"{m['name']:<30} {m['f1-score']:.4f}     {m['precision']:.4f}     {m['recall']:.4f}     {m['support']:<10}\n")
            
    return report_dict

def parse_existing_report_for_counts(report_path):
    """Parse existing detailed_classification_report.txt to extract train/val counts."""
    logger.info(f"Parsing existing report from {report_path} for train/val sample counts...")
    
    class_counts = {'train': {}, 'val': {}, 'test': {}}
    
    try:
        with open(report_path, 'r') as f:
            for line in f:
                # Match lines like: "       └─ Samples (Train/Val/Test): 193482 / 10226 / 16729"
                match = re.search(r'└─ Samples \(Train/Val/Test\):\s+(\d+)\s+/\s+(\d+)\s+/\s+(\d+)', line)
                if match:
                    train_count = int(match.group(1))
                    val_count = int(match.group(2))
                    test_count = int(match.group(3))
                    
                    # Get the class name from the previous line
                    # This is a bit hacky, but we'll store it temporarily
                    # We need to look back at the previous line
                    continue
                
                # Match class name lines like: "1      autochthon_right                    0.9869       ..."
                class_match = re.search(r'^\d+\s+(\S+(?:\s+\S+)*?)\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+\d+', line)
                if class_match:
                    current_class = class_match.group(1).strip()
                    # Read next line for counts
                    next_line = next(f, None)
                    if next_line:
                        count_match = re.search(r'└─ Samples \(Train/Val/Test\):\s+(\d+)\s+/\s+(\d+)\s+/\s+(\d+)', next_line)
                        if count_match:
                            class_counts['train'][current_class] = int(count_match.group(1))
                            class_counts['val'][current_class] = int(count_match.group(2))
                            class_counts['test'][current_class] = int(count_match.group(3))
        
        logger.info(f"Successfully parsed counts for {len(class_counts['train'])} classes from existing report.")
        return class_counts
        
    except FileNotFoundError:
        logger.warning(f"Existing report not found at {report_path}. Will use empty counts.")
        return class_counts

def generate_detailed_report(report, save_dir, class_counts, class_accuracies, best_val_metrics, weighted_acc):
    """Generate detailed classification report with train/val/test statistics and accuracy."""
    logger.info("Generating detailed text classification report...")
    
    class_metrics = {k: v for k, v in report.items() if isinstance(v, dict) and k not in ['micro avg', 'macro avg', 'weighted avg', 'samples avg']}
    sorted_classes = sorted(class_metrics.items(), key=lambda item: item[1]['f1-score'], reverse=True)
    
    report_text = f"""
================================================================================
DETAILED CLASSIFICATION REPORT - DINOv3 Organ Recognition
================================================================================

BEST VALIDATION METRICS (from training log):
---------------------------------------------
- Best Model saved at Epoch: {best_val_metrics.get('epoch', 'N/A')}
- F1 (Macro):              {best_val_metrics.get('f1_macro', 0):.4f}
- F1 (Micro):              {best_val_metrics.get('f1_micro', 0):.4f}
- Precision (Macro):       {best_val_metrics.get('precision_macro', 0):.4f}
- Recall (Macro):          {best_val_metrics.get('recall_macro', 0):.4f}
- Validation Loss:         {best_val_metrics.get('val_loss', 0):.4f}

================================================================================
PER-CLASS PERFORMANCE ON TEST SET (sorted by F1-Score)
================================================================================

{'Rank':<6} {'Class Name':<35} {'F1-Score':<12} {'Precision':<12} {'Recall':<12} {'Accuracy':<12} {'Support':<10}
--------------------------------------------------------------------------------
"""
    
    for rank, (class_name, metrics) in enumerate(sorted_classes, 1):
        f1 = metrics.get('f1-score', 0)
        precision = metrics.get('precision', 0)
        recall = metrics.get('recall', 0)
        support = int(metrics.get('support', 0))
        accuracy = class_accuracies.get(class_name, 0)
        
        train_count = class_counts.get('train', {}).get(class_name, 0)
        val_count = class_counts.get('val', {}).get(class_name, 0)
        
        report_text += f"{rank:<6} {class_name:<35} {f1:<12.4f} {precision:<12.4f} {recall:<12.4f} {accuracy:<12.4f} {support:<10}\n"
        report_text += f"       └─ Samples (Train/Val/Test): {train_count} / {val_count} / {support}\n"
    
    report_text += "\n" + "=" * 80 + "\n"
    report_text += f"\nOVERALL TEST METRICS:\n"
    report_text += f"- Macro Avg F1-Score:    {report.get('macro avg', {}).get('f1-score', 0):.4f}\n"
    report_text += f"- Weighted Avg F1-Score: {report.get('weighted avg', {}).get('f1-score', 0):.4f}\n"
    report_text += f"- Weighted Accuracy:     {weighted_acc:.4f}\n"
    
    save_path = save_dir / 'detailed_classification_report.txt'
    with open(save_path, 'w') as f:
        f.write(report_text)
    
    logger.info(f"Saved detailed report to {save_path}")

def generate_final_report_card(metrics, output_dir, task_type):
    """Generates a summary report card."""
    with open(output_dir / "final_report_card.txt", 'w') as f:
        f.write(f"FINAL PERFORMANCE REPORT CARD: {task_type}\n")
        f.write("=========================================\n\n")
        
        f.write("TEST SET METRICS:\n")
        f.write(f"  - Weighted Accuracy: {metrics.get('weighted_acc', 'N/A')}\n")
        if 'test_f1_macro' in metrics:
            f.write(f"  - Macro F1 Score:    {metrics['test_f1_macro']:.4f}\n")
        if 'test_f1_micro' in metrics:
            f.write(f"  - Micro F1 Score:    {metrics['test_f1_micro']:.4f}\n")
        if 'test_acc' in metrics:
            f.write(f"  - Accuracy:          {metrics['test_acc']:.4f}\n")
            
        f.write("\nTRAINING BEST EPOCH:\n")
        if 'best_val_f1' in metrics:
            f.write(f"  - Best Val F1 (Macro): {metrics['best_val_f1']:.4f}\n")
        if 'best_epoch' in metrics:
            f.write(f"  - Best Epoch:          {metrics['best_epoch']}\n")

# --- Main Execution ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DINOv3 Single-Task Visualization (Optimized)")
    # Default paths from SLURM script
    parser.add_argument("--data_dir", type=str, 
                        default="/vol/bitbucket/mz325/totalseg_organ_recognition_data/test/",
                        help="Path to test data")
    parser.add_argument("--existing_report", type=str,
                        default=None,
                        help="Path to existing detailed_classification_report.txt to parse train/val counts")
    parser.add_argument("--model_path", type=str, 
                        default="/vol/bitbucket/mz325/projects/dinov3-main/output_organs_v2_complete/best_model_by_macro_f1.pth",
                        help="Path to trained model checkpoint")
    parser.add_argument("--organ_list", type=str, 
                        default="/vol/bitbucket/mz325/totalseg_organ_recognition_data/organ_mapping.json",
                        help="Path to organ mapping JSON")
    parser.add_argument("--log_path", type=str, 
                        default="/vol/bitbucket/mz325/projects/dinov3-main/training_error_v2_117classes.log",
                        help="Path to training log")
    parser.add_argument("--output_dir", type=str, 
                        default="./task1_results_visualizations",
                        help="Output directory")
    
    parser.add_argument("--task_type", type=str, default="organ_recognition", choices=['organ_recognition', 'location_recognition'])
    parser.add_argument("--load_mode", type=str, default='full', choices=['full', 'head_only'])
    parser.add_argument("--batch_size", type=int, default=32)
    
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load organ mapping (CRITICAL: Must match training-time indexing)
    with open(args.organ_list, 'r') as f:
        data = json.load(f)
        
    # If the JSON is a dict with organ->index mapping, use it directly
    if isinstance(data, dict) and all(isinstance(v, int) for v in data.values()):
        organ_mapping = data
        logger.info("Loaded organ_mapping as dict (organ->index). Using training-time indices.")
    # If the JSON is a list, generate indices (but this may cause mismatch!)
    elif isinstance(data, list):
        organ_mapping = {organ: i+1 for i, organ in enumerate(data)}
        logger.warning("Loaded organ_mapping as list. Generated indices may not match training!")
    # If the JSON is a dict with index->organ mapping, invert it
    elif isinstance(data, dict) and all(isinstance(k, (int, str)) and k.isdigit() if isinstance(k, str) else True for k in data.keys()):
        organ_mapping = {v: int(k) for k, v in data.items()}
        logger.info("Loaded organ_mapping as inverted dict (index->organ). Inverted to organ->index.")
    else:
        raise ValueError(f"Unknown organ_mapping format in {args.organ_list}")
    
    organ_list = [name for name, _ in sorted(organ_mapping.items(), key=lambda x: x[1])]
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Plot Training Curves
    best_val_f1 = 0
    best_epoch = 0
    best_val_metrics = {}
    if args.log_path and os.path.exists(args.log_path):
        log_metrics = parse_training_log_robust(args.log_path)
        if log_metrics:
            plot_training_curves(log_metrics, output_dir)
            if log_metrics['val_f1_macro']:
                best_idx = np.argmax(log_metrics['val_f1_macro'])
                best_val_f1 = log_metrics['val_f1_macro'][best_idx]
                best_epoch = log_metrics['epochs'][best_idx]
                best_val_metrics = {
                    'epoch': best_epoch,
                    'f1_macro': best_val_f1,
                    'f1_micro': log_metrics['val_f1_micro'][best_idx],
                    'precision_macro': log_metrics['val_precision_macro'][best_idx],
                    'recall_macro': log_metrics['val_recall_macro'][best_idx],
                    'val_loss': log_metrics['val_loss'][best_idx]
                }
    
    # 2. Load Model & Data
    model = load_model(args.model_path, len(organ_list), args.load_mode)
    model.to(device)
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    
    dataset = UniversalDataset(args.data_dir, args.task_type, organ_mapping, transform=transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    
    # 3. Evaluate
    y_true, y_pred, y_scores, slice_keys = get_predictions(model, loader, device, args.task_type)
    
    # Calculate Weighted Accuracy & Per-Class Accuracy
    weighted_acc = 0.0
    class_accuracies = {}
    
    if args.task_type == 'organ_recognition':
        # Multi-label: One-vs-Rest Weighted Accuracy
        num_classes = y_true.shape[1]
        weighted_acc_sum = 0
        total_weight = 0
        for i in range(num_classes):
            y_t = y_true[:, i]
            y_p = y_pred[:, i]
            support = np.sum(y_t)
            bin_acc = accuracy_score(y_t, y_p)
            weighted_acc_sum += bin_acc * support
            total_weight += support
            
            # Store per-class accuracy
            class_name = dataset.class_names[i]
            class_accuracies[class_name] = bin_acc
            
        weighted_acc = weighted_acc_sum / total_weight if total_weight > 0 else 0
    else:
        # Multi-class: Standard Accuracy
        weighted_acc = accuracy_score(y_true, y_pred)
        # For multi-class, per-class accuracy is recall
        report = classification_report(y_true, y_pred, target_names=dataset.class_names, output_dict=True)
        for name in dataset.class_names:
            class_accuracies[name] = report[name]['recall']
    
    # 4. Generate Reports
    report_dict = save_classification_report(y_true, y_pred, dataset.class_names, output_dir, weighted_acc)
    
    # Parse existing report for train/val counts (OPTIMIZATION: avoid reloading datasets)
    if args.existing_report and os.path.exists(args.existing_report):
        class_counts = parse_existing_report_for_counts(args.existing_report)
    else:
        logger.warning("No existing report provided. Train/Val counts will be set to 0.")
        class_counts = {'train': {}, 'val': {}, 'test': {}}
    
    # Generate detailed report with accuracy
    generate_detailed_report(report_dict, output_dir, class_counts, class_accuracies, best_val_metrics, weighted_acc)
    
    final_metrics = {
        'weighted_acc': f"{weighted_acc:.4f}",
        'test_f1_macro': report_dict['macro avg']['f1-score'],
        'test_f1_micro': report_dict['micro avg']['f1-score'],
        'best_val_f1': best_val_f1,
        'best_epoch': best_epoch
    }
    
    if args.task_type == 'location_recognition':
        final_metrics['test_acc'] = accuracy_score(y_true, y_pred)
        plot_confusion_matrix(y_true, y_pred, dataset.class_names, output_dir)
        
    generate_final_report_card(final_metrics, output_dir, args.task_type)
    plot_performance_bars(report_dict, output_dir)
    plot_accuracy_bars(class_accuracies, output_dir) # New Plot
    
    logger.info(f"Analysis complete. Results saved to {output_dir}")

