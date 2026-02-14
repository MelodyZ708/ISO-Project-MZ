#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
================================================================================
COMPLETE Visualization & Analysis Script for DINOv3 Joint Training
TASK 1 OPTIMIZED VERSION
================================================================================

Comprehensive toolkit for analyzing DINOv3-based joint training results.
This version is optimized for Task 1 (Organ Recognition) maximization.

Key Features:
- Model selection based on Task 1 Macro F1 (not joint score)
- Loss weights: λ₁=2.0, λ₂=0.3, λ₃=0.3
- Gradient contribution: Task 1 76.9%, Task 2 23.1%

Features:
1. Robust training log parsing with flexible regex matching
2. Comprehensive training curves (6 subplots) with best model markers
3. Model inference on test set
4. Detailed qualitative examples with large image panels
5. Task 2 per-class performance metrics visualization
6. Detailed classification reports with sample counts
7. Performance visualizations and confusion matrices
"""

import argparse
import json
import logging
import os
import re
import resource
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score, 
    precision_score, recall_score, accuracy_score
)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

import dinov3.models.vision_transformer as vits

# --- Setup & Fixes ---
try:
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(hard, 8192), hard))
except (ValueError, OSError):
    pass
torch.multiprocessing.set_sharing_strategy('file_system')

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", force=True)
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
logger = logging.getLogger(__name__)

LOCATION_NAMES = ["Superior", "Middle", "Inferior"]

# --- Dataset Definition ---
class JointDataset(Dataset):
    def __init__(self, task1_data_dir, task2_data_dir, organ_mapping, transform=None, is_test=False):
        self.task1_data_dir = Path(task1_data_dir)
        self.task2_data_dir = Path(task2_data_dir)
        self.organ_mapping = organ_mapping
        self.transform = transform
        self.is_test = is_test
        self.slices, self.labels, self.image_paths = [], {}, {}
        self.num_organs = len(self.organ_mapping)

        logger.info(f"Loading joint dataset from T1: {self.task1_data_dir.name} and T2: {self.task2_data_dir.name}")
        
        task1_labels_cache = {}
        for case_path in tqdm(self.task1_data_dir.iterdir(), desc=f"Loading Task 1 labels from {self.task1_data_dir.name}"):
            if not case_path.is_dir(): continue
            labels_path = case_path / "labels.json"
            if labels_path.exists():
                with open(labels_path, 'r') as f:
                    for slice_info in json.load(f):
                        slice_key = f"{case_path.name}_slice_{slice_info['slice_idx']:04d}"
                        organ_vector = [0] * self.num_organs
                        for organ in slice_info.get("organs", []):
                            if organ in self.organ_mapping:
                                organ_vector[self.organ_mapping[organ] - 1] = 1
                        task1_labels_cache[slice_key] = torch.tensor(organ_vector, dtype=torch.float32)

        task2_labels_cache = {}
        for case_path in tqdm(self.task2_data_dir.iterdir(), desc=f"Loading Task 2 labels from {self.task2_data_dir.name}"):
            if not case_path.is_dir(): continue
            labels_path = case_path / "labels.json"
            if labels_path.exists():
                with open(labels_path, 'r') as f:
                    for slice_info in json.load(f):
                        if 'anatomical_location_continuous' not in slice_info: continue
                        slice_key = f"{case_path.name}_slice_{slice_info['slice_idx']:04d}"
                        continuous_val = float(slice_info['anatomical_location_continuous'])
                        discrete_val = 0 if continuous_val < 0.333 else 1 if continuous_val < 0.667 else 2
                        task2_labels_cache[slice_key] = {
                            'continuous': torch.tensor(continuous_val, dtype=torch.float32),
                            'discrete': torch.tensor(discrete_val, dtype=torch.long)
                        }

        common_keys = set(task1_labels_cache.keys()) & set(task2_labels_cache.keys())
        self.slices = sorted(list(common_keys))

        for key in self.slices:
            self.labels[key] = {
                'task1': task1_labels_cache[key],
                'task2_continuous': task2_labels_cache[key]['continuous'],
                'task2_discrete': task2_labels_cache[key]['discrete']
            }
            case_id, _, slice_idx_str = key.rpartition('_slice_')
            slice_idx = int(slice_idx_str)
            self.image_paths[key] = self.task1_data_dir / case_id / f"slice_{slice_idx:04d}.npz"

        logger.info(f"Found {len(self.slices)} common slices.")

    def __len__(self):
        return len(self.slices)

    def __getitem__(self, idx):
        slice_key = self.slices[idx]
        labels = self.labels[slice_key]

        if not self.is_test:
            return labels['task1'], labels['task2_discrete']

        npz_path = self.image_paths[slice_key]
        data = np.load(npz_path)
        image_np = data["image"]
        image_np = (image_np - image_np.min()) / (image_np.max() - image_np.min() + 1e-8) * 255
        image_np = image_np.astype(np.uint8)
        image_pil = Image.fromarray(image_np).convert('RGB')

        if self.transform:
            image_tensor = self.transform(image_pil)
        else:
            image_tensor = transforms.ToTensor()(image_pil)

        return image_tensor, labels['task1'], labels['task2_continuous'], labels['task2_discrete'], slice_key

# --- Model Definition & Loading ---
class JointModel(nn.Module):
    def __init__(self, num_organs=117, embed_dim=384, hidden_dim=256):
        super().__init__()
        self.backbone = vits.vit_small(patch_size=16)
        self.backbone.head = nn.Identity()
        self.shared_feature = nn.Sequential(nn.Linear(embed_dim, hidden_dim), nn.ReLU(), nn.Dropout(0.1))
        self.task1_head = nn.Linear(hidden_dim, num_organs)
        self.task2_class_head = nn.Linear(hidden_dim, 3)
        self.task2_reg_head = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        features = self.backbone(x)
        shared = self.shared_feature(features)
        return self.task1_head(shared), self.task2_class_head(shared), torch.sigmoid(self.task2_reg_head(shared))

def load_joint_model(model_path, num_organs):
    logger.info(f"Loading joint model from: {model_path}")
    model = JointModel(num_organs=num_organs)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    logger.info("✓ Joint model loaded successfully.")
    return model

# --- Log Parsing ---
def parse_joint_log(log_path):
    logger.info(f"Parsing joint training log from {log_path}...")
    metrics = defaultdict(list)
    epoch_data = {}
    current_epoch = None

    with open(log_path, 'r') as f:
        for line in f:
            if '[Val]:' in line and '%' in line: continue
            
            val_loss_match = re.search(r"Epoch\s+(\d+)\s+Val Loss:\s+([\d.]+)", line)
            if val_loss_match:
                current_epoch = int(val_loss_match.group(1))
                if current_epoch not in epoch_data: epoch_data[current_epoch] = {}
                epoch_data[current_epoch]['val_loss'] = float(val_loss_match.group(2))
                continue

            if "Task 1" in line and "Macro F1" in line:
                f1_match = re.search(r"Macro F1:\s*([\d.]+)", line)
                prec_match = re.search(r"Precision:\s*([\d.]+)", line)
                rec_match = re.search(r"Recall:\s*([\d.]+)", line)
                if current_epoch and f1_match:
                    epoch_data[current_epoch]['val_t1_f1'] = float(f1_match.group(1))
                if current_epoch and prec_match:
                    epoch_data[current_epoch]['val_t1_prec'] = float(prec_match.group(1))
                if current_epoch and rec_match:
                    epoch_data[current_epoch]['val_t1_recall'] = float(rec_match.group(1))
                continue

            if "Task 2" in line and "Class Acc" in line:
                acc_match = re.search(r"Class Acc:\s*([\d.]+)", line)
                mse_match = re.search(r"MSE:\s*([\d.]+)", line)
                if current_epoch and acc_match:
                    epoch_data[current_epoch]['val_t2_acc'] = float(acc_match.group(1))
                if current_epoch and mse_match:
                    epoch_data[current_epoch]['val_t2_mse'] = float(mse_match.group(1))
                continue

            # For Task 1 optimized version: try to find Joint Score line
            if "Joint Score" in line and "0.6*F1" in line:
                joint_match = re.search(r"Joint Score.*:\s*([\d.]+)", line)
                if current_epoch and joint_match:
                    epoch_data[current_epoch]['val_joint_score'] = float(joint_match.group(1))
                continue
            
            # If no Joint Score line found, calculate it from Task 1 F1 and Task 2 Acc
            # This is for Task 1 optimized version where Joint Score might not be logged

    sorted_epochs = sorted(epoch_data.keys())
    logger.info(f"Found {len(sorted_epochs)} epochs in log file.")
    
    # Try to find complete epochs with all required metrics
    for epoch in sorted_epochs:
        has_loss = 'val_loss' in epoch_data[epoch]
        has_t1_f1 = 'val_t1_f1' in epoch_data[epoch]
        has_t2_acc = 'val_t2_acc' in epoch_data[epoch]
        
        if has_loss and has_t1_f1 and has_t2_acc:
            metrics['epoch'].append(epoch)
            for key, value in epoch_data[epoch].items():
                metrics[key].append(value)
            
            # Calculate joint score if not present
            if 'val_joint_score' not in epoch_data[epoch]:
                joint_score = 0.6 * epoch_data[epoch]['val_t1_f1'] + 0.4 * epoch_data[epoch]['val_t2_acc']
                metrics['val_joint_score'].append(joint_score)
            
            # Fill in missing precision/recall with defaults if needed
            if 'val_t1_prec' not in epoch_data[epoch]:
                metrics['val_t1_prec'].append(epoch_data[epoch].get('val_t1_prec', 0.0))
            if 'val_t1_recall' not in epoch_data[epoch]:
                metrics['val_t1_recall'].append(epoch_data[epoch].get('val_t1_recall', 0.0))

    if not metrics['epoch']:
        logger.error("Could not parse any complete epochs from log.")
        logger.error(f"Found {len(epoch_data)} epochs total.")
        return None, None

    best_idx = np.argmax(metrics['val_t1_f1'])  # Use Task 1 F1 for best model selection
    best_metrics = {key: metrics[key][best_idx] for key in metrics}
    logger.info(f"Parsed {len(metrics['epoch'])} epochs. Best Task 1 F1 at epoch {best_metrics['epoch']:.0f}.")
    return metrics, best_metrics

# --- Plotting Functions ---
def plot_comprehensive_curves(metrics, best_metrics, save_dir):
    logger.info("Plotting comprehensive training curves...")
    if not metrics: return

    fig, axs = plt.subplots(3, 2, figsize=(20, 24))
    fig.suptitle('Joint Training & Validation Performance Analysis', fontsize=20, y=0.96)
    epochs = metrics['epoch']
    best_epoch_num = best_metrics['epoch']
    best_epoch_idx = epochs.index(best_epoch_num)

    plot_defs = [
        ('Overall Validation Loss', 'val_loss', 'r-o'),
        ('Task 1 - F1 Score (Macro)', 'val_t1_f1', 'b-o'),
        ('Task 1 - Precision & Recall', ['val_t1_prec', 'val_t1_recall'], ['c-o', 'm-o']),
        ('Task 2 - Classification Accuracy', 'val_t2_acc', 'g-o'),
        ('Task 2 - MSE', 'val_t2_mse', 'y-o'),
        ('Joint Score', 'val_joint_score', 'k-o')
    ]

    for i, (title, key, style) in enumerate(plot_defs):
        ax = axs.flat[i]
        if isinstance(key, list):
            ax.plot(epochs, metrics[key[0]], style[0], label='Precision')
            ax.plot(epochs, metrics[key[1]], style[1], label='Recall')
            best_val1 = metrics[key[0]][best_epoch_idx]
            best_val2 = metrics[key[1]][best_epoch_idx]
            ax.plot(best_epoch_num, best_val1, 'g*', markersize=15)
            ax.plot(best_epoch_num, best_val2, 'g*', markersize=15)
        else:
            ax.plot(epochs, metrics[key], style, label=f'Validation {title.split(" - ")[-1]}')
            best_val = metrics[key][best_epoch_idx]
            ax.plot(best_epoch_num, best_val, 'g*', markersize=15, label=f'Best Model (Epoch {best_epoch_num:.0f})')
            ax.annotate(f'{best_val:.4f}', (best_epoch_num, best_val), textcoords="offset points", xytext=(0,10), ha='center', color='green')
        
        ax.set_title(title, fontsize=14)
        ax.set_xlabel('Epochs', fontsize=12)
        ax.set_ylabel(title.split(' - ')[-1], fontsize=12)
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_path = save_dir / 'joint_training_performance_curves.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    logger.info(f"Saved training curves to {save_path}")
    plt.close()

# --- Task 2 Per-Class Metrics Visualization ---
def plot_task2_metrics(y_true, y_pred, save_dir):
    logger.info("Plotting Task 2 per-class metrics...")
    
    precisions = []
    recalls = []
    f1_scores = []
    
    for class_idx in range(len(LOCATION_NAMES)):
        y_true_binary = (y_true == class_idx).astype(int)
        y_pred_binary = (y_pred == class_idx).astype(int)
        
        prec = precision_score(y_true_binary, y_pred_binary, zero_division=0)
        rec = recall_score(y_true_binary, y_pred_binary, zero_division=0)
        f1 = f1_score(y_true_binary, y_pred_binary, zero_division=0)
        
        precisions.append(prec)
        recalls.append(rec)
        f1_scores.append(f1)
    
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('Task 2 - Per-Location Performance Metrics', fontsize=16, y=1.02)
    
    colors = ['#2ecc71', '#3498db', '#e74c3c']
    
    # Precision
    axs[0].bar(LOCATION_NAMES, precisions, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
    axs[0].set_title('Precision by Location', fontsize=14)
    axs[0].set_ylabel('Precision', fontsize=12)
    axs[0].set_ylim([0, 1.0])
    for i, v in enumerate(precisions):
        axs[0].text(i, v + 0.02, f'{v:.3f}', ha='center', fontsize=11, fontweight='bold')
    axs[0].grid(True, axis='y', alpha=0.3)
    
    # Recall
    axs[1].bar(LOCATION_NAMES, recalls, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
    axs[1].set_title('Recall by Location', fontsize=14)
    axs[1].set_ylabel('Recall', fontsize=12)
    axs[1].set_ylim([0, 1.0])
    for i, v in enumerate(recalls):
        axs[1].text(i, v + 0.02, f'{v:.3f}', ha='center', fontsize=11, fontweight='bold')
    axs[1].grid(True, axis='y', alpha=0.3)
    
    # F1 Score
    axs[2].bar(LOCATION_NAMES, f1_scores, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
    axs[2].set_title('F1 Score by Location', fontsize=14)
    axs[2].set_ylabel('F1 Score', fontsize=12)
    axs[2].set_ylim([0, 1.0])
    for i, v in enumerate(f1_scores):
        axs[2].text(i, v + 0.02, f'{v:.3f}', ha='center', fontsize=11, fontweight='bold')
    axs[2].grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    save_path = save_dir / 'task2_per_class_metrics.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    logger.info(f"Saved Task 2 metrics to {save_path}")
    plt.close()

# --- Qualitative Examples (ENLARGED) ---
def _save_annotated_example(image_path, save_path, gt_labels, pred_labels, class_names, score, target_class_name, target_class_idx, task_type):
    try:
        data = np.load(image_path)
        image_np = data["image"]
        image_np = (image_np - image_np.min()) / (image_np.max() - image_np.min() + 1e-8) * 255
        image_np = image_np.astype(np.uint8)
        image_pil = Image.fromarray(image_np).convert('RGB')

        # Calculate required height for all content with multi-column layout
        if task_type == 'task1':
            gt_organs = [class_names[i] for i, label in enumerate(gt_labels) if label == 1]
            pred_organs = [class_names[i] for i, label in enumerate(pred_labels) if label == 1]
            organs_per_row = 2  # Display 2 organs per row
            gt_rows = (len(gt_organs) + organs_per_row - 1) // organs_per_row
            pred_rows = (len(pred_organs) + organs_per_row - 1) // organs_per_row
            required_height = 20 + 25 + 28 + 20 + 28 + 20 + 28 + 35 + 20 + 25 + (gt_rows * 22) + 15 + 20 + 25 + (pred_rows * 22) + 50
        else:
            required_height = 20 + 25 + 28 + 20 + 28 + 20 + 28 + 35 + 20 + 50

        width, height = image_pil.size
        new_width = width + 600
        new_height = max(height, required_height)
        
        annotated_image = Image.new('RGB', (new_width, new_height), 'white')
        annotated_image.paste(image_pil, (0, 0))

        draw = ImageDraw.Draw(annotated_image)
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", 16)
            font_bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
        except IOError:
            font, font_bold = ImageFont.load_default(), ImageFont.load_default()

        x_start, y_pos = width + 20, 20

        draw.text((x_start, y_pos), "TARGET CLASS", fill="black", font=font_bold); y_pos += 25
        draw.text((x_start, y_pos), f"{target_class_name}", fill="darkblue", font=font); y_pos += 28

        if task_type == 'task1':
            gt_present = 'YES' if gt_labels[target_class_idx] == 1 else 'NO'
            pred_present = 'YES' if pred_labels[target_class_idx] == 1 else 'NO'
        else:
            gt_present = LOCATION_NAMES[gt_labels]
            pred_present = LOCATION_NAMES[pred_labels]

        draw.text((x_start, y_pos), "Ground Truth:", fill="green", font=font_bold); y_pos += 20
        draw.text((x_start + 15, y_pos), gt_present, fill="green", font=font); y_pos += 28
        draw.text((x_start, y_pos), "Predicted:", fill="blue", font=font_bold); y_pos += 20
        draw.text((x_start + 15, y_pos), pred_present, fill="blue", font=font); y_pos += 28
        draw.text((x_start, y_pos), f"Confidence: {score:.4f}", fill="darkred", font=font); y_pos += 35

        draw.line([(x_start - 10, y_pos), (new_width - 15, y_pos)], fill="gray", width=3); y_pos += 20

        if task_type == 'task1':
            draw.text((x_start, y_pos), "GROUND TRUTH LABELS", fill="green", font=font_bold); y_pos += 25
            gt_organs = [class_names[i] for i, label in enumerate(gt_labels) if label == 1]
            
            # Display organs in 2 columns
            organs_per_row = 2
            for row_idx in range(0, len(gt_organs), organs_per_row):
                row_organs = gt_organs[row_idx:row_idx + organs_per_row]
                row_text = "  ".join([f"• {organ}" for organ in row_organs])
                draw.text((x_start + 10, y_pos), row_text, fill="green", font=font)
                y_pos += 22
            
            y_pos += 15

            draw.line([(x_start - 10, y_pos), (new_width - 15, y_pos)], fill="gray", width=3); y_pos += 20
            draw.text((x_start, y_pos), "PREDICTED LABELS", fill="blue", font=font_bold); y_pos += 25
            pred_organs = [class_names[i] for i, label in enumerate(pred_labels) if label == 1]
            
            # Display organs in 2 columns
            for row_idx in range(0, len(pred_organs), organs_per_row):
                row_organs = pred_organs[row_idx:row_idx + organs_per_row]
                row_text = "  ".join([f"• {organ}" for organ in row_organs])
                draw.text((x_start + 10, y_pos), row_text, fill="blue", font=font)
                y_pos += 22

        annotated_image.save(save_path)
    except Exception as e:
        logger.warning(f"Failed to save annotated example {image_path}: {e}")

def generate_qualitative_examples(test_dataset, preds, organ_names, save_dir, num_examples=3):
    logger.info("Generating qualitative examples (ENLARGED)...")
    qual_dir = save_dir / "qualitative_examples"
    qual_dir.mkdir(exist_ok=True)

    # Task 1
    t1_dir = qual_dir / "task1_organ_recognition"
    t1_dir.mkdir(exist_ok=True)
    y_true, y_pred, y_scores, slice_keys = preds['t1_labels'], preds['t1_preds'], preds['t1_scores'], preds['slice_keys']
    for class_idx, class_name in enumerate(tqdm(organ_names, desc="Generating Task 1 Examples")):
        class_dir = t1_dir / class_name.replace("/", "_")
        class_dir.mkdir(exist_ok=True)
        categories = {"TP": [], "FP": [], "FN": [], "TN": []}
        for i in range(len(y_true)):
            true, pred = y_true[i, class_idx], y_pred[i, class_idx]
            if true and pred: categories["TP"].append(i)
            elif not true and pred: categories["FP"].append(i)
            elif true and not pred: categories["FN"].append(i)
            elif not true and not pred: categories["TN"].append(i)
        for cat, indices in categories.items():
            for i, sample_idx in enumerate(indices[:num_examples]):
                _save_annotated_example(test_dataset.image_paths[slice_keys[sample_idx]], class_dir / f"{cat}_{i}.png", y_true[sample_idx], y_pred[sample_idx], organ_names, y_scores[sample_idx, class_idx], class_name, class_idx, 'task1')

    # Task 2
    t2_dir = qual_dir / "task2_location_recognition"
    t2_dir.mkdir(exist_ok=True)
    y_true, y_pred, y_scores, slice_keys = preds['t2_labels_d'], preds['t2_preds_d'], preds['t2_scores_d'], preds['slice_keys']
    for class_idx, class_name in enumerate(tqdm(LOCATION_NAMES, desc="Generating Task 2 Examples")):
        class_dir = t2_dir / class_name
        class_dir.mkdir(exist_ok=True)
        categories = {"TP": [], "FP": [], "FN": []}
        for i in range(len(y_true)):
            true, pred = y_true[i], y_pred[i]
            if true == class_idx and pred == class_idx: categories["TP"].append(i)
            elif true != class_idx and pred == class_idx: categories["FP"].append(i)
            elif true == class_idx and pred != class_idx: categories["FN"].append(i)
        for cat, indices in categories.items():
            for i, sample_idx in enumerate(indices[:num_examples]):
                _save_annotated_example(test_dataset.image_paths[slice_keys[sample_idx]], class_dir / f"{cat}_{i}.png", y_true[sample_idx], y_pred[sample_idx], LOCATION_NAMES, y_scores[sample_idx, class_idx], class_name, class_idx, 'task2')

# --- Report Generation ---
def count_class_samples(datasets_dict, organ_names):
    logger.info("Counting class samples across all data splits...")
    class_counts = {split: defaultdict(int) for split in datasets_dict.keys()}
    for split, loader in datasets_dict.items():
        if not loader: continue
        for batch in tqdm(loader, desc=f"Counting {split} samples"):
            t1_labels = batch[0]
            for i, organ_name in enumerate(organ_names):
                if isinstance(t1_labels, torch.Tensor):
                    class_counts[split][organ_name] += int(t1_labels[:, i].sum().item())
                else:
                    class_counts[split][organ_name] += int(t1_labels[:, i].sum())
    return class_counts

def generate_detailed_report(report, save_dir, class_counts, best_val_metrics):
    logger.info("Generating detailed text classification report...")
    class_metrics = {k: v for k, v in report.items() if isinstance(v, dict)}
    sorted_classes = sorted(class_metrics.items(), key=lambda item: item[1]['f1-score'], reverse=True)
    
    report_text = f"DETAILED CLASSIFICATION REPORT - DINOv3 Joint Training\n" + "="*100 + "\n"
    report_text += f"BEST VALIDATION METRICS (Epoch: {best_val_metrics.get('epoch', 'N/A'):.0f})\n" + "-"*100 + "\n"
    report_text += f"- F1 (Macro): {best_val_metrics.get('val_t1_f1', 0):.4f}\n"
    report_text += f"- Joint Score: {best_val_metrics.get('val_joint_score', 0):.4f}\n\n"
    report_text += "PER-CLASS PERFORMANCE ON TEST SET (Task 1, sorted by F1-Score)\n" + "="*100 + "\n"
    report_text += f"{'Rank':<6} {'Class Name':<40} {'F1-Score':<12} {'Precision':<12} {'Recall':<12} {'Support':<10}\n" + "-"*100 + "\n"
    
    for rank, (class_name, metrics) in enumerate(sorted_classes, 1):
        f1, prec, rec, sup = metrics.get('f1-score', 0), metrics.get('precision', 0), metrics.get('recall', 0), int(metrics.get('support', 0))
        train_count = class_counts.get('train', {}).get(class_name, 0)
        val_count = class_counts.get('val', {}).get(class_name, 0)
        report_text += f"{rank:<6} {class_name:<40} {f1:<12.4f} {prec:<12.4f} {rec:<12.4f} {sup:<10}\n"
        report_text += f"       └─ Samples (Train/Val/Test): {train_count} / {val_count} / {sup}\n"
    
    report_text += "\n" + "="*100 + "\nOVERALL TEST METRICS (Task 1):\n"
    report_text += f"- Macro Avg F1-Score:    {report.get('macro avg', {}).get('f1-score', 0):.4f}\n"
    report_text += f"- Weighted Avg F1-Score: {report.get('weighted avg', {}).get('f1-score', 0):.4f}\n"
    
    save_path = save_dir / 'detailed_classification_report.txt'
    with open(save_path, 'w') as f: f.write(report_text)
    logger.info(f"Saved detailed report to {save_path}")

# --- Main Execution ---
@torch.no_grad()
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Starting comprehensive analysis. Results will be saved to {output_dir}")

    with open(args.organ_mapping_path) as f: organ_mapping = json.load(f)
    organ_names = sorted(organ_mapping, key=organ_mapping.get)

    # 1. Parse Log
    metrics, best_metrics = parse_joint_log(args.log_file)
    plot_comprehensive_curves(metrics, best_metrics, output_dir)

    # 2. Load Data
    transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    test_dataset = JointDataset(args.task1_data_path, args.task2_data_path, organ_mapping, transform, is_test=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # 3. Load Model & Predict
    model = load_joint_model(args.model_path, len(organ_names)).to(device).eval()
    t1_logits, t2_logits, t2_reg = [], [], []
    t1_labels, t2_labels_c, t2_labels_d, slice_keys = [], [], [], []
    for img, l1, l2c, l2d, keys in tqdm(test_loader, desc="Running Inference"):
        o1, o2, o3 = model(img.to(device))
        t1_logits.append(o1.cpu()); t2_logits.append(o2.cpu()); t2_reg.append(o3.cpu())
        t1_labels.append(l1); t2_labels_c.append(l2c); t2_labels_d.append(l2d); slice_keys.extend(keys)
    
    preds = {
        't1_scores': torch.sigmoid(torch.cat(t1_logits)),
        't1_labels': torch.cat(t1_labels).numpy(),
        't2_scores_d': torch.softmax(torch.cat(t2_logits), dim=1),
        't2_labels_d': torch.cat(t2_labels_d).numpy(),
        't2_preds_c': torch.cat(t2_reg).squeeze().numpy(),
        't2_labels_c': torch.cat(t2_labels_c).numpy(),
        'slice_keys': slice_keys
    }
    preds['t1_preds'] = (preds['t1_scores'] > 0.5).int().numpy()
    preds['t2_preds_d'] = torch.argmax(preds['t2_scores_d'], dim=1).numpy()

    # 4. Generate Visualizations & Reports
    generate_qualitative_examples(test_dataset, preds, organ_names, output_dir)
    plot_task2_metrics(preds['t2_labels_d'], preds['t2_preds_d'], output_dir)

    # Task 1 Report
    t1_report = classification_report(preds['t1_labels'], preds['t1_preds'], target_names=organ_names, output_dict=True, zero_division=0)
    with open(output_dir / "task1_report.json", 'w') as f: json.dump(t1_report, f, indent=2)
    
    # Count samples
    logger.info("Loading train and val datasets for sample counting...")
    try:
        train_dataset = JointDataset(args.task1_data_path.replace('test', 'train'), args.task2_data_path.replace('test', 'train'), organ_mapping, is_test=False)
        val_dataset = JointDataset(args.task1_data_path.replace('test', 'val'), args.task2_data_path.replace('test', 'val'), organ_mapping, is_test=False)
        train_loader = DataLoader(train_dataset, batch_size=256, shuffle=False, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False, num_workers=0)
        class_counts = count_class_samples({'train': train_loader, 'val': val_loader}, organ_names)
    except Exception as e:
        logger.warning(f"Could not load train/val datasets for counting: {e}. Using empty counts.")
        class_counts = {'train': defaultdict(int), 'val': defaultdict(int)}
    generate_detailed_report(t1_report, output_dir, class_counts, best_metrics)

    # Task 2 CM
    cm = confusion_matrix(preds['t2_labels_d'], preds['t2_preds_d'])
    plt.figure(figsize=(8, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=LOCATION_NAMES, yticklabels=LOCATION_NAMES)
    plt.title('Task 2 - Location Classification Confusion Matrix')
    plt.xlabel('Predicted'); plt.ylabel('True')
    plt.savefig(output_dir / "task2_confusion_matrix.png", dpi=150, bbox_inches='tight'); plt.close()

    # Task 2 Report
    t2_report = classification_report(preds['t2_labels_d'], preds['t2_preds_d'], target_names=LOCATION_NAMES, output_dict=True, zero_division=0)
    with open(output_dir / "task2_report.json", 'w') as f: json.dump(t2_report, f, indent=2)

    logger.info("✓✓✓ Comprehensive analysis complete! ✓✓✓")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Comprehensive visualization for DINOv3 Joint Training")
    parser.add_argument('--model_path', type=str, default='/vol/bitbucket/mz325/projects/dinov3-main/output_joint_training_task1_optimized/best_joint_model.pth')
    parser.add_argument('--task1_data_path', type=str, default='/vol/bitbucket/mz325/totalseg_organ_recognition_data/test')
    parser.add_argument('--task2_data_path', type=str, default='/vol/bitbucket/mz325/totalseg_location_recognition_data/test')
    parser.add_argument('--organ_mapping_path', type=str, default='/vol/bitbucket/mz325/totalseg_organ_recognition_data/organ_mapping.json')
    parser.add_argument('--log_file', type=str, default='/vol/bitbucket/mz325/projects/dinov3-main/joint_training_task1_optimized_error.log')
    parser.add_argument('--output_dir', type=str, default='/vol/bitbucket/mz325/projects/dinov3-main/analysis_reports/joint_training_task1_optimized_visualization')
    parser.add_argument('--batch_size', type=int, default=32)
    args = parser.parse_args()
    main(args)