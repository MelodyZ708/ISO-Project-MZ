#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
================================================================================
COMPLETE Visualization & Analysis Script for DINOv3 Joint Training (Final)
Updated with Weighted Accuracy for Task 1 & Default Paths
================================================================================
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

            if "Joint Score" in line and "0.6*F1" in line:
                joint_match = re.search(r"Joint Score.*:\s*([\d.]+)", line)
                if current_epoch and joint_match:
                    epoch_data[current_epoch]['val_joint_score'] = float(joint_match.group(1))
                continue

    sorted_epochs = sorted(epoch_data.keys())
    logger.info(f"Found {len(sorted_epochs)} epochs in log file.")
    
    for epoch in sorted_epochs:
        has_loss = 'val_loss' in epoch_data[epoch]
        has_t1_f1 = 'val_t1_f1' in epoch_data[epoch]
        has_t2_acc = 'val_t2_acc' in epoch_data[epoch]
        has_joint = 'val_joint_score' in epoch_data[epoch]
        
        if has_loss and has_t1_f1 and has_t2_acc and has_joint:
            metrics['epoch'].append(epoch)
            for key, value in epoch_data[epoch].items():
                metrics[key].append(value)

    if not metrics['epoch']:
        logger.error("Could not parse any complete epochs from log.")
        logger.error(f"Found {len(epoch_data)} epochs total.")
        return None, None

    best_idx = np.argmax(metrics['val_joint_score'])
    best_metrics = {key: metrics[key][best_idx] for key in metrics}
    logger.info(f"Parsed {len(metrics['epoch'])} epochs. Best joint score at epoch {best_metrics['epoch']:.0f}.")
    return metrics, best_metrics

# --- Plotting Functions ---
def plot_comprehensive_curves(metrics, best_metrics, save_dir):
    logger.info("Plotting comprehensive training curves...")
    if not metrics: return

    fig, axs = plt.subplots(3, 2, figsize=(20, 24))
    epochs = metrics['epoch']
    best_epoch = best_metrics['epoch']

    # 1. Val Loss
    axs[0, 0].plot(epochs, metrics['val_loss'], 'b-o', label='Val Loss')
    axs[0, 0].set_title("Validation Loss", fontsize=14)
    axs[0, 0].set_xlabel("Epoch")
    axs[0, 0].set_ylabel("Loss")
    axs[0, 0].grid(True, alpha=0.3)
    axs[0, 0].axvline(x=best_epoch, color='r', linestyle='--', label=f'Best Epoch ({best_epoch})')
    axs[0, 0].legend()

    # 2. Joint Score
    axs[0, 1].plot(epochs, metrics['val_joint_score'], 'g-s', label='Joint Score')
    axs[0, 1].set_title("Joint Score (Weighted)", fontsize=14)
    axs[0, 1].set_xlabel("Epoch")
    axs[0, 1].set_ylabel("Score")
    axs[0, 1].grid(True, alpha=0.3)
    axs[0, 1].axvline(x=best_epoch, color='r', linestyle='--')
    axs[0, 1].legend()

    # 3. Task 1 F1
    axs[1, 0].plot(epochs, metrics['val_t1_f1'], 'm-^', label='Task 1 Macro F1')
    axs[1, 0].set_title("Task 1: Organ Recognition (Macro F1)", fontsize=14)
    axs[1, 0].set_xlabel("Epoch")
    axs[1, 0].set_ylabel("F1 Score")
    axs[1, 0].grid(True, alpha=0.3)
    axs[1, 0].axvline(x=best_epoch, color='r', linestyle='--')
    axs[1, 0].legend()

    # 4. Task 1 Precision/Recall
    axs[1, 1].plot(epochs, metrics['val_t1_prec'], 'c--', label='Precision')
    axs[1, 1].plot(epochs, metrics['val_t1_recall'], 'y--', label='Recall')
    axs[1, 1].set_title("Task 1: Precision vs Recall", fontsize=14)
    axs[1, 1].set_xlabel("Epoch")
    axs[1, 1].set_ylabel("Score")
    axs[1, 1].grid(True, alpha=0.3)
    axs[1, 1].axvline(x=best_epoch, color='r', linestyle='--')
    axs[1, 1].legend()

    # 5. Task 2 Accuracy
    axs[2, 0].plot(epochs, metrics['val_t2_acc'], 'k-d', label='Task 2 Accuracy')
    axs[2, 0].set_title("Task 2: Location Classification Acc", fontsize=14)
    axs[2, 0].set_xlabel("Epoch")
    axs[2, 0].set_ylabel("Accuracy")
    axs[2, 0].grid(True, alpha=0.3)
    axs[2, 0].axvline(x=best_epoch, color='r', linestyle='--')
    axs[2, 0].legend()

    # 6. Task 2 MSE
    axs[2, 1].plot(epochs, metrics['val_t2_mse'], 'r-x', label='Task 2 MSE')
    axs[2, 1].set_title("Task 2: Location Regression MSE", fontsize=14)
    axs[2, 1].set_xlabel("Epoch")
    axs[2, 1].set_ylabel("MSE")
    axs[2, 1].grid(True, alpha=0.3)
    axs[2, 1].axvline(x=best_epoch, color='r', linestyle='--')
    axs[2, 1].legend()

    plt.tight_layout()
    plt.savefig(save_dir / "comprehensive_training_curves.png", dpi=300)
    plt.close()

def plot_confusion_matrices(metrics, save_dir):
    logger.info("Plotting confusion matrices...")
    
    # Task 2 Confusion Matrix
    cm = confusion_matrix(metrics['t2_targets'], metrics['t2_preds'])
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=LOCATION_NAMES, yticklabels=LOCATION_NAMES)
    plt.title('Task 2 Confusion Matrix (Location)')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_dir / "task2_confusion_matrix.png", dpi=300)
    plt.close()

def plot_overall_metrics(metrics, save_dir):
    logger.info("Plotting overall metrics summary...")
    
    # Create a summary figure
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis('off')
    
    # Define metrics text
    text_str = (
        "OVERALL METRICS SUMMARY\n"
        "=======================\n\n"
        "Task 1: Organ Recognition\n"
        f"  - Weighted Accuracy: {metrics['t1_weighted_acc']:.4f} (TP+TN/All, Weighted)\n"
        f"  - Macro F1-Score:    {metrics['t1_macro_f1']:.4f}\n"
        f"  - Micro F1-Score:    {metrics['t1_micro_f1']:.4f}\n\n"
        "Task 2: Location Recognition\n"
        f"  - Class Accuracy:    {metrics['t2_acc']:.4f}\n"
        f"  - Regression MSE:    {metrics['t2_mse']:.6f}\n"
        f"  - Regression MAE:    {metrics['t2_mae']:.6f}\n\n"
        "Joint Score (0.5*W.Acc + 0.5*Acc): "
        f"{0.5*metrics['t1_weighted_acc'] + 0.5*metrics['t2_acc']:.4f}"
    )
    
    # Add text box
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.3)
    ax.text(0.05, 0.95, text_str, transform=ax.transAxes, fontsize=14,
            verticalalignment='top', bbox=props, family='monospace')
            
    plt.tight_layout()
    plt.savefig(save_dir / "overall_metrics_summary.png", dpi=300)
    plt.close()

# --- Evaluation Function ---
def evaluate_model(model, dataloader, device, organ_names):
    model.eval()
    t1_preds, t1_targets = [], []
    t2_preds, t2_targets = [], []
    t2_reg_preds, t2_reg_targets = [], []
    
    logger.info("Running inference on test set...")
    with torch.no_grad():
        for batch in tqdm(dataloader):
            imgs, t1_labels, t2_cont, t2_disc, _ = batch
            imgs = imgs.to(device)
            
            t1_out, t2_cls_out, t2_reg_out = model(imgs)
            
            # Task 1: Multi-label sigmoid > 0.5
            t1_pred = (torch.sigmoid(t1_out) > 0.5).float().cpu()
            t1_preds.append(t1_pred)
            t1_targets.append(t1_labels)
            
            # Task 2: Classification argmax
            t2_pred = torch.argmax(t2_cls_out, dim=1).cpu()
            t2_preds.append(t2_pred)
            t2_targets.append(t2_disc)
            
            # Task 2: Regression
            t2_reg_preds.append(t2_reg_out.cpu())
            t2_reg_targets.append(t2_cont)

    t1_preds = torch.cat(t1_preds).numpy()
    t1_targets = torch.cat(t1_targets).numpy()
    t2_preds = torch.cat(t2_preds).numpy()
    t2_targets = torch.cat(t2_targets).numpy()
    t2_reg_preds = torch.cat(t2_reg_preds).numpy().flatten()
    t2_reg_targets = torch.cat(t2_reg_targets).numpy().flatten()
    
    # --- Task 1 Metrics ---
    t1_macro_f1 = f1_score(t1_targets, t1_preds, average='macro', zero_division=0)
    t1_micro_f1 = f1_score(t1_targets, t1_preds, average='micro', zero_division=0)
    
    # Calculate Weighted Accuracy (One-vs-Rest)
    # Formula: sum(w_c * (TP_c + TN_c) / N)
    num_samples = t1_targets.shape[0]
    num_classes = t1_targets.shape[1]
    
    weighted_acc_sum = 0
    total_weight = 0
    
    for i in range(num_classes):
        y_true = t1_targets[:, i]
        y_pred = t1_preds[:, i]
        support = np.sum(y_true)
        
        # Calculate binary accuracy for this class
        bin_acc = accuracy_score(y_true, y_pred)
        
        # Accumulate weighted by support
        weighted_acc_sum += bin_acc * support
        total_weight += support
        
    t1_weighted_acc = weighted_acc_sum / total_weight if total_weight > 0 else 0
    
    # --- Task 2 Metrics ---
    t2_acc = accuracy_score(t2_targets, t2_preds)
    t2_mse = np.mean((t2_reg_targets - t2_reg_preds) ** 2)
    t2_mae = np.mean(np.abs(t2_reg_targets - t2_reg_preds))
    
    metrics = {
        "t1_macro_f1": t1_macro_f1,
        "t1_micro_f1": t1_micro_f1,
        "t1_weighted_acc": t1_weighted_acc,
        "t2_acc": t2_acc,
        "t2_mse": t2_mse,
        "t2_mae": t2_mae,
        "t1_preds": t1_preds,
        "t1_targets": t1_targets,
        "t2_preds": t2_preds,
        "t2_targets": t2_targets
    }
    
    return metrics

# --- Main Execution Block ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize DINOv3 Joint Training Results")
    parser.add_argument("--task1_data", type=str, 
                        default="/vol/bitbucket/mz325/totalseg_organ_recognition_data/test",
                        help="Path to Task 1 data")
    parser.add_argument("--task2_data", type=str, 
                        default="/vol/bitbucket/mz325/totalseg_location_recognition_data/test",
                        help="Path to Task 2 data")
    parser.add_argument("--model_path", type=str, 
                        default="/vol/bitbucket/mz325/projects/dinov3-main/output_joint_training/best_joint_model.pth",
                        help="Path to trained model checkpoint")
    parser.add_argument("--organ_list", type=str, 
                        default="/vol/bitbucket/mz325/totalseg_organ_recognition_data/organ_mapping.json",
                        help="Path to organ list JSON")
    parser.add_argument("--log_path", type=str, 
                        default="/vol/bitbucket/mz325/projects/dinov3-main/joint_training_error.log",
                        help="Path to training log for curve plotting")
    parser.add_argument("--output_dir", type=str, 
                        default="/vol/bitbucket/mz325/projects/dinov3-main/analysis_reports/joint_training_visualization_v2",
                        help="Directory to save results")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for inference")
    
    args = parser.parse_args()
    
    # Setup directories
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load organ mapping
    with open(args.organ_list, 'r') as f:
        data = json.load(f)
        # Handle different JSON formats
        if isinstance(data, list):
            organ_list = data
        elif isinstance(data, dict):
            # Assuming dict is {"organ": id} or {"id": "organ"}
            # Try to infer list of organs
            if all(isinstance(k, str) for k in data.keys()):
                organ_list = list(data.keys())
            else:
                organ_list = list(data.values())
        else:
            raise ValueError("Unknown organ list format")
            
    organ_mapping = {organ: i+1 for i, organ in enumerate(organ_list)}
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Plot Training Curves (if log provided)
    if args.log_path and os.path.exists(args.log_path):
        metrics_hist, best_metrics = parse_joint_log(args.log_path)
        plot_comprehensive_curves(metrics_hist, best_metrics, output_dir)
    
    # 2. Load Model
    model = load_joint_model(args.model_path, len(organ_list))
    model.to(device)
    
    # 3. Load Dataset
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    test_dataset = JointDataset(
        args.task1_data, args.task2_data, organ_mapping, 
        transform=transform, is_test=True
    )
    
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    
    # 4. Evaluate & Plot Metrics
    metrics = evaluate_model(model, test_loader, device, organ_list)
    plot_overall_metrics(metrics, output_dir)
    plot_confusion_matrices(metrics, output_dir)
    
    logger.info(f"All visualizations saved to {output_dir}")