#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
================================================================================
DINOv3 Joint Training: Task 1 (Organ Recognition) + Task 2 (Location Recognition)
OPTIMIZED FOR TASK 2 (Maximize Task 2 Classification Accuracy)
================================================================================

KEY CHANGES FOR TASK 2 OPTIMIZATION:
1. Loss weights: λ₁=0.5 (Task 1 reduced), λ₂=2.0 (Task 2 doubled), λ₃=2.0
2. Model selection: Based on Task 2 Classification Accuracy (not joint score)
3. Early stopping: Based on Task 2 Classification Accuracy (not joint score)

Architecture:
- Shared backbone: DINOv3 (frozen)
- Shared feature extractor: Linear(384 → 256)
- Task 1 head: Linear(256 → 117) for organ recognition [AUXILIARY]
- Task 2 classification head: Linear(256 → 3) for location classification [PRIMARY]
- Task 2 regression head: Linear(256 → 1) for location regression [PRIMARY]

Loss Function (TASK 2 OPTIMIZED):
- Total Loss = λ₁ * BCE_Loss (Task 1) + λ₂ * CE_Loss (Task 2 Class) + λ₃ * MSE_Loss (Task 2 Reg)
- λ₁ = 0.5 (Task 1 weight - reduced for regularization only)
- λ₂ = 2.0 (Task 2 classification weight - DOUBLED for stronger gradient signal)
- λ₃ = 2.0 (Task 2 regression weight - DOUBLED for stronger gradient signal)

Gradient Contribution:
- Task 1 (BCE): 0.5 / (0.5 + 2.0 + 2.0) = 11.1% ← REGULARIZATION
- Task 2 Class (CE): 2.0 / (0.5 + 2.0 + 2.0) = 44.4% ← DOMINANT
- Task 2 Reg (MSE): 2.0 / (0.5 + 2.0 + 2.0) = 44.4% ← DOMINANT

Model Selection & Early Stopping:
- Based on: Task 2 Classification Accuracy (not joint score)
- Strategy: Maximize Task 2 Accuracy, Task 1 provides regularization only

Expected Results:
- Task 1 (Organ Recognition):
  * Macro F1: ~0.42-0.47 (lower than balanced, but acceptable)
  * Hamming Accuracy: ~0.85-0.88
  * Exact Match Accuracy: ~0.20-0.25
  
- Task 2 (Location Recognition):
  * Classification Accuracy: >0.57 (better than balanced)
  * MSE: <0.07 (better than balanced)
  * MAE: <0.22 (better than balanced)
"""

import argparse
import json
import logging
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

import dinov3.models.vision_transformer as vits
from torchmetrics.classification import (
    MultilabelF1Score,
    MultilabelPrecision,
    MultilabelRecall,
)

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class JointDataset(Dataset):
    """
    Joint dataset for Task 1 (organ recognition) and Task 2 (location recognition).
    Loads both organ and location labels from the same slice.
    """
    
    def __init__(self, task1_data_dir, task2_data_dir, organ_mapping_path, transform=None):
        self.task1_data_dir = Path(task1_data_dir)
        self.task2_data_dir = Path(task2_data_dir)
        self.transform = transform
        self.slices = []
        
        # Load organ mapping
        with open(organ_mapping_path, "r") as f:
            self.organ_mapping = json.load(f)
        self.num_organs = len(self.organ_mapping)
        
        self.task1_labels = {}  # organ labels
        self.task2_continuous_labels = {}  # location continuous
        self.task2_discrete_labels = {}  # location discrete
        
        logger.info(f"Loading Task 1 (Organ) dataset from {task1_data_dir}...")
        # Load Task 1 labels
        for case_path in tqdm(self.task1_data_dir.iterdir(), desc="Loading Task 1"):
            if not case_path.is_dir():
                continue
            labels_path = case_path / "labels.json"
            if labels_path.exists():
                with open(labels_path, "r") as f:
                    case_labels = json.load(f)
                for slice_info in case_labels:
                    slice_key = f"{slice_info['case_id']}_slice_{slice_info['slice_idx']:04d}"
                    organ_vector = [0] * self.num_organs
                    for organ_name in slice_info.get("organs", []):
                        if organ_name in self.organ_mapping:
                            organ_idx = self.organ_mapping[organ_name] - 1
                            organ_vector[organ_idx] = 1
                    self.task1_labels[slice_key] = torch.tensor(organ_vector, dtype=torch.float32)
        
        logger.info(f"Loading Task 2 (Location) dataset from {task2_data_dir}...")
        # Load Task 2 labels
        for case_path in tqdm(self.task2_data_dir.iterdir(), desc="Loading Task 2"):
            if not case_path.is_dir():
                continue
            labels_path = case_path / "labels.json"
            if labels_path.exists():
                with open(labels_path, "r") as f:
                    case_labels = json.load(f)
                for slice_info in case_labels:
                    if 'anatomical_location_continuous' not in slice_info:
                        continue
                    
                    slice_key = f"{case_path.name}_slice_{slice_info['slice_idx']:04d}"
                    
                    # Load continuous label
                    continuous_value = float(slice_info['anatomical_location_continuous'])
                    self.task2_continuous_labels[slice_key] = torch.tensor(continuous_value, dtype=torch.float32)
                    
                    # Convert to discrete label
                    if continuous_value < 0.333:
                        discrete_label = 0
                    elif continuous_value < 0.667:
                        discrete_label = 1
                    else:
                        discrete_label = 2
                    self.task2_discrete_labels[slice_key] = torch.tensor(discrete_label, dtype=torch.long)
        
        # Find slices that have both Task 1 and Task 2 labels
        task1_keys = set(self.task1_labels.keys())
        task2_keys = set(self.task2_continuous_labels.keys())
        self.slices = list(task1_keys & task2_keys)
        
        logger.info(f"Loaded {len(self.slices)} slices with both Task 1 and Task 2 labels.")
        logger.info(f"  Task 1 total: {len(task1_keys)} slices")
        logger.info(f"  Task 2 total: {len(task2_keys)} slices")
        logger.info(f"  Intersection: {len(self.slices)} slices")
    
    def __len__(self):
        return len(self.slices)
    
    def __getitem__(self, idx):
        slice_key = self.slices[idx]
        
        # Parse slice key to get case_id and slice_idx
        # Try both naming conventions
        if "_slice_" in slice_key:
            case_id, _, slice_idx_str = slice_key.rpartition('_slice_')
            slice_idx = int(slice_idx_str)
        else:
            # Fallback
            parts = slice_key.split('_')
            case_id = '_'.join(parts[:-1])
            slice_idx = int(parts[-1])
        
        # Try to load from Task 1 directory first
        case_path = self.task1_data_dir / case_id
        if not case_path.exists():
            case_path = self.task2_data_dir / case_id
        
        npz_path = case_path / f"slice_{slice_idx:04d}.npz"
        
        # Load image
        data = np.load(npz_path)
        image = data["image"]
        
        # Handle 2D vs 3D images
        if len(image.shape) == 2:
            image = np.stack([image] * 3, axis=0)
        else:
            image = image.transpose(2, 0, 1)
        
        # Normalize
        image = (image - image.min()) / (image.max() - image.min() + 1e-8)
        image = torch.from_numpy(image).float()
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        return (image, 
                self.task1_labels[slice_key],
                self.task2_continuous_labels[slice_key],
                self.task2_discrete_labels[slice_key])


class JointModel(nn.Module):
    """
    Joint model for Task 1 (organ recognition) and Task 2 (location recognition).
    
    Architecture:
    - Backbone: DINOv3 (frozen)
    - Shared feature extractor: Linear(384 → 256)
    - Task 1 head: Linear(256 → 117) for organ recognition
    - Task 2 classification head: Linear(256 → 3) for location classification
    - Task 2 regression head: Linear(256 → 1) for location regression
    """
    
    def __init__(self, backbone, num_organs=117, embed_dim=384, hidden_dim=256):
        super().__init__()
        self.backbone = backbone
        
        # Shared feature extractor
        self.shared_feature = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # Task 1 head: organ recognition (multi-label)
        self.task1_head = nn.Linear(hidden_dim, num_organs)
        
        # Task 2 heads: location recognition
        self.task2_class_head = nn.Linear(hidden_dim, 3)  # classification
        self.task2_reg_head = nn.Linear(hidden_dim, 1)    # regression
    
    def forward(self, images):
        """
        Forward pass for joint learning.
        
        Args:
            images: (batch_size, 3, 224, 224)
            
        Returns:
            task1_logits: (batch_size, 117) - organ logits
            task2_class_logits: (batch_size, 3) - location classification logits
            task2_reg_pred: (batch_size, 1) - location regression predictions
        """
        # Extract DINOv3 features
        features = self.backbone(images)  # (batch_size, 384)
        
        # Shared feature extraction
        shared_features = self.shared_feature(features)  # (batch_size, 256)
        
        # Task 1 prediction
        task1_logits = self.task1_head(shared_features)  # (batch_size, 117)
        
        # Task 2 predictions
        task2_class_logits = self.task2_class_head(shared_features)  # (batch_size, 3)
        task2_reg_pred = torch.sigmoid(self.task2_reg_head(shared_features))  # (batch_size, 1)
        
        return task1_logits, task2_class_logits, task2_reg_pred


def build_joint_model(pretrained_path, num_organs=117):
    """
    Builds a DINOv3 model with joint learning heads.
    
    Args:
        pretrained_path: Path to pretrained DINOv3 model
        num_organs: Number of organs for Task 1
        
    Returns:
        JointModel instance
    """
    logger.info(f"Loading pretrained weights from {pretrained_path}")
    backbone = vits.vit_small(patch_size=16)
    state_dict = torch.load(pretrained_path, map_location="cpu")
    backbone.load_state_dict(state_dict, strict=False)
    
    logger.info("Freezing backbone model parameters...")
    for param in backbone.parameters():
        param.requires_grad = False
    
    # Remove the original head
    backbone.head = nn.Identity()
    
    # Create joint model
    model = JointModel(backbone, num_organs=num_organs, embed_dim=384, hidden_dim=256)
    
    logger.info("Created joint learning model with:")
    logger.info(f"  - Task 1 head: Linear(256 → {num_organs}) [Organ Recognition - AUXILIARY]")
    logger.info("  - Task 2 classification head: Linear(256 → 3) [Location Classification - PRIMARY ⭐]")
    logger.info("  - Task 2 regression head: Linear(256 → 1) [Location Regression - PRIMARY ⭐]")
    
    return model


def calculate_class_weights(train_dataset, clip_min=1.0, clip_max=100.0):
    """Calculate class weights for Task 1 based on organ distribution."""
    num_organs = train_dataset.num_organs
    
    logger.info(f"Calculating class weights for {num_organs} organs...")
    pos_counts = np.zeros(num_organs)
    for _, organ_labels, _, _ in tqdm(train_dataset, desc="Counting organ occurrences"):
        pos_counts += organ_labels.numpy()
    
    total_samples = len(train_dataset)
    neg_counts = total_samples - pos_counts
    pos_weight = neg_counts / (pos_counts + 1e-8)
    
    logger.info(f"Original weights range: [{pos_weight.min():.4f}, {pos_weight.max():.4f}]")
    pos_weight = np.clip(pos_weight, clip_min, clip_max)
    logger.info(f"Clipped weights range:  [{pos_weight.min():.4f}, {pos_weight.max():.4f}]")
    
    return torch.from_numpy(pos_weight).float()


def train_one_epoch(model, train_loader, criterion_bce, criterion_ce, criterion_mse, 
                   optimizer, device, epoch, lambda1=0.5, lambda2=2.0, lambda3=2.0):
    """Train for one epoch with joint learning (Task 2 optimized)."""
    model.train()
    total_bce_loss = 0
    total_ce_loss = 0
    total_mse_loss = 0
    total_loss = 0
    
    lr = optimizer.param_groups[0]['lr']
    pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Train] LR: {lr:.1e}")
    
    for images, task1_labels, task2_continuous, task2_discrete in pbar:
        images = images.to(device)
        task1_labels = task1_labels.to(device)
        task2_continuous = task2_continuous.to(device).unsqueeze(1)
        task2_discrete = task2_discrete.to(device)
        
        # Forward pass
        task1_logits, task2_class_logits, task2_reg_pred = model(images)
        
        # Compute losses
        bce_loss = criterion_bce(task1_logits, task1_labels)
        ce_loss = criterion_ce(task2_class_logits, task2_discrete)
        mse_loss = criterion_mse(task2_reg_pred, task2_continuous)
        
        # Combined loss (TASK 2 OPTIMIZED)
        loss = lambda1 * bce_loss + lambda2 * ce_loss + lambda3 * mse_loss
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_bce_loss += bce_loss.item()
        total_ce_loss += ce_loss.item()
        total_mse_loss += mse_loss.item()
        total_loss += loss.item()
        
        pbar.set_postfix({'loss': loss.item(), 'bce': bce_loss.item(), 
                         'ce': ce_loss.item(), 'mse': mse_loss.item()})
    
    avg_bce_loss = total_bce_loss / len(train_loader)
    avg_ce_loss = total_ce_loss / len(train_loader)
    avg_mse_loss = total_mse_loss / len(train_loader)
    avg_loss = total_loss / len(train_loader)
    
    logger.info(f"Epoch {epoch} Train Loss: {avg_loss:.6f} (BCE: {avg_bce_loss:.6f}, CE: {avg_ce_loss:.6f}, MSE: {avg_mse_loss:.6f})")
    
    return {'total': avg_loss, 'bce': avg_bce_loss, 'ce': avg_ce_loss, 'mse': avg_mse_loss}


def evaluate(model, val_loader, criterion_bce, criterion_ce, criterion_mse, device, 
             epoch, num_organs, lambda1=0.5, lambda2=2.0, lambda3=2.0):
    """Evaluate model on validation set (Task 2 optimized)."""
    model.eval()
    total_bce_loss = 0
    total_ce_loss = 0
    total_mse_loss = 0
    total_loss = 0
    
    all_task1_preds = []
    all_task1_labels = []
    all_task2_continuous_preds = []
    all_task2_continuous_labels = []
    all_task2_discrete_preds = []
    all_task2_discrete_labels = []
    
    pbar = tqdm(val_loader, desc=f"Epoch {epoch} [Val]")
    
    with torch.no_grad():
        for images, task1_labels, task2_continuous, task2_discrete in pbar:
            images = images.to(device)
            task1_labels = task1_labels.to(device)
            task2_continuous = task2_continuous.to(device).unsqueeze(1)
            task2_discrete = task2_discrete.to(device)
            
            # Forward pass
            task1_logits, task2_class_logits, task2_reg_pred = model(images)
            
            # Compute losses
            bce_loss = criterion_bce(task1_logits, task1_labels)
            ce_loss = criterion_ce(task2_class_logits, task2_discrete)
            mse_loss = criterion_mse(task2_reg_pred, task2_continuous)
            loss = lambda1 * bce_loss + lambda2 * ce_loss + lambda3 * mse_loss
            
            total_bce_loss += bce_loss.item()
            total_ce_loss += ce_loss.item()
            total_mse_loss += mse_loss.item()
            total_loss += loss.item()
            
            # Collect predictions
            task1_preds = (torch.sigmoid(task1_logits) > 0.5).int()
            all_task1_preds.append(task1_preds.cpu())
            all_task1_labels.append(task1_labels.cpu().int())
            
            all_task2_continuous_preds.append(task2_reg_pred.squeeze(1).cpu())
            all_task2_continuous_labels.append(task2_continuous.squeeze(1).cpu())
            
            task2_discrete_preds = torch.argmax(task2_class_logits, dim=1)
            all_task2_discrete_preds.append(task2_discrete_preds.cpu())
            all_task2_discrete_labels.append(task2_discrete.cpu())
    
    # Compute metrics
    avg_bce_loss = total_bce_loss / len(val_loader)
    avg_ce_loss = total_ce_loss / len(val_loader)
    avg_mse_loss = total_mse_loss / len(val_loader)
    avg_loss = total_loss / len(val_loader)
    
    all_task1_preds = torch.cat(all_task1_preds)
    all_task1_labels = torch.cat(all_task1_labels)
    
    all_task2_continuous_preds = torch.cat(all_task2_continuous_preds)
    all_task2_continuous_labels = torch.cat(all_task2_continuous_labels)
    all_task2_discrete_preds = torch.cat(all_task2_discrete_preds)
    all_task2_discrete_labels = torch.cat(all_task2_discrete_labels)
    
    # Task 1 metrics
    macro_f1 = MultilabelF1Score(num_labels=num_organs, average="macro")(all_task1_preds, all_task1_labels).item()
    micro_f1 = MultilabelF1Score(num_labels=num_organs, average="micro")(all_task1_preds, all_task1_labels).item()
    macro_precision = MultilabelPrecision(num_labels=num_organs, average="macro")(all_task1_preds, all_task1_labels).item()
    macro_recall = MultilabelRecall(num_labels=num_organs, average="macro")(all_task1_preds, all_task1_labels).item()
    
    # Accuracy metrics for Task 1
    exact_match_acc = (all_task1_preds == all_task1_labels).all(dim=1).float().mean().item()
    hamming_acc = (all_task1_preds == all_task1_labels).float().mean().item()
    
    # Task 2 metrics
    task2_class_acc = (all_task2_discrete_preds == all_task2_discrete_labels).float().mean().item()
    task2_mse = torch.mean((all_task2_continuous_preds - all_task2_continuous_labels) ** 2).item()
    task2_mae = torch.mean(torch.abs(all_task2_continuous_preds - all_task2_continuous_labels)).item()
    
    # ✅ CHANGED: Model selection based on Task 2 Classification Accuracy (not joint score)
    task2_class_acc_score = task2_class_acc
    
    # Log results
    logger.info(f"Epoch {epoch} Val Loss: {avg_loss:.6f} (BCE: {avg_bce_loss:.6f}, CE: {avg_ce_loss:.6f}, MSE: {avg_mse_loss:.6f})")
    logger.info(f"  Task 1 - Macro F1: {macro_f1:.4f}, Micro F1: {micro_f1:.4f}, Precision: {macro_precision:.4f}, Recall: {macro_recall:.4f}")
    logger.info(f"  Task 1 - Exact Match Acc: {exact_match_acc:.4f}, Hamming Acc: {hamming_acc:.4f}")
    logger.info(f"  Task 2 - Class Acc: {task2_class_acc:.4f}, MSE: {task2_mse:.6f}, MAE: {task2_mae:.6f}")
    logger.info(f"  ⭐ Task 2 Class Acc (PRIMARY METRIC): {task2_class_acc_score:.4f}")
    
    results = {
        'total_loss': avg_loss,
        'bce_loss': avg_bce_loss,
        'ce_loss': avg_ce_loss,
        'mse_loss': avg_mse_loss,
        'task1_macro_f1': macro_f1,
        'task1_micro_f1': micro_f1,
        'task1_macro_precision': macro_precision,
        'task1_macro_recall': macro_recall,
        'task1_exact_match_acc': exact_match_acc,
        'task1_hamming_acc': hamming_acc,
        'task2_class_acc': task2_class_acc,
        'task2_mse': task2_mse,
        'task2_mae': task2_mae,
        'task2_class_acc_score': task2_class_acc_score,  # ✅ NEW: Primary metric for model selection
    }
    
    return results


class EarlyStopping:
    """Early stopping mechanism based on Task 2 Classification Accuracy (not joint metric)."""
    def __init__(self, patience=15, verbose=True, delta=0.0):
        self.patience = patience
        self.verbose = verbose
        self.delta = delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = None
    
    def __call__(self, task2_class_acc_score, epoch):
        """
        ✅ CHANGED: Early stopping based on Task 2 Classification Accuracy (not joint score)
        """
        if self.best_score is None:
            self.best_score = task2_class_acc_score
            self.best_epoch = epoch
        elif task2_class_acc_score > self.best_score + self.delta:
            self.best_score = task2_class_acc_score
            self.best_epoch = epoch
            self.counter = 0
            if self.verbose:
                logger.info(f"✓ Task 2 Class Acc improved to {task2_class_acc_score:.4f}")
        else:
            self.counter += 1
            if self.verbose:
                logger.info(f"⚠ No improvement for {self.counter}/{self.patience} epochs")
            
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    logger.info(f"🛑 Early stopping triggered! Best epoch: {self.best_epoch}")
        
        return self.early_stop


def main(args):
    """Main training loop for joint learning (Task 2 optimized)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Data loading
    transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size))
    ])
    
    train_dataset = JointDataset(
        task1_data_dir=Path(args.task1_data_path) / "train",
        task2_data_dir=Path(args.task2_data_path) / "train",
        organ_mapping_path=args.organ_mapping_path,
        transform=transform
    )
    val_dataset = JointDataset(
        task1_data_dir=Path(args.task1_data_path) / "val",
        task2_data_dir=Path(args.task2_data_path) / "val",
        organ_mapping_path=args.organ_mapping_path,
        transform=transform
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )
    
    # Model setup
    num_organs = train_dataset.num_organs
    model = build_joint_model(pretrained_path=args.model_path, num_organs=num_organs).to(device)
    
    # Loss functions
    pos_weights = calculate_class_weights(train_dataset, clip_min=args.clip_min, clip_max=args.clip_max).to(device)
    criterion_bce = nn.BCEWithLogitsLoss(pos_weight=pos_weights)
    criterion_ce = nn.CrossEntropyLoss()
    criterion_mse = nn.MSELoss()
    
    # Optimizer
    params_to_optimize = list(model.shared_feature.parameters()) + \
                        list(model.task1_head.parameters()) + \
                        list(model.task2_class_head.parameters()) + \
                        list(model.task2_reg_head.parameters())
    optimizer = optim.AdamW(params_to_optimize, lr=args.lr, weight_decay=1e-4)
    
    # Setup learning rate scheduler (StepLR - gentle decay)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=40,  # Every 40 epochs
        gamma=0.5      # Multiply by 0.5
    )
    logger.info("✓ Learning rate scheduler enabled (StepLR: step_size=40, gamma=0.5)")
    
    # Early stopping
    early_stopping = EarlyStopping(patience=args.patience, verbose=True, delta=1e-6)
    
    logger.info("=" * 80)
    logger.info("Starting DINOv3 JOINT TRAINING (Task 2 OPTIMIZED)")
    logger.info("=" * 80)
    logger.info("JOINT LEARNING ARCHITECTURE:")
    logger.info("  • Shared backbone: DINOv3 (frozen)")
    logger.info("  • Shared feature extractor: Linear(384 → 256)")
    logger.info(f"  • Task 1 head: Linear(256 → {num_organs}) [Organ Recognition - AUXILIARY]")
    logger.info("  • Task 2 classification head: Linear(256 → 3) [Location Classification - PRIMARY ⭐]")
    logger.info("  • Task 2 regression head: Linear(256 → 1) [Location Regression - PRIMARY ⭐]")
    logger.info("=" * 80)
    logger.info(f"Max epochs: {args.epochs}")
    logger.info(f"Learning rate: {args.lr} (with StepLR scheduler: step_size=40, gamma=0.5)")
    logger.info(f"  Epoch 1-40: LR = {args.lr}")
    logger.info(f"  Epoch 41-80: LR = {args.lr * 0.5}")
    logger.info(f"  Epoch 81-120: LR = {args.lr * 0.25}")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"Early stopping patience: {args.patience} epochs")
    logger.info(f"Loss weights: λ₁={args.lambda1}, λ₂={args.lambda2} (DOUBLED), λ₃={args.lambda3} (DOUBLED)")
    logger.info(f"Gradient contribution: Task1={args.lambda1/(args.lambda1+args.lambda2+args.lambda3)*100:.1f}%, Task2={(args.lambda2+args.lambda3)/(args.lambda1+args.lambda2+args.lambda3)*100:.1f}%")
    logger.info(f"Model selection metric: Task 2 Classification Accuracy (PRIMARY) ⭐")
    logger.info(f"Early stopping metric: Task 2 Classification Accuracy (PRIMARY) ⭐")
    logger.info("=" * 80)
    
    best_task2_class_acc = 0
    
    for epoch in range(1, args.epochs + 1):
        # Train
        train_one_epoch(model, train_loader, criterion_bce, criterion_ce, criterion_mse,
                       optimizer, device, epoch, args.lambda1, args.lambda2, args.lambda3)
        
        # Evaluate
        eval_results = evaluate(model, val_loader, criterion_bce, criterion_ce, criterion_mse,
                               device, epoch, num_organs, args.lambda1, args.lambda2, args.lambda3)
        
        # ✅ CHANGED: Save best model based on Task 2 Classification Accuracy (not joint score)
        task2_class_acc_score = eval_results['task2_class_acc_score']
        
        if task2_class_acc_score > best_task2_class_acc:
            best_task2_class_acc = task2_class_acc_score
            save_path = output_dir / 'best_joint_model.pth'
            torch.save(model.state_dict(), save_path)
            logger.info(f"✓ New best model saved to {save_path}")
            logger.info(f"  Task 2 Class Acc: {task2_class_acc_score:.4f} ⭐")
            logger.info(f"  Task 2 MSE: {eval_results['task2_mse']:.6f}")
            logger.info(f"  Task 1 Macro F1: {eval_results['task1_macro_f1']:.4f}")
        
        # Step the scheduler (after validation)
        scheduler.step()
        
        # ✅ CHANGED: Early stopping based on Task 2 Classification Accuracy (not joint score)
        if early_stopping(task2_class_acc_score, epoch):
            logger.info(f"\n{'='*80}")
            logger.info(f"Early stopping triggered at epoch {epoch}")
            logger.info(f"Best model from epoch {early_stopping.best_epoch}")
            logger.info(f"Best Task 2 Class Acc: {best_task2_class_acc:.4f}")
            logger.info(f"{'='*80}\n")
            break
    
    logger.info("=" * 80)
    logger.info("✓ Joint Training (Task 2 Optimized) finished!")
    logger.info(f"Best Task 2 Class Acc: {best_task2_class_acc:.4f} ⭐")
    logger.info(f"Best model saved to: {output_dir / 'best_joint_model.pth'}")
    logger.info("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="DINOv3 Joint Training (Task 2 Optimized: Maximize Location Recognition Accuracy)"
    )
    
    # Task 1 paths
    parser.add_argument(
        '--task1_data_path',
        type=str,
        default='/vol/bitbucket/mz325/totalseg_organ_recognition_data/',
        help='Path to Task 1 (organ recognition) dataset'
    )
    parser.add_argument(
        '--organ_mapping_path',
        type=str,
        default='/vol/bitbucket/mz325/totalseg_organ_recognition_data/organ_mapping.json',
        help='Path to organ mapping JSON'
    )
    
    # Task 2 paths
    parser.add_argument(
        '--task2_data_path',
        type=str,
        default='/vol/bitbucket/mz325/totalseg_location_recognition_data/',
        help='Path to Task 2 (location recognition) dataset'
    )
    
    # Model paths
    parser.add_argument(
        '--model_path',
        type=str,
        default='/vol/bitbucket/mz325/projects/dinov3-main/dinov3_vits16_pretrain_lvd1689m-08c60483.pth',
        help='Path to pretrained DINOv3 model'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='/vol/bitbucket/mz325/projects/dinov3-main/output_joint_training_task2_optimized',
        help='Output directory for model checkpoints'
    )
    
    # Training parameters
    parser.add_argument('--img_size', type=int, default=224, help='Image size')
    parser.add_argument('--epochs', type=int, default=200, help='Maximum number of epochs')
    parser.add_argument('--batch_size', type=int, default=256, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate (initial)')
    parser.add_argument('--patience', type=int, default=15, help='Early stopping patience')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of data loading workers')
    
    # Loss weights (TASK 2 OPTIMIZED)
    parser.add_argument('--lambda1', type=float, default=0.5, help='Weight for Task 1 (BCE) loss')
    parser.add_argument('--lambda2', type=float, default=2.0, help='Weight for Task 2 classification (CE) loss - DOUBLED')
    parser.add_argument('--lambda3', type=float, default=2.0, help='Weight for Task 2 regression (MSE) loss - DOUBLED')
    
    # Class weight parameters
    parser.add_argument('--clip_min', type=float, default=1.0, help='Minimum class weight')
    parser.add_argument('--clip_max', type=float, default=100.0, help='Maximum class weight')
    
    args = parser.parse_args()
    main(args)