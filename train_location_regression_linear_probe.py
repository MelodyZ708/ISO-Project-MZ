#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
================================================================================
DINOv3 Linear Probing for Location Recognition (Task 2) - REGRESSION VERSION
================================================================================

This script performs linear probing on a DINOv3 model for anatomical location
recognition using REGRESSION instead of classification.

Key Changes from Classification Version:
- Uses continuous anatomical_location_continuous labels (0.0-1.0)
- Regression head outputs 1 continuous value instead of 3 class logits
- Loss function: MSELoss instead of CrossEntropyLoss
- Evaluation: Both regression metrics (MSE, MAE) and classification accuracy
- Classification accuracy is computed by converting continuous predictions to
  discrete categories (0.333, 0.667 boundaries)

Strategy:
- Directly optimize MSE for continuous location prediction
- Simultaneously monitor classification accuracy (as a derived metric)
- As MSE decreases, classification accuracy should also improve
- This is simpler and more direct than the classification approach

Expected Results:
- MSE < 0.02 (very good)
- Classification Accuracy ≥ 90%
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
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

import dinov3.models.vision_transformer as vits

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class LocationRegressionDataset(Dataset):
    """
    Dataset for anatomical location regression.
    Loads continuous location labels (0.0-1.0) from labels.json.
    """
    
    def __init__(self, data_dir, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.slices = []
        self.continuous_labels = {}
        self.discrete_labels = {}  # For classification evaluation
        
        logger.info(f"Loading dataset from {data_dir}...")
        case_dirs = sorted([d for d in self.data_dir.iterdir() if d.is_dir()])
        
        for case_path in tqdm(case_dirs, desc="Loading cases"):
            labels_path = case_path / "labels.json"
            if not labels_path.exists():
                continue
            
            with open(labels_path, 'r') as f:
                case_labels = json.load(f)
            
            for slice_info in case_labels:
                # Check if continuous label exists
                if 'anatomical_location_continuous' not in slice_info:
                    logger.warning(f"Missing anatomical_location_continuous in {case_path.name}")
                    continue
                
                slice_key = f"{case_path.name}_slice_{slice_info['slice_idx']:04d}"
                
                # Load continuous label (regression target)
                continuous_value = float(slice_info['anatomical_location_continuous'])
                self.continuous_labels[slice_key] = torch.tensor(continuous_value, dtype=torch.float32)
                
                # Also store discrete label for classification evaluation
                # Convert continuous to discrete category
                if continuous_value < 0.333:
                    discrete_label = 0  # superior
                elif continuous_value < 0.667:
                    discrete_label = 1  # middle
                else:
                    discrete_label = 2  # inferior
                self.discrete_labels[slice_key] = torch.tensor(discrete_label, dtype=torch.long)
                
                self.slices.append(slice_key)
        
        logger.info(f"Loaded {len(self.slices)} slices for location regression.")
    
    def __len__(self):
        return len(self.slices)
    
    def __getitem__(self, idx):
        slice_key = self.slices[idx]
        case_id, _, slice_idx_str = slice_key.rpartition('_slice_')
        slice_idx = int(slice_idx_str)
        case_path = self.data_dir / case_id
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
        
        return image, self.continuous_labels[slice_key], self.discrete_labels[slice_key]


def build_regression_model(pretrained_path):
    """
    Builds a DINOv3 model with a regression head.
    
    Args:
        pretrained_path: Path to pretrained DINOv3 weights
        
    Returns:
        Model with frozen backbone and trainable regression head
    """
    logger.info(f"Loading pretrained weights from {pretrained_path}")
    model = vits.vit_small(patch_size=16)
    state_dict = torch.load(pretrained_path, map_location="cpu")
    model.load_state_dict(state_dict, strict=False)
    
    logger.info("Freezing backbone model parameters...")
    for name, param in model.named_parameters():
        if 'head' not in name:
            param.requires_grad = False
    
    # Replace head with regression head
    # Output: 1 continuous value (0.0-1.0)
    model.head = nn.Sequential(
        nn.Linear(model.embed_dim, 64),
        nn.ReLU(),
        nn.Linear(64, 1),
        nn.Sigmoid()  # Constrain output to [0, 1]
    )
    
    logger.info("Replaced model head with regression head (output: 1 continuous value)")
    return model


def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """
    Train for one epoch.
    
    Args:
        model: Model to train
        train_loader: Training data loader
        criterion: Loss function (MSELoss)
        optimizer: Optimizer
        device: Device to train on
        epoch: Current epoch number
        
    Returns:
        Average training loss
    """
    model.train()
    total_loss = 0
    lr = optimizer.param_groups[0]['lr']
    pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Train] LR: {lr:.1e}")
    
    for images, continuous_labels, _ in pbar:
        images = images.to(device)
        continuous_labels = continuous_labels.to(device).unsqueeze(1)  # (batch_size, 1)
        
        # Forward pass
        outputs = model(images)  # (batch_size, 1)
        loss = criterion(outputs, continuous_labels)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': loss.item()})
    
    avg_loss = total_loss / len(train_loader)
    logger.info(f"Epoch {epoch} Train Loss (MSE): {avg_loss:.6f}")
    return avg_loss


def evaluate(model, val_loader, criterion, device, epoch):
    """
    Evaluate on validation set.
    
    Computes:
    - Regression metrics: MSE, MAE
    - Classification metrics: Accuracy (by converting continuous to discrete)
    
    Args:
        model: Model to evaluate
        val_loader: Validation data loader
        criterion: Loss function (MSELoss)
        device: Device to evaluate on
        epoch: Current epoch number
        
    Returns:
        Dictionary with evaluation metrics
    """
    model.eval()
    total_loss = 0
    all_continuous_preds = []
    all_continuous_labels = []
    all_discrete_preds = []
    all_discrete_labels = []
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc=f"Epoch {epoch} [Val]")
        for images, continuous_labels, discrete_labels in pbar:
            images = images.to(device)
            continuous_labels = continuous_labels.to(device).unsqueeze(1)
            discrete_labels = discrete_labels.to(device)
            
            # Forward pass
            outputs = model(images)  # (batch_size, 1)
            loss = criterion(outputs, continuous_labels)
            
            total_loss += loss.item()
            
            # Collect predictions
            all_continuous_preds.append(outputs.squeeze(1).cpu())
            all_continuous_labels.append(continuous_labels.squeeze(1).cpu())
            all_discrete_labels.append(discrete_labels.cpu())
    
    # Compute regression metrics
    all_continuous_preds = torch.cat(all_continuous_preds)
    all_continuous_labels = torch.cat(all_continuous_labels)
    
    avg_mse = total_loss / len(val_loader)
    mae = torch.mean(torch.abs(all_continuous_preds - all_continuous_labels)).item()
    
    # Compute classification metrics
    # Convert continuous predictions to discrete categories
    all_discrete_preds_from_continuous = torch.zeros_like(all_continuous_preds, dtype=torch.long)
    all_discrete_preds_from_continuous[all_continuous_preds < 0.333] = 0
    all_discrete_preds_from_continuous[(all_continuous_preds >= 0.333) & (all_continuous_preds < 0.667)] = 1
    all_discrete_preds_from_continuous[all_continuous_preds >= 0.667] = 2
    
    all_discrete_labels = torch.cat(all_discrete_labels)
    
    classification_accuracy = (all_discrete_preds_from_continuous == all_discrete_labels).float().mean().item()
    
    # Compute per-class accuracy
    per_class_accuracy = {}
    for class_idx in range(3):
        class_mask = all_discrete_labels == class_idx
        if class_mask.sum() > 0:
            class_acc = (all_discrete_preds_from_continuous[class_mask] == class_idx).float().mean().item()
            class_names = {0: "superior", 1: "middle", 2: "inferior"}
            per_class_accuracy[class_names[class_idx]] = class_acc
    
    # Compute relative error
    relative_error = (torch.abs(all_continuous_preds - all_continuous_labels) / 
                     (torch.abs(all_continuous_labels) + 1e-8)).mean().item()
    
    # Log results
    log_str = f"Epoch {epoch} Val MSE: {avg_mse:.6f} | MAE: {mae:.6f} | Rel.Error: {relative_error:.4f} | Class.Acc: {classification_accuracy:.4f}"
    logger.info(log_str)
    
    # Log per-class accuracy
    for class_name, acc in per_class_accuracy.items():
        logger.info(f"  {class_name.capitalize()}: {acc:.4f}")
    
    results = {
        'mse': avg_mse,
        'mae': mae,
        'relative_error': relative_error,
        'classification_accuracy': classification_accuracy,
        'per_class_accuracy': per_class_accuracy
    }
    
    return results


def main(args):
    """
    Main training loop.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Data loading
    transform = transforms.Compose([transforms.Resize((args.img_size, args.img_size))])
    
    train_dataset = LocationRegressionDataset(
        data_dir=Path(args.data_path) / "train",
        transform=transform
    )
    val_dataset = LocationRegressionDataset(
        data_dir=Path(args.data_path) / "val",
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
    model = build_regression_model(pretrained_path=args.model_path).to(device)
    
    # Loss function: MSE for regression
    criterion = nn.MSELoss()
    
    # Optimizer: only optimize the head
    optimizer = optim.AdamW(model.head.parameters(), lr=args.lr, weight_decay=1e-4)
    
    # Learning rate scheduler
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.eta_min)
    
    logger.info("=" * 80)
    logger.info("Starting DINOv3 LINEAR PROBE (REGRESSION VERSION) for Location Recognition...")
    logger.info(f"Max epochs: {args.epochs}")
    logger.info(f"Initial LR: {args.lr}")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"Loss function: MSELoss")
    logger.info(f"Evaluation: Both regression (MSE, MAE) and classification accuracy")
    logger.info("=" * 80)
    
    best_mse = float('inf')
    best_classification_accuracy = 0
    
    for epoch in range(1, args.epochs + 1):
        # Train
        train_one_epoch(model, train_loader, criterion, optimizer, device, epoch)
        
        # Evaluate
        eval_results = evaluate(model, val_loader, criterion, device, epoch)
        
        # Update learning rate
        scheduler.step()
        
        # Save best model based on MSE
        current_mse = eval_results['mse']
        current_classification_accuracy = eval_results['classification_accuracy']
        
        if current_mse < best_mse:
            best_mse = current_mse
            best_classification_accuracy = current_classification_accuracy
            save_path = output_dir / 'best_regression_location_model.pth'
            torch.save(model.head.state_dict(), save_path)
            logger.info(f"✓ New best model saved to {save_path}")
            logger.info(f"  Best MSE: {best_mse:.6f}")
            logger.info(f"  Classification Accuracy: {best_classification_accuracy:.4f}")
    
    logger.info("=" * 80)
    logger.info("✓ Regression training for location recognition finished!")
    logger.info(f"Best MSE: {best_mse:.6f}")
    logger.info(f"Best Classification Accuracy: {best_classification_accuracy:.4f}")
    logger.info("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="DINOv3 Linear Probing (REGRESSION VERSION) for Anatomical Location Recognition"
    )
    
    parser.add_argument(
        '--data_path',
        type=str,
        default='/vol/bitbucket/mz325/totalseg_location_recognition_data/',
        help='Path to the location recognition dataset'
    )
    parser.add_argument(
        '--model_path',
        type=str,
        default='/vol/bitbucket/mz325/projects/dinov3-main/dinov3_vits16_pretrain_lvd1689m-08c60483.pth',
        help='Path to pretrained DINOv3 model'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='/vol/bitbucket/mz325/projects/dinov3-main/output_location_regression_linear_probe',
        help='Output directory for model checkpoints'
    )
    
    parser.add_argument(
        '--img_size',
        type=int,
        default=224,
        help='Image size for model input'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=50,
        help='Number of training epochs (default: 50 for regression)'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=32,
        help='Batch size for training'
    )
    parser.add_argument(
        '--lr',
        type=float,
        default=1e-4,
        help='Initial learning rate (default: 1e-4 for regression)'
    )
    parser.add_argument(
        '--eta_min',
        type=float,
        default=1e-6,
        help='Minimum learning rate for cosine annealing'
    )
    parser.add_argument(
        '--num_workers',
        type=int,
        default=4,
        help='Number of data loading workers'
    )
    
    args = parser.parse_args()
    main(args)