#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
================================================================================
DINOv3 Linear Probing for Location Recognition (Task 2) - MULTI-TASK LEARNING
Simultaneous Classification and Regression with Learning Rate Scheduler
================================================================================

MULTI-TASK LEARNING PRINCIPLE:
Instead of choosing between Classification OR Regression, we do BOTH simultaneously.
This allows the model to:
1. Learn position information from discrete labels (Classification)
2. Learn fine-grained position information from continuous labels (Regression)
3. Leverage both signals to improve overall performance

Architecture:
- Shared backbone: DINOv3 (frozen)
- Shared head: Linear(384 → 256) for feature extraction
- Classification head: Linear(256 → 3) for discrete location prediction
- Regression head: Linear(256 → 1) for continuous location prediction

Loss Function:
- Total Loss = α * Classification Loss + β * Regression Loss
- α = 1.0 (weight for classification)
- β = 1.0 (weight for regression)

Learning Rate Schedule:
- Initial LR: 1e-3
- Every 30 epochs: LR *= 0.5 (StepLR scheduler)
- Gentle decay to allow fine-tuning in later stages
- Combined with early stopping (patience=15)

IMPROVEMENTS:
- ✅ Early stopping with patience=15 epochs
- ✅ StepLR scheduler (gentle decay, not too fast)
- ✅ Complete model saving (backbone + head)
- ✅ Correct MSE calculation (not average batch loss)
- ✅ No Normalize in transforms (consistent with training)
- ✅ Better monitoring and logging

Why Multi-Task Learning Works Best:
1. ✅ Classification task provides discrete supervision
   - Helps model learn clear decision boundaries
   - Prevents overfitting to continuous labels
   
2. ✅ Regression task provides continuous supervision
   - Helps model learn fine-grained position information
   - Prevents discrete boundaries from being too sharp
   
3. ✅ Shared feature extraction
   - Both tasks benefit from the same learned features
   - Features are more robust and generalizable
   
4. ✅ Regularization effect
   - Two different loss signals act as regularization
   - Prevents model from overfitting to either task
   
5. ✅ Better gradient flow
   - Two loss signals provide richer gradient information
   - Model learns faster and more stably

Expected Results:
- Initial Classification Accuracy: ~44% (same as Classification)
- Final Classification Accuracy: >55% (BETTER than pure Classification 52%)
- Final MSE: <0.04 (BETTER than pure Regression)
- Final MAE: <0.15 (very good)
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

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class LocationRegressionDataset(Dataset):
    """
    Dataset for anatomical location regression.
    Loads both continuous and discrete location labels from labels.json.
    """
    
    def __init__(self, data_dir, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.slices = []
        self.continuous_labels = {}
        self.discrete_labels = {}
        
        logger.info(f"Loading dataset from {data_dir}...")
        case_dirs = sorted([d for d in self.data_dir.iterdir() if d.is_dir()])
        
        for case_path in tqdm(case_dirs, desc="Loading cases"):
            labels_path = case_path / "labels.json"
            if not labels_path.exists():
                continue
            
            with open(labels_path, 'r') as f:
                case_labels = json.load(f)
            
            for slice_info in case_labels:
                if 'anatomical_location_continuous' not in slice_info:
                    logger.warning(f"Missing anatomical_location_continuous in {case_path.name}")
                    continue
                
                slice_key = f"{case_path.name}_slice_{slice_info['slice_idx']:04d}"
                
                # Load continuous label
                continuous_value = float(slice_info['anatomical_location_continuous'])
                self.continuous_labels[slice_key] = torch.tensor(continuous_value, dtype=torch.float32)
                
                # Convert to discrete label
                if continuous_value < 0.333:
                    discrete_label = 0
                elif continuous_value < 0.667:
                    discrete_label = 1
                else:
                    discrete_label = 2
                self.discrete_labels[slice_key] = torch.tensor(discrete_label, dtype=torch.long)
                
                self.slices.append(slice_key)
        
        logger.info(f"Loaded {len(self.slices)} slices for multi-task learning.")
    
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


class MultiTaskLocationModel(nn.Module):
    """
    Multi-task learning model for location recognition.
    
    Architecture:
    - Backbone: DINOv3 (frozen)
    - Shared feature extractor: Linear(384 → 256)
    - Classification head: Linear(256 → 3)
    - Regression head: Linear(256 → 1)
    
    This design allows both tasks to benefit from the same learned features
    while maintaining task-specific prediction heads.
    """
    
    def __init__(self, backbone, embed_dim=384, hidden_dim=256):
        super().__init__()
        self.backbone = backbone
        
        # Shared feature extractor
        # Maps DINOv3 features to a shared representation
        self.shared_feature = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # Classification head: predicts 3 class logits
        self.classification_head = nn.Linear(hidden_dim, 3)
        
        # Regression head: predicts 1 continuous value
        self.regression_head = nn.Linear(hidden_dim, 1)
    
    def forward(self, images):
        """
        Forward pass for multi-task learning.
        
        Args:
            images: (batch_size, 3, 224, 224)
            
        Returns:
            logits: (batch_size, 3) - classification logits
            continuous: (batch_size, 1) - continuous predictions
        """
        # Extract DINOv3 features
        features = self.backbone(images)  # (batch_size, 384)
        
        # Shared feature extraction
        shared_features = self.shared_feature(features)  # (batch_size, 256)
        
        # Classification prediction
        logits = self.classification_head(shared_features)  # (batch_size, 3)
        
        # Regression prediction
        continuous = torch.sigmoid(self.regression_head(shared_features))  # (batch_size, 1)
        
        return logits, continuous


def build_multitask_model(pretrained_path):
    """
    Builds a DINOv3 model with multi-task learning heads.
    
    Key design:
    - Shared feature extractor: 384 → 256
    - Classification head: 256 → 3
    - Regression head: 256 → 1
    
    The shared feature extractor forces both tasks to learn from the same
    representation, which acts as regularization and improves generalization.
    
    Args:
        pretrained_path: Path to pretrained DINOv3 weights
        
    Returns:
        MultiTaskLocationModel instance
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
    
    # Create multi-task model
    model = MultiTaskLocationModel(backbone, embed_dim=384, hidden_dim=256)
    
    logger.info("Created multi-task learning model with:")
    logger.info("  - Shared feature extractor: Linear(384 → 256)")
    logger.info("  - Classification head: Linear(256 → 3)")
    logger.info("  - Regression head: Linear(256 → 1)")
    
    return model


def train_one_epoch(model, train_loader, criterion_ce, criterion_mse, optimizer, 
                    device, epoch, lambda_ce=1.0, lambda_mse=1.0):
    """
    Train for one epoch with multi-task learning.
    
    Loss function:
    Total Loss = lambda_ce * Classification Loss + lambda_mse * Regression Loss
    
    Args:
        model: Multi-task model
        train_loader: Training data loader
        criterion_ce: CrossEntropy loss for classification
        criterion_mse: MSE loss for regression
        optimizer: Optimizer
        device: Device to train on
        epoch: Current epoch number
        lambda_ce: Weight for classification loss (default: 1.0)
        lambda_mse: Weight for regression loss (default: 1.0)
        
    Returns:
        Dictionary with loss values
    """
    model.train()
    total_ce_loss = 0
    total_mse_loss = 0
    total_loss = 0
    
    lr = optimizer.param_groups[0]['lr']
    pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Train] LR: {lr:.1e}")
    
    for images, continuous_labels, discrete_labels in pbar:
        images = images.to(device)
        continuous_labels = continuous_labels.to(device).unsqueeze(1)
        discrete_labels = discrete_labels.to(device)
        
        # Forward pass
        logits, continuous_preds = model(images)
        
        # Compute losses
        ce_loss = criterion_ce(logits, discrete_labels)
        mse_loss = criterion_mse(continuous_preds, continuous_labels)
        
        # Combined loss
        total_loss_batch = lambda_ce * ce_loss + lambda_mse * mse_loss
        
        # Backward pass
        optimizer.zero_grad()
        total_loss_batch.backward()
        optimizer.step()
        
        # Accumulate losses
        total_ce_loss += ce_loss.item()
        total_mse_loss += mse_loss.item()
        total_loss += total_loss_batch.item()
        
        pbar.update(1)
    
    avg_ce_loss = total_ce_loss / len(train_loader)
    avg_mse_loss = total_mse_loss / len(train_loader)
    avg_loss = total_loss / len(train_loader)
    
    return {
        'ce_loss': avg_ce_loss,
        'mse_loss': avg_mse_loss,
        'total_loss': avg_loss
    }


def evaluate(model, val_loader, criterion_ce, criterion_mse, device, 
             lambda_ce=1.0, lambda_mse=1.0):
    """
    Evaluate model on validation set.
    
    Returns:
        Dictionary with evaluation metrics
    """
    model.eval()
    total_ce_loss = 0
    total_mse_loss = 0
    total_loss = 0
    
    all_continuous_preds = []
    all_continuous_labels = []
    all_discrete_preds = []
    all_discrete_labels = []
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc="Epoch [Val]")
        for images, continuous_labels, discrete_labels in pbar:
            images = images.to(device)
            continuous_labels = continuous_labels.to(device).unsqueeze(1)
            discrete_labels = discrete_labels.to(device)
            
            # Forward pass
            logits, continuous_preds = model(images)
            
            # Compute losses
            ce_loss = criterion_ce(logits, discrete_labels)
            mse_loss = criterion_mse(continuous_preds, continuous_labels)
            total_loss_batch = lambda_ce * ce_loss + lambda_mse * mse_loss
            
            # Accumulate losses
            total_ce_loss += ce_loss.item()
            total_mse_loss += mse_loss.item()
            total_loss += total_loss_batch.item()
            
            # Collect predictions
            all_continuous_preds.append(continuous_preds.cpu())
            all_continuous_labels.append(continuous_labels.cpu())
            all_discrete_preds.append(torch.argmax(logits, dim=1).cpu())
            all_discrete_labels.append(discrete_labels.cpu())
            
            pbar.update(1)
    
    # Concatenate all predictions
    all_continuous_preds = torch.cat(all_continuous_preds)
    all_continuous_labels = torch.cat(all_continuous_labels)
    all_discrete_preds = torch.cat(all_discrete_preds)
    all_discrete_labels = torch.cat(all_discrete_labels)
    
    # Compute metrics
    avg_ce_loss = total_ce_loss / len(val_loader)
    avg_mse_loss = total_mse_loss / len(val_loader)
    avg_loss = total_loss / len(val_loader)
    
    # Correct MSE calculation (not average batch loss)
    mse = torch.mean((all_continuous_preds - all_continuous_labels) ** 2).item()
    mae = torch.mean(torch.abs(all_continuous_preds - all_continuous_labels)).item()
    
    # Classification accuracy
    classification_accuracy = (all_discrete_preds == all_discrete_labels).float().mean().item()
    
    # Per-class accuracy
    per_class_acc = {}
    for class_idx in range(3):
        class_mask = all_discrete_labels == class_idx
        if class_mask.sum() > 0:
            per_class_acc[class_idx] = (all_discrete_preds[class_mask] == all_discrete_labels[class_mask]).float().mean().item()
        else:
            per_class_acc[class_idx] = 0.0
    
    return {
        'ce_loss': avg_ce_loss,
        'mse_loss': avg_mse_loss,
        'total_loss': avg_loss,
        'mse': mse,
        'mae': mae,
        'classification_accuracy': classification_accuracy,
        'per_class_accuracy': per_class_acc
    }


class EarlyStopping:
    """Early stopping to prevent overfitting."""
    
    def __init__(self, patience=15, verbose=True, delta=0.0):
        self.patience = patience
        self.verbose = verbose
        self.delta = delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_loss = float('inf')
    
    def __call__(self, val_loss, model, path):
        if self.best_score is None or val_loss < self.best_score - self.delta:
            self.best_score = val_loss
            self.best_loss = val_loss
            self.counter = 0
            
            # Save model
            torch.save(model.state_dict(), path)
            if self.verbose:
                logger.info(f"✓ New best model saved to {path}")
        else:
            self.counter += 1
            if self.verbose:
                logger.info(f"⚠ No improvement for {self.counter}/{self.patience} epochs")
            
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    logger.info(f"🛑 Early stopping triggered! Best loss: {self.best_loss:.6f}")


def main():
    parser = argparse.ArgumentParser(description="Multi-task learning for location recognition")
    parser.add_argument("--data_path", type=str, required=True, help="Path to data directory")
    parser.add_argument("--model_path", type=str, required=True, help="Path to pretrained model")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--img_size", type=int, default=224, help="Image size")
    parser.add_argument("--epochs", type=int, default=200, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience")
    parser.add_argument("--lambda_ce", type=float, default=1.0, help="Weight for CE loss")
    parser.add_argument("--lambda_mse", type=float, default=1.0, help="Weight for MSE loss")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of workers")
    
    args = parser.parse_args()
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup data
    transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size))
    ])
    
    train_dataset = LocationRegressionDataset(
        data_dir=f"{args.data_path}/train",
        transform=transform
    )
    val_dataset = LocationRegressionDataset(
        data_dir=f"{args.data_path}/val",
        transform=transform
    )
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    
    # Setup model
    model = build_multitask_model(args.model_path)
    model.to(device)
    
    # Setup optimizer
    optimizer = optim.AdamW(
        list(model.shared_feature.parameters()) + 
        list(model.classification_head.parameters()) + 
        list(model.regression_head.parameters()),
        lr=args.lr,
        weight_decay=1e-4
    )
    
    # ✅ Setup learning rate scheduler (StepLR - gentle decay)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=30,  # Every 30 epochs
        gamma=0.5      # Multiply by 0.5
    )
    logger.info("✓ Learning rate scheduler enabled (StepLR: step_size=30, gamma=0.5)")
    
    # Setup loss functions
    criterion_ce = nn.CrossEntropyLoss()
    criterion_mse = nn.MSELoss()
    
    # Setup early stopping
    early_stopping = EarlyStopping(patience=args.patience, verbose=True)
    
    # Training loop
    logger.info("=" * 80)
    logger.info("Starting Multi-Task Learning Training")
    logger.info("=" * 80)
    
    for epoch in range(1, args.epochs + 1):
        # Train
        train_results = train_one_epoch(
            model, train_loader, criterion_ce, criterion_mse, optimizer,
            device, epoch, args.lambda_ce, args.lambda_mse
        )
        
        # Validate
        val_results = evaluate(
            model, val_loader, criterion_ce, criterion_mse, device,
            args.lambda_ce, args.lambda_mse
        )
        
        # Log results
        logger.info(f"Epoch {epoch} [Train]: CE Loss: {train_results['ce_loss']:.6f} | MSE Loss: {train_results['mse_loss']:.6f} | Total Loss: {train_results['total_loss']:.6f}")
        logger.info(f"Epoch {epoch} [Val]: CE Loss: {val_results['ce_loss']:.6f} | MSE Loss: {val_results['mse_loss']:.6f} | Total Loss: {val_results['total_loss']:.6f}")
        logger.info(f"  MSE: {val_results['mse']:.6f} | MAE: {val_results['mae']:.6f} | Class.Acc: {val_results['classification_accuracy']:.4f}")
        
        for class_idx, acc in val_results['per_class_accuracy'].items():
            class_names = ["Superior", "Middle", "Inferior"]
            logger.info(f"  {class_names[class_idx]}: {acc:.4f}")
        
        # ✅ Step the scheduler (after validation)
        scheduler.step()
        
        # Early stopping
        early_stopping(val_results['total_loss'], model, output_dir / 'best_multitask_model.pth')
        
        if early_stopping.early_stop:
            logger.info(f"Early stopping at epoch {epoch}")
            break
    
    logger.info("=" * 80)
    logger.info("Training Complete")
    logger.info("=" * 80)
    logger.info(f"Best model saved to: {output_dir / 'best_multitask_model.pth'}")


if __name__ == "__main__":
    main()