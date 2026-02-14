#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
================================================================================
DINOv3 Linear Probing for Location Recognition (Task 2) - SOLUTION B
Classification Logits for Regression
================================================================================

SOLUTION B PRINCIPLE:
Instead of trying to directly output a continuous value (which loses information),
we use the Classification head (3 logits) to learn the position information,
then convert the softmax probabilities to continuous values.

Key Insight:
- Classification head: 384 → 3 (fully utilizes position information)
- Softmax: Converts logits to probabilities [p_superior, p_middle, p_inferior]
- Continuous conversion: Maps probabilities to continuous value [0, 1]
  * Superior (p_superior high) → output close to 0
  * Middle (p_middle high) → output close to 0.5
  * Inferior (p_inferior high) → output close to 1

Why This Works:
1. ✅ Uses 3-dimensional feature space (same as Classification)
2. ✅ Position information is NOT compressed or lost
3. ✅ Can output continuous values via probability mapping
4. ✅ Combines advantages of both Classification and Regression
5. ✅ Should achieve >50% classification accuracy (like Classification)

IMPROVEMENTS:
- ✅ Early stopping with patience=15 epochs
- ✅ Fixed learning rate (no decay)
- ✅ Complete model saving (backbone + head)
- ✅ Better monitoring and logging

Expected Results:
- Initial Classification Accuracy: ~44% (same as Classification baseline)
- Final Classification Accuracy: >50%
- Final MSE: <0.05
- Continuous predictions are smooth and interpretable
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


def build_classification_regression_model(pretrained_path):
    """
    Builds a DINOv3 model with a CLASSIFICATION head (not regression).
    
    SOLUTION B PRINCIPLE:
    - Use Classification head (384 → 3) to learn position information
    - Convert softmax probabilities to continuous values
    - This fully utilizes the 3D feature space without information loss
    
    Args:
        pretrained_path: Path to pretrained DINOv3 weights
        
    Returns:
        Model with frozen backbone and trainable classification head
    """
    logger.info(f"Loading pretrained weights from {pretrained_path}")
    model = vits.vit_small(patch_size=16)
    state_dict = torch.load(pretrained_path, map_location="cpu")
    model.load_state_dict(state_dict, strict=False)
    
    logger.info("Freezing backbone model parameters...")
    for name, param in model.named_parameters():
        if 'head' not in name:
            param.requires_grad = False
    
    # SOLUTION B: Use Classification head (3 outputs)
    # This is the KEY DIFFERENCE from the failed Regression approach
    # 384 → 3 (fully utilizes feature space)
    # NOT 384 → 64 → 1 (which loses information)
    model.head = nn.Linear(model.embed_dim, 3)
    
    logger.info("Replaced model head with classification head (output: 3 class logits)")
    logger.info("These logits will be converted to continuous values via softmax probabilities")
    return model


def convert_logits_to_continuous(logits):
    """
    SOLUTION B: Convert classification logits to continuous values.
    
    Principle:
    - logits: (batch_size, 3) - raw outputs from classification head
    - probs: (batch_size, 3) - softmax probabilities
    - continuous: (batch_size, 1) - weighted average of class values
    
    Mapping:
    - Superior (class 0) → value 0.0
    - Middle (class 1) → value 0.5
    - Inferior (class 2) → value 1.0
    
    Continuous output = p_superior * 0.0 + p_middle * 0.5 + p_inferior * 1.0
                      = p_middle * 0.5 + p_inferior * 1.0
    
    Why this works:
    - Smooth interpolation between class boundaries
    - Reflects the continuous nature of anatomical location
    - Preserves the position information learned by the classification head
    
    Args:
        logits: (batch_size, 3) classification logits
        
    Returns:
        continuous: (batch_size, 1) continuous predictions in [0, 1]
    """
    # Convert logits to probabilities
    probs = torch.softmax(logits, dim=1)  # (batch_size, 3)
    
    # Define class values
    # Superior = 0.0, Middle = 0.5, Inferior = 1.0
    class_values = torch.tensor([0.0, 0.5, 1.0], device=logits.device, dtype=torch.float32)
    
    # Compute weighted average
    continuous = torch.sum(probs * class_values.unsqueeze(0), dim=1, keepdim=True)  # (batch_size, 1)
    
    return continuous, probs


def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """
    Train for one epoch.
    
    Training process:
    1. Forward pass: images → features → logits (3 outputs)
    2. Convert logits to continuous values via softmax
    3. Compute MSE loss between continuous predictions and targets
    4. Backward pass and optimization
    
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
        
        # Forward pass: get classification logits
        logits = model(images)  # (batch_size, 3)
        
        # Convert logits to continuous values
        continuous_preds, _ = convert_logits_to_continuous(logits)  # (batch_size, 1)
        
        # Compute loss
        loss = criterion(continuous_preds, continuous_labels)
        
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
    all_discrete_labels = []
    all_logits = []
    
    pbar = tqdm(val_loader, desc=f"Epoch {epoch} [Val]")
    
    with torch.no_grad():
        for images, continuous_labels, discrete_labels in pbar:
            images = images.to(device)
            continuous_labels = continuous_labels.to(device).unsqueeze(1)  # (batch_size, 1)
            
            # Forward pass: get classification logits
            logits = model(images)  # (batch_size, 3)
            
            # Convert logits to continuous values
            continuous_preds, probs = convert_logits_to_continuous(logits)  # (batch_size, 1)
            
            # Compute loss
            loss = criterion(continuous_preds, continuous_labels)
            
            total_loss += loss.item()
            
            # Collect predictions
            all_continuous_preds.append(continuous_preds.squeeze(1).cpu())
            all_continuous_labels.append(continuous_labels.squeeze(1).cpu())
            all_discrete_labels.append(discrete_labels.cpu())
            all_logits.append(logits.cpu())
    
    # Compute regression metrics
    all_continuous_preds = torch.cat(all_continuous_preds)
    all_continuous_labels = torch.cat(all_continuous_labels)
    
    avg_mse = torch.mean((all_continuous_preds - all_continuous_labels) ** 2).item()
    mae = torch.mean(torch.abs(all_continuous_preds - all_continuous_labels)).item()
    
    # Compute classification metrics from logits
    all_logits = torch.cat(all_logits)
    all_discrete_preds_from_logits = torch.argmax(all_logits, dim=1)  # Take argmax of logits
    all_discrete_labels = torch.cat(all_discrete_labels)
    
    classification_accuracy = (all_discrete_preds_from_logits == all_discrete_labels).float().mean().item()
    
    # Compute per-class accuracy
    per_class_accuracy = {}
    for class_idx in range(3):
        class_mask = all_discrete_labels == class_idx
        if class_mask.sum() > 0:
            class_acc = (all_discrete_preds_from_logits[class_mask] == class_idx).float().mean().item()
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


class EarlyStopping:
    """
    Early stopping mechanism to prevent overfitting.
    
    Args:
        patience: Number of epochs with no improvement after which training will be stopped
        verbose: If True, prints messages when early stopping is triggered
        delta: Minimum change in the monitored metric to qualify as an improvement
    """
    def __init__(self, patience=15, verbose=True, delta=0.0):
        self.patience = patience
        self.verbose = verbose
        self.delta = delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = None
    
    def __call__(self, val_loss, epoch):
        """
        Check if training should stop.
        
        Args:
            val_loss: Current validation loss
            epoch: Current epoch number
            
        Returns:
            True if training should stop, False otherwise
        """
        if self.best_score is None:
            self.best_score = val_loss
            self.best_epoch = epoch
        elif val_loss < self.best_score - self.delta:
            # Improvement found
            self.best_score = val_loss
            self.best_epoch = epoch
            self.counter = 0
            if self.verbose:
                logger.info(f"✓ Validation loss improved to {val_loss:.6f}")
        else:
            # No improvement
            self.counter += 1
            if self.verbose:
                logger.info(f"⚠ No improvement for {self.counter}/{self.patience} epochs")
            
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    logger.info(f"🛑 Early stopping triggered! Best epoch: {self.best_epoch}")
        
        return self.early_stop


def main(args):
    """
    Main training loop with Solution B approach and early stopping.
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
    model = build_classification_regression_model(pretrained_path=args.model_path).to(device)
    
    # Loss function: MSE for regression
    criterion = nn.MSELoss()
    
    # Optimizer: only optimize the head
    optimizer = optim.AdamW(model.head.parameters(), lr=args.lr, weight_decay=1e-4)
    
    # ✅ NO learning rate scheduler (fixed learning rate)
    
    # ✅ Early stopping with patience=15
    early_stopping = EarlyStopping(patience=args.patience, verbose=True, delta=1e-6)
    
    logger.info("=" * 80)
    logger.info("Starting DINOv3 LINEAR PROBE (SOLUTION B) for Location Recognition...")
    logger.info("=" * 80)
    logger.info("SOLUTION B: Classification Logits for Regression")
    logger.info("  • Head architecture: Linear(384, 3) - Classification head")
    logger.info("  • Conversion: Softmax probabilities → continuous values")
    logger.info("  • Mapping: Superior(0.0) → Middle(0.5) → Inferior(1.0)")
    logger.info("  • Loss: MSE between converted predictions and targets")
    logger.info("=" * 80)
    logger.info(f"Max epochs: {args.epochs}")
    logger.info(f"Learning rate: {args.lr} (fixed, no decay)")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"Early stopping patience: {args.patience} epochs")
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
        
        # ✅ NO scheduler.step() (fixed learning rate)
        
        # Save best model based on MSE
        current_mse = eval_results['mse']
        current_classification_accuracy = eval_results['classification_accuracy']
        
        if current_mse < best_mse:
            best_mse = current_mse
            best_classification_accuracy = current_classification_accuracy
            save_path = output_dir / 'best_regression_location_model.pth'
            # ✅ Save complete model (backbone + head)
            torch.save(model.state_dict(), save_path)
            logger.info(f"✓ New best model saved to {save_path}")
            logger.info(f"  Best MSE: {best_mse:.6f}")
            logger.info(f"  Classification Accuracy: {best_classification_accuracy:.4f}")
        
        # ✅ Early stopping check
        if early_stopping(current_mse, epoch):
            logger.info(f"\n{'='*80}")
            logger.info(f"Early stopping triggered at epoch {epoch}")
            logger.info(f"Best model from epoch {early_stopping.best_epoch}")
            logger.info(f"{'='*80}\n")
            break
    
    logger.info("=" * 80)
    logger.info("✓ Training finished!")
    logger.info(f"Best MSE: {best_mse:.6f}")
    logger.info(f"Best Classification Accuracy: {best_classification_accuracy:.4f}")
    logger.info("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="DINOv3 Linear Probing (SOLUTION B) for Anatomical Location Recognition"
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
        default='/vol/bitbucket/mz325/projects/dinov3-main/output_location_regression_linear_probe_optimized',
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
        default=200,
        help='Maximum number of training epochs'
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
        default=1e-3,
        help='Learning rate (fixed, no decay)'
    )
    parser.add_argument(
        '--patience',
        type=int,
        default=15,
        help='Early stopping patience (number of epochs with no improvement)'
    )
    parser.add_argument(
        '--num_workers',
        type=int,
        default=4,
        help='Number of data loading workers'
    )
    
    args = parser.parse_args()
    main(args)