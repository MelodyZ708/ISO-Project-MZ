#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
====================================================================
Final Optimized Training Script for Linear Probing (FIXED)
====================================================================
This script incorporates all our findings and best practices for a
fair comparison against the final finetuning script.

KEY FIX: Now dynamically reads the number of classes from organ_mapping.json
instead of hardcoding 104. This allows the script to work with the corrected
117-class mapping.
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
    MultilabelAveragePrecision,
    MultilabelPrecision,
    MultilabelRecall,
    MultilabelF1Score
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# --- OrganRecognitionDataset and calculate_class_weights_final are identical to the finetuning script ---
class OrganRecognitionDataset(Dataset):
    def __init__(self, data_dir, organ_mapping_path, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.slices, self.labels = [], {}
        
        # Load organ mapping
        with open(organ_mapping_path, "r") as f: 
            self.organ_mapping = json.load(f)
        
        self.num_classes = len(self.organ_mapping)
        logging.info(f"Loaded organ mapping with {self.num_classes} classes")
        
        logging.info(f"Loading dataset from {data_dir}...")
        for case_path in tqdm(self.data_dir.iterdir(), desc="Loading cases"):
            if not case_path.is_dir(): 
                continue
            labels_path = case_path / "labels.json"
            if labels_path.exists():
                with open(labels_path, "r") as f: 
                    case_labels = json.load(f)
                for slice_info in case_labels:
                    slice_key = f"{slice_info['case_id']}_slice_{slice_info['slice_idx']:04d}"
                    organ_vector = [0] * self.num_classes
                    for organ_name in slice_info.get("organs", []):
                        if organ_name in self.organ_mapping:
                            organ_idx = self.organ_mapping[organ_name] - 1
                            organ_vector[organ_idx] = 1
                    self.labels[slice_key] = torch.tensor(organ_vector, dtype=torch.float32)
                    self.slices.append(slice_key)
        logging.info(f"Loaded {len(self.slices)} slices.")
    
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
        image = np.stack([image] * 3, axis=0) if len(image.shape) == 2 else image.transpose(2, 0, 1)
        image = (image - image.min()) / (image.max() - image.min() + 1e-8)
        image = torch.from_numpy(image).float()
        if self.transform: 
            image = self.transform(image)
        return image, self.labels[slice_key]

def calculate_class_weights_final(train_dataset, clip_min=1.0, clip_max=100.0):
    """
    Calculate class weights based on actual class distribution.
    Now uses dynamic num_classes from the dataset.
    """
    num_classes = train_dataset.num_classes
    weights_path = Path(f"./class_weights_clipped_{clip_min}_{clip_max}_{num_classes}classes.pt")
    
    if weights_path.exists():
        logging.info(f"Loading existing clipped class weights from {weights_path}")
        return torch.load(weights_path)
    
    logging.info(f"Calculating clipped class weights (min={clip_min}, max={clip_max}) for {num_classes} classes...")
    pos_counts = np.zeros(num_classes)
    for _, label in tqdm(train_dataset, desc="Counting class occurrences"):
        pos_counts += label.numpy()
    
    total_samples = len(train_dataset)
    neg_counts = total_samples - pos_counts
    pos_weight = neg_counts / (pos_counts + 1e-8)
    
    logging.info(f"Original weights range: [{pos_weight.min():.4f}, {pos_weight.max():.4f}]")
    pos_weight = np.clip(pos_weight, clip_min, clip_max)
    logging.info(f"Clipped weights range:  [{pos_weight.min():.4f}, {pos_weight.max():.4f}]")
    
    pos_weight_tensor = torch.from_numpy(pos_weight).float()
    torch.save(pos_weight_tensor, weights_path)
    logging.info(f"Saved class weights to {weights_path}")
    
    return pos_weight_tensor

def build_model_for_linear_probe(pretrained_path, num_classes):
    """Build model for linear probing with dynamic number of classes."""
    logging.info(f"Loading pretrained weights from {pretrained_path}")
    model = vits.vit_small(patch_size=16)
    state_dict = torch.load(pretrained_path, map_location="cpu")
    model.load_state_dict(state_dict, strict=False)
    logging.info("Freezing backbone model parameters...")
    
    for name, param in model.named_parameters():
        if 'head' not in name: 
            param.requires_grad = False
    
    logging.info(f"Building head for {num_classes} classes")
    model.head = nn.Linear(model.embed_dim, num_classes)
    logging.info("Replaced model head. Only head parameters will be trained.")
    return model

# --- train_one_epoch and evaluate are also identical ---
def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch):
    model.train()
    total_loss = 0
    pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Train]")
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    logging.info(f"Epoch {epoch} Train Loss: {total_loss / len(train_loader):.4f}")

def evaluate(model, val_loader, criterion, device, epoch, metrics):
    model.eval()
    total_loss = 0
    all_outputs, all_labels = [], []
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc=f"Epoch {epoch} [Val]"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            all_outputs.append(outputs.cpu())
            all_labels.append(labels.cpu())
    
    avg_loss = total_loss / len(val_loader)
    all_outputs = torch.cat(all_outputs)
    all_labels = torch.cat(all_labels).int()
    all_preds = (torch.sigmoid(all_outputs) > 0.5).int()
    
    results = {
        name: metric(all_preds, all_labels).item() if "mAP" not in name else metric(all_outputs, all_labels).item() 
        for name, metric in metrics.items()
    }
    
    log_str = f"Epoch {epoch} Val Loss: {avg_loss:.4f}"
    for name, value in results.items(): 
        log_str += f" | {name}: {value:.4f}"
    logging.info(log_str)
    
    return avg_loss, results

class EarlyStopping:
    def __init__(self, patience=5, verbose=True):
        self.patience, self.verbose = patience, verbose
        self.counter, self.best_score, self.early_stop = 0, None, False
    
    def __call__(self, val_metric, model, path):
        if self.best_score is None or val_metric > self.best_score:
            self.best_score = val_metric
            self.counter = 0
            if self.verbose: 
                logging.info(f"Validation metric improved to {val_metric:.4f}. Saving model to {path}")
            # For linear probe, we only save the head
            torch.save(model.head.state_dict(), path)
        else:
            self.counter += 1
            if self.verbose: 
                logging.info(f"Validation metric did not improve. Counter: {self.counter}/{self.patience}")
            if self.counter >= self.patience: 
                self.early_stop = True

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load organ mapping to get the correct number of classes
    organ_mapping_path = Path(args.organ_mapping_path)
    with open(organ_mapping_path, "r") as f:
        organ_mapping = json.load(f)
    num_classes = len(organ_mapping)
    
    logging.info(f"Organ mapping has {num_classes} classes")
    logging.info(f"Output directory: {args.output_dir}")
    
    transform = transforms.Compose([transforms.Resize((args.img_size, args.img_size))])
    
    # Create datasets with organ_mapping_path
    train_dataset = OrganRecognitionDataset(
        data_dir=Path(args.data_path) / "train", 
        organ_mapping_path=organ_mapping_path,
        transform=transform
    )
    val_dataset = OrganRecognitionDataset(
        data_dir=Path(args.data_path) / "val", 
        organ_mapping_path=organ_mapping_path,
        transform=transform
    )
    
    # Use a larger batch size for linear probing as it's less memory intensive
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    
    pos_weights = calculate_class_weights_final(train_dataset, clip_min=args.clip_min, clip_max=args.clip_max).to(device)
    
    model = build_model_for_linear_probe(pretrained_path=args.model_path, num_classes=num_classes).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)
    
    # Optimizer only acts on the head's parameters
    optimizer = optim.AdamW(model.head.parameters(), lr=args.lr, weight_decay=1e-4)
    
    metrics = {
        "F1 (Macro)": MultilabelF1Score(num_labels=num_classes, average="macro"),
        "Precision (Macro)": MultilabelPrecision(num_labels=num_classes, average="macro"),
        "Recall (Macro)": MultilabelRecall(num_labels=num_classes, average="macro"),
        "F1 (Micro)": MultilabelF1Score(num_labels=num_classes, average="micro"),
        "Precision (Micro)": MultilabelPrecision(num_labels=num_classes, average="micro"),
        "Recall (Micro)": MultilabelRecall(num_labels=num_classes, average="micro"),
    }
    
    early_stopping = EarlyStopping(patience=args.early_stop_patience, verbose=True)
    save_path = os.path.join(args.output_dir, 'best_head_by_macro_f1.pth')
    
    logging.info("=" * 80)
    logging.info("Starting FINAL Linear Probe run with clipped weights...")
    logging.info(f"Number of classes: {num_classes}")
    logging.info(f"Key metric for saving model: F1 (Macro)")
    logging.info(f"Epochs: {args.epochs}, LR: {args.lr}, Batch: {args.batch_size}, Patience: {args.early_stop_patience}")
    logging.info("=" * 80)
    
    for epoch in range(1, args.epochs + 1):
        train_one_epoch(model, train_loader, criterion, optimizer, device, epoch)
        _, eval_results = evaluate(model, val_loader, criterion, device, epoch, metrics)
        early_stopping(eval_results["F1 (Macro)"], model, save_path)
        if early_stopping.early_stop:
            logging.info(f"Early stopping triggered at epoch {epoch}")
            break
    
    logging.info("=" * 80)
    logging.info("Training finished!")
    logging.info(f"Best head saved to: {save_path}")
    logging.info("=" * 80)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Final DINOv3 Organ Recognition Linear Probe (FIXED)")
    parser.add_argument('--data_path', type=str, default='/vol/bitbucket/mz325/totalseg_organ_recognition_data/')
    parser.add_argument('--organ_mapping_path', type=str, default='/vol/bitbucket/mz325/totalseg_organ_recognition_data/organ_mapping.json')
    parser.add_argument('--model_path', type=str, default='/vol/bitbucket/mz325/projects/dinov3-main/dinov3_vits16_pretrain_lvd1689m-08c60483.pth')
    parser.add_argument('--output_dir', type=str, default='./output_linear_probe_final')
    parser.add_argument('--img_size', type=int, default=224)
    parser.add_argument('--epochs', type=int, default=90)  # Longer training for linear probe
    parser.add_argument('--batch_size', type=int, default=256)  # Larger batch size
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--early_stop_patience', type=int, default=15)  # More patience
    parser.add_argument('--clip_min', type=float, default=1.0)
    parser.add_argument('--clip_max', type=float, default=100.0)
    args = parser.parse_args()
    main(args)



