#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
=========================================================================
DINOv3 Linear Probing for Location Recognition (Task 2) - V2 (Optimized)
=========================================================================

This script performs linear probing on a DINOv3 model for the anatomical
location recognition task.

V2 Changes:
- Implements Cosine Annealing Learning Rate Scheduler.
- Increases default epochs to 90 for a full, stable training cycle.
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
# *** NEW: Import the scheduler ***
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

import dinov3.models.vision_transformer as vits
from torchmetrics import Accuracy, Precision, Recall, F1Score

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# --- Dataset and Model Build functions are mostly unchanged ---
class LocationRecognitionDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.slices, self.labels = [], {}
        logging.info(f"Loading dataset from {data_dir}...")
        case_dirs = [d for d in self.data_dir.iterdir() if d.is_dir()]
        for case_path in tqdm(case_dirs, desc="Loading cases"):
            labels_path = case_path / "labels.json"
            if not labels_path.exists(): continue
            with open(labels_path, 'r') as f: case_labels = json.load(f)
            for slice_info in case_labels:
                if 'anatomical_location' not in slice_info: continue
                slice_key = f"{case_path.name}_slice_{slice_info['slice_idx']:04d}"
                location_one_hot = slice_info['anatomical_location']
                location_index = torch.tensor(np.argmax(location_one_hot), dtype=torch.long)
                self.labels[slice_key] = location_index
                self.slices.append(slice_key)
        logging.info(f"Loaded {len(self.slices)} slices for location recognition.")
    def __len__(self): return len(self.slices)
    def __getitem__(self, idx):
        slice_key = self.slices[idx]
        case_id, _, slice_idx_str = slice_key.rpartition('_slice_')
        slice_idx = int(slice_idx_str)
        case_path = self.data_dir / case_id
        npz_path = case_path / f"slice_{slice_idx:04d}.npz"
        data = np.load(npz_path); image = data["image"]
        if len(image.shape) == 2: image = np.stack([image] * 3, axis=0)
        else: image = image.transpose(2, 0, 1)
        image = (image - image.min()) / (image.max() - image.min() + 1e-8)
        image = torch.from_numpy(image).float()
        if self.transform: image = self.transform(image)
        return image, self.labels[slice_key]

def build_model_for_linear_probe(pretrained_path, num_classes=3):
    logging.info(f"Loading pretrained weights from {pretrained_path}")
    model = vits.vit_small(patch_size=16)
    state_dict = torch.load(pretrained_path, map_location="cpu")
    model.load_state_dict(state_dict, strict=False)
    logging.info("Freezing backbone model parameters...")
    for name, param in model.named_parameters():
        if 'head' not in name:
            param.requires_grad = False
    model.head = nn.Linear(model.embed_dim, num_classes)
    logging.info(f"Replaced model head with a new linear layer for {num_classes} classes.")
    return model

# --- Train and Evaluate functions are also unchanged ---
def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch):
    model.train()
    total_loss = 0
    lr = optimizer.param_groups[0]['lr'] # Get current learning rate
    pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Train] LR: {lr:.1e}")
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        pbar.set_postfix({'loss': loss.item()})
    avg_loss = total_loss / len(train_loader)
    logging.info(f"Epoch {epoch} Train Loss: {avg_loss:.4f}")
    return avg_loss

def evaluate(model, val_loader, criterion, device, epoch, metrics):
    model.eval()
    total_loss = 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        pbar = tqdm(val_loader, desc=f"Epoch {epoch} [Val]")
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
    avg_loss = total_loss / len(val_loader)
    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)
    results = {}
    for name, metric in metrics.items():
        metric = metric.to(all_preds.device)
        results[name] = metric(all_preds, all_labels).item()
    log_str = f"Epoch {epoch} Val Loss: {avg_loss:.4f}"
    for name, value in results.items(): log_str += f" | {name}: {value:.4f}"
    logging.info(log_str)
    return avg_loss, results


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    transform = transforms.Compose([transforms.Resize((args.img_size, args.img_size))])
    
    train_dataset = LocationRecognitionDataset(data_dir=Path(args.data_path) / "train", transform=transform)
    val_dataset = LocationRecognitionDataset(data_dir=Path(args.data_path) / "val", transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    
    model = build_model_for_linear_probe(pretrained_path=args.model_path, num_classes=args.num_classes).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.head.parameters(), lr=args.lr, weight_decay=1e-4)
    
    # *** NEW: Initialize the Cosine Annealing Scheduler ***
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0)
    
    task = "multiclass"
    metrics = {
        "Accuracy": Accuracy(task=task, num_classes=args.num_classes),
        "Precision": Precision(task=task, num_classes=args.num_classes, average="macro"),
        "Recall": Recall(task=task, num_classes=args.num_classes, average="macro"),
        "F1": F1Score(task=task, num_classes=args.num_classes, average="macro"),
    }
    
    logging.info("=" * 80)
    logging.info("Starting DINOv3 LINEAR PROBE (V2 - Optimized) for Location Recognition...")
    logging.info(f"Max epochs: {args.epochs}, Initial LR: {args.lr}, Batch size: {args.batch_size}")
    logging.info("Using Cosine Annealing LR Scheduler.")
    logging.info("=" * 80)
    
    best_accuracy = 0
    for epoch in range(1, args.epochs + 1):
        train_one_epoch(model, train_loader, criterion, optimizer, device, epoch)
        _, eval_results = evaluate(model, val_loader, criterion, device, epoch, metrics)
        
        # *** NEW: Update the learning rate after each epoch ***
        scheduler.step()
        
        current_accuracy = eval_results["Accuracy"]
        
        if current_accuracy > best_accuracy:
            best_accuracy = current_accuracy
            save_path = output_dir / 'best_linear_probe_location_model_v2.pth'
            torch.save(model.head.state_dict(), save_path)
            logging.info(f"✓ New best model head saved to {save_path} with Accuracy: {best_accuracy:.4f}")
    
    logging.info("Optimized linear probing for location recognition finished!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DINOv3 Linear Probing (V2) for Anatomical Location Recognition")
    
    parser.add_argument('--data_path', type=str, default='/vol/bitbucket/mz325/totalseg_location_recognition_data/')
    parser.add_argument('--model_path', type=str, default='/vol/bitbucket/mz325/projects/dinov3-main/dinov3_vits16_pretrain_lvd1689m-08c60483.pth')
    
    # *** NEW: Changed output directory to avoid overwriting old results ***
    parser.add_argument('--output_dir', type=str, default='/vol/bitbucket/mz325/projects/dinov3-main/output_location_linear_probe_v2')
    
    parser.add_argument('--num_classes', type=int, default=3)
    parser.add_argument('--img_size', type=int, default=224)
    
    # *** NEW: Updated default epochs ***
    parser.add_argument('--epochs', type=int, default=90)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-3)
    
    parser.add_argument('--num_workers', type=int, default=4)
    
    args = parser.parse_args()
    main(args)
