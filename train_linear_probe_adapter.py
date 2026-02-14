#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
PyTorch script for Linear Probing DINOv3 on the TotalSegmentator Organ Recognition task.
This version includes a Cosine Annealing Learning Rate Scheduler for more robust training.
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
from torch.optim import lr_scheduler # *** NEW ***
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

import dinov3.models.vision_transformer as vits
from torchmetrics.classification import (
    MultilabelAveragePrecision,
    MultilabelPrecision,
    MultilabelRecall,
)

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


class OrganRecognitionDataset(Dataset):
    """Dataset for organ recognition from 2D CT slices."""
    def __init__(self, data_dir, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.cases = sorted([d for d in self.data_dir.iterdir() if d.is_dir()])
        self.slices = []
        self.labels = {}
        organ_mapping_path = Path("/vol/bitbucket/mz325/totalseg_organ_recognition_data/organ_mapping.json")
        with open(organ_mapping_path, "r") as f:
            self.organ_mapping = json.load(f)
        logging.info(f"Loading dataset from {data_dir}...")
        for case_path in tqdm(self.cases, desc="Loading cases"):
            labels_path = case_path / "labels.json"
            if not labels_path.exists(): continue
            with open(labels_path, "r") as f:
                case_labels = json.load(f)
            if isinstance(case_labels, list):
                for slice_info in case_labels:
                    slice_key = f"{slice_info['case_id']}_slice_{slice_info['slice_idx']:04d}"
                    organ_vector = [0] * 104
                    for organ_name in slice_info.get("organs", []):
                        if organ_name in self.organ_mapping:
                            organ_idx = self.organ_mapping[organ_name] - 1
                            organ_vector[organ_idx] = 1
                    self.labels[slice_key] = torch.tensor(organ_vector, dtype=torch.float32)
                    self.slices.append(slice_key)
        logging.info(f"Loaded {len(self.slices)} slices from {len(self.cases)} cases")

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
        if len(image.shape) == 2: image = np.stack([image] * 3, axis=0)
        else: image = image.transpose(2, 0, 1)
        image = (image - image.min()) / (image.max() - image.min() + 1e-8)
        image = torch.from_numpy(image).float()
        if self.transform:
            image = self.transform(image)
        return image, self.labels[slice_key]


def calculate_class_weights(data_dir, num_classes=104):
    weights_path = Path("./class_weights.pt")
    if weights_path.exists():
        logging.info(f"Loading existing class weights from {weights_path}")
        return torch.load(weights_path)
    logging.info(f"Calculating class weights from scratch from: {data_dir}")
    dataset = OrganRecognitionDataset(data_dir=data_dir)
    pos_counts = np.zeros(num_classes)
    for _, label in tqdm(dataset, desc="Counting class occurrences"):
        pos_counts += label.numpy()
    pos_weight = (len(dataset) - pos_counts) / (pos_counts + 1e-8)
    pos_weight_tensor = torch.from_numpy(pos_weight).float()
    logging.info(f"Class weights calculated. Saving to {weights_path}")
    torch.save(pos_weight_tensor, weights_path)
    return pos_weight_tensor


def build_model_for_linear_probe(pretrained_path, num_classes=104):
    logging.info(f"Loading pretrained weights from {pretrained_path}")
    model = vits.vit_small(patch_size=16)
    state_dict = torch.load(pretrained_path, map_location="cpu")
    model.load_state_dict(state_dict, strict=False)
    logging.info("Pretrained weights loaded successfully")
    logging.info("Freezing backbone model parameters...")
    for name, param in model.named_parameters():
        if 'head' not in name:
            param.requires_grad = False
    model.head = nn.Linear(model.embed_dim, num_classes)
    logging.info(f"Replaced model head with a new linear layer for {num_classes} classes.")
    return model


def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch, scheduler=None):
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
        # *** MODIFIED: Display current learning rate in progress bar ***
        current_lr = scheduler.get_last_lr()[0] if scheduler else optimizer.param_groups[0]['lr']
        pbar.set_postfix({'loss': loss.item(), 'lr': f'{current_lr:.1e}'})
    
    avg_loss = total_loss / len(train_loader)
    logging.info(f"Epoch {epoch} Train Loss: {avg_loss:.4f}")
    return avg_loss


def evaluate(model, val_loader, criterion, device, epoch, metrics):
    model.eval()
    total_loss = 0
    all_outputs, all_labels = [], []
    with torch.no_grad():
        pbar = tqdm(val_loader, desc=f"Epoch {epoch} [Val]")
        for images, labels in pbar:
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
    results = {}
    for name, metric in metrics.items():
        metric.to(all_outputs.device)
        if name == "mAP":
            results[name] = metric(all_outputs, all_labels).item()
        else:
            results[name] = metric(all_preds, all_labels).item()
    log_str = f"Epoch {epoch} Val Loss: {avg_loss:.4f}"
    for name, value in results.items():
        log_str += f" | {name}: {value:.4f}"
    logging.info(log_str)
    return avg_loss, results


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")
    os.makedirs(args.output_dir, exist_ok=True)
    
    transform = transforms.Compose([transforms.Resize((args.img_size, args.img_size))])
    train_dataset = OrganRecognitionDataset(data_dir=Path(args.data_path) / "train", transform=transform)
    val_dataset = OrganRecognitionDataset(data_dir=Path(args.data_path) / "val", transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    
    pos_weights = calculate_class_weights(Path(args.data_path) / "train").to(device)
    model = build_model_for_linear_probe(pretrained_path=args.model_path, num_classes=args.num_classes).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)
    optimizer = optim.AdamW(model.head.parameters(), lr=args.lr, weight_decay=1e-4)

    # *** NEW: Setup the learning rate scheduler ***
    scheduler = None
    if args.use_lr_scheduler:
        logging.info(f"Using Cosine Annealing LR Scheduler for {args.epochs} epochs.")
        # T_max is the total number of epochs. The LR will decay from its initial value to eta_min over this period.
        scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0)
    
    metrics = {
        "mAP": MultilabelAveragePrecision(num_labels=args.num_classes),
        "Precision (Micro)": MultilabelPrecision(num_labels=args.num_classes, average="micro"),
        "Recall (Micro)": MultilabelRecall(num_labels=args.num_classes, average="micro"),
    }
    
    logging.info("=" * 80)
    logging.info("Starting DINOv3 LINEAR PROBE (with LR Scheduler)...")
    logging.info(f"Max epochs: {args.epochs}")
    logging.info(f"Initial learning rate: {args.lr}")
    logging.info(f"Batch size: {args.batch_size}")
    logging.info(f"Using LR Scheduler: {args.use_lr_scheduler}")
    logging.info("=" * 80)
    
    best_micro_precision = 0
    for epoch in range(1, args.epochs + 1):
        train_one_epoch(model, train_loader, criterion, optimizer, device, epoch, scheduler)
        _, eval_results = evaluate(model, val_loader, criterion, device, epoch, metrics)
        
        # *** NEW: Step the scheduler after each epoch ***
        if scheduler:
            scheduler.step()
            
        current_metric = eval_results["Precision (Micro)"]
        
        if current_metric > best_micro_precision:
            best_micro_precision = current_metric
            save_path = os.path.join(args.output_dir, 'best_linear_probe_model_with_scheduler.pth')
            torch.save(model.head.state_dict(), save_path)
            logging.info(f"✓ New best model head saved to {save_path} with Micro Precision: {best_micro_precision:.4f}")
    
    logging.info("Linear probing finished!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DINOv3 Organ Recognition Linear Probing with LR Scheduler")
    
    # Paths
    parser.add_argument('--data_path', type=str, default='/vol/bitbucket/mz325/totalseg_organ_recognition_data/')
    parser.add_argument('--model_path', type=str, default='/vol/bitbucket/mz325/projects/dinov3-main/dinov3_vits16_pretrain_lvd1689m-08c60483.pth')
    parser.add_argument('--output_dir', type=str, default='/vol/bitbucket/mz325/projects/dinov3-main/output_linear_probe_scheduler')
    
    # Model & Data settings
    parser.add_argument('--num_classes', type=int, default=104)
    parser.add_argument('--img_size', type=int, default=224)
    
    # *** MODIFIED: Training settings for longer, scheduled training ***
    parser.add_argument('--epochs', type=int, default=90, help='Maximum number of training epochs.')
    parser.add_argument('--batch_size', type=int, default=256, help='Batch size for training.')
    parser.add_argument('--lr', type=float, default=1e-3, help='Initial learning rate for AdamW optimizer.')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of workers for DataLoader.')
    parser.add_argument('--use_lr_scheduler', action='store_true', default=True, help='Flag to use the learning rate scheduler.')
    
    args = parser.parse_args()
    main(args)
