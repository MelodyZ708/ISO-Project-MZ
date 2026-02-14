#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Diagnostic script to debug Task 2 model inference issues.
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

import dinov3.models.vision_transformer as vits

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

class LocationRecognitionDataset(Dataset):
    """Dataset for location recognition task."""
    def __init__(self, data_dir, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.slices, self.labels = [], {}
        
        logger.info(f"Loading dataset from {data_dir}...")
        case_dirs = [d for d in self.data_dir.iterdir() if d.is_dir()]
        
        for case_path in tqdm(case_dirs, desc="Loading cases"):
            labels_path = case_path / "labels.json"
            if not labels_path.exists():
                continue
            
            with open(labels_path, 'r') as f:
                case_labels = json.load(f)
            
            if isinstance(case_labels, list):
                for slice_info in case_labels:
                    if 'anatomical_location_continuous' in slice_info:
                        continuous_value = float(slice_info['anatomical_location_continuous'])
                        if continuous_value < 0.333:
                            location_label = 0
                        elif continuous_value < 0.667:
                            location_label = 1
                        else:
                            location_label = 2
                    else:
                        continue
                    
                    slice_key = f"{case_path.name}_slice_{slice_info['slice_idx']:04d}"
                    self.labels[slice_key] = location_label
                    self.slices.append(slice_key)
        
        logger.info(f"Loaded {len(self.slices)} slices for location recognition.")
    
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
        
        if len(image.shape) == 2:
            image = np.stack([image] * 3, axis=0)
        else:
            image = image.transpose(2, 0, 1)
        
        image = (image - image.min()) / (image.max() - image.min() + 1e-8)
        image = torch.from_numpy(image).float()
        
        if self.transform:
            image = self.transform(image)
        
        return image, self.labels[slice_key], slice_key

def main():
    parser = argparse.ArgumentParser(description="Task 2 Model Diagnostic")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the trained model.")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to the test data directory.")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for evaluation.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # Load model
    logger.info(f"Loading model from {args.model_path}")
    model = vits.vit_small(patch_size=16)
    state_dict = torch.load(args.model_path, map_location="cpu")
    
    logger.info(f"State dict keys: {list(state_dict.keys())}")
    logger.info(f"State dict size: {len(state_dict)}")
    
    # Check if only head weights
    if "weight" in state_dict and "bias" in state_dict and len(state_dict) == 2:
        logger.info("✓ Detected: Only head weights saved")
        model.head = nn.Linear(model.embed_dim, 3)
        model.head.load_state_dict(state_dict)
    else:
        logger.info("✓ Detected: Full model weights")
        model.head = nn.Linear(model.embed_dim, 3)
        model.load_state_dict(state_dict, strict=False)
    
    model.to(device)
    model.eval()
    
    # Load dataset
    logger.info(f"Loading dataset from {args.data_dir}")
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        #transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    test_dataset = LocationRecognitionDataset(data_dir=args.data_dir, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    # Diagnostic inference
    logger.info("\n" + "="*80)
    logger.info("DIAGNOSTIC INFERENCE")
    logger.info("="*80)
    
    all_logits = []
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch_idx, (images, labels, keys) in enumerate(tqdm(test_loader, desc="Inferencing")):
            images = images.to(device)
            outputs = model(images)  # (batch_size, 3)
            
            all_logits.append(outputs.cpu().numpy())
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            # Print first batch details
            if batch_idx == 0:
                logger.info(f"\nFirst batch logits shape: {outputs.shape}")
                logger.info(f"First batch logits (first 5 samples):\n{outputs[:5].cpu().numpy()}")
                logger.info(f"First batch predictions: {preds[:5].cpu().numpy()}")
                logger.info(f"First batch labels: {labels[:5].cpu().numpy()}")
    
    all_logits = np.concatenate(all_logits, axis=0)
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    # Statistics
    logger.info("\n" + "="*80)
    logger.info("LOGITS STATISTICS")
    logger.info("="*80)
    logger.info(f"Logits shape: {all_logits.shape}")
    logger.info(f"Logits mean: {all_logits.mean():.6f}")
    logger.info(f"Logits std: {all_logits.std():.6f}")
    logger.info(f"Logits min: {all_logits.min():.6f}")
    logger.info(f"Logits max: {all_logits.max():.6f}")
    
    logger.info(f"\nPer-class logits statistics:")
    for cls in range(3):
        logger.info(f"  Class {cls}: mean={all_logits[:, cls].mean():.6f}, std={all_logits[:, cls].std():.6f}, "
                   f"min={all_logits[:, cls].min():.6f}, max={all_logits[:, cls].max():.6f}")
    
    # Prediction distribution
    logger.info("\n" + "="*80)
    logger.info("PREDICTION DISTRIBUTION")
    logger.info("="*80)
    unique, counts = np.unique(all_preds, return_counts=True)
    for cls, count in zip(unique, counts):
        logger.info(f"  Class {cls}: {count} predictions ({100*count/len(all_preds):.2f}%)")
    
    # Label distribution
    logger.info("\nLabel distribution (ground truth):")
    unique, counts = np.unique(all_labels, return_counts=True)
    for cls, count in zip(unique, counts):
        logger.info(f"  Class {cls}: {count} labels ({100*count/len(all_labels):.2f}%)")
    
    # Accuracy
    accuracy = np.mean(all_preds == all_labels)
    logger.info(f"\nOverall Accuracy: {accuracy:.4f}")
    
    # Per-class accuracy
    logger.info("\nPer-class Accuracy:")
    for cls in range(3):
        mask = all_labels == cls
        if mask.sum() > 0:
            cls_acc = np.mean(all_preds[mask] == all_labels[mask])
            logger.info(f"  Class {cls}: {cls_acc:.4f} ({mask.sum()} samples)")
    
    logger.info("\n" + "="*80)

if __name__ == "__main__":
    main()