#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Analyze model predictions to understand why Loss is low but mAP is low.
"""

import json
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader, Dataset
import dinov3.models.vision_transformer as vits
from torchvision import transforms

class SimpleOrganDataset(Dataset):
    """Simplified dataset for analysis."""
    
    def __init__(self, data_dir):
        self.data_dir = Path(data_dir)
        self.cases = sorted([d for d in self.data_dir.iterdir() if d.is_dir()])
        self.slices = []
        self.labels = {}
        
        # Load organ mapping
        organ_mapping_path = Path("/vol/bitbucket/mz325/totalseg_organ_recognition_data/organ_mapping.json")
        with open(organ_mapping_path, 'r') as f:
            self.organ_mapping = json.load(f)
        
        print(f"Loading dataset from {data_dir}...")
        for case_path in self.cases:
            labels_path = case_path / "labels.json"
            if labels_path.exists():
                with open(labels_path, 'r') as f:
                    case_labels = json.load(f)
                if isinstance(case_labels, list):
                    for slice_info in case_labels:
                        slice_key = f"{slice_info['case_id']}_slice_{slice_info['slice_idx']:04d}"
                        organ_vector = [0] * 104
                        for organ_name in slice_info.get('organs', []):
                            if organ_name in self.organ_mapping:
                                organ_idx = self.organ_mapping[organ_name] - 1
                                organ_vector[organ_idx] = 1
                        self.labels[slice_key] = torch.tensor(organ_vector, dtype=torch.float32)
                        self.slices.append(slice_key)
        
        print(f"Loaded {len(self.slices)} slices from {len(self.cases)} cases")
    
    def __len__(self):
        return len(self.slices)
    
    def __getitem__(self, idx):
        slice_key = self.slices[idx]
        case_id = slice_key.split('_slice_')[0]
        slice_idx = int(slice_key.split('_slice_')[1])
        
        case_path = self.data_dir / case_id
        npz_path = case_path / f"slice_{slice_idx:04d}.npz"
        
        try:
            data = np.load(npz_path)
            image = data['image']
            
            if len(image.shape) == 2:
                image = np.stack([image] * 3, axis=0)
            else:
                image = image.transpose(2, 0, 1)
            
            image = (image - image.min()) / (image.max() - image.min() + 1e-8)
            image = torch.from_numpy(image).float()
            
            # Resize to 224x224
            image = torch.nn.functional.interpolate(
                image.unsqueeze(0), 
                size=(224, 224), 
                mode='bilinear', 
                align_corners=False
            ).squeeze(0)
            
            label = self.labels[slice_key]
            return image, label
        except Exception as e:
            print(f"Error loading {npz_path}: {e}")
            raise

def analyze_model_predictions(model_path, data_dir):
    """Analyze model predictions on validation set."""
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model
    print("Loading model...")
    model = vits.vit_small(patch_size=16)
    embed_dim = model.embed_dim if hasattr(model, 'embed_dim') else 384
    model.head = torch.nn.Linear(embed_dim, 104)
    
    state_dict = torch.load(model_path, map_location="cpu")
    
    # Filter unexpected keys
    model_keys = set(model.state_dict().keys())
    state_dict_keys = set(state_dict.keys())
    unexpected_keys = state_dict_keys - model_keys
    
    if unexpected_keys:
        print(f"Removing {len(unexpected_keys)} unexpected keys from state_dict")
        for key in list(unexpected_keys):
            del state_dict[key]
    
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device)
    model.eval()
    
    # Load data
    print("Loading dataset...")
    dataset = SimpleOrganDataset(data_dir=data_dir)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)  # num_workers=0 to avoid issues
    
    all_outputs = []
    all_labels = []
    
    print("Collecting predictions...")
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(loader):
            print(f"  Batch {batch_idx+1}/{len(loader)}", end='\r')
            images = images.to(device)
            outputs = model(images)
            all_outputs.append(outputs.cpu().numpy())
            all_labels.append(labels.numpy())
    
    all_outputs = np.concatenate(all_outputs, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    
    # Analysis
    print("\n" + "="*80)
    print("PREDICTION ANALYSIS")
    print("="*80)
    
    # 1. Output statistics
    print("\n1. OUTPUT STATISTICS:")
    print(f"   Output shape: {all_outputs.shape}")
    print(f"   Output mean: {all_outputs.mean():.4f}")
    print(f"   Output std: {all_outputs.std():.4f}")
    print(f"   Output min: {all_outputs.min():.4f}")
    print(f"   Output max: {all_outputs.max():.4f}")
    
    # 2. Sigmoid probabilities
    probs = 1 / (1 + np.exp(-all_outputs))
    print("\n2. PROBABILITY STATISTICS (after sigmoid):")
    print(f"   Prob mean: {probs.mean():.4f}")
    print(f"   Prob std: {probs.std():.4f}")
    print(f"   Prob < 0.1: {(probs < 0.1).mean()*100:.2f}%")
    print(f"   Prob 0.1-0.5: {((probs >= 0.1) & (probs < 0.5)).mean()*100:.2f}%")
    print(f"   Prob 0.5-0.9: {((probs >= 0.5) & (probs < 0.9)).mean()*100:.2f}%")
    print(f"   Prob > 0.9: {(probs > 0.9).mean()*100:.2f}%")
    
    # 3. Label statistics
    print("\n3. LABEL STATISTICS:")
    print(f"   Label shape: {all_labels.shape}")
    print(f"   Positive samples: {all_labels.sum(axis=0).mean():.2f} (avg per class)")
    class_counts = all_labels.sum(axis=0)
    if class_counts.min() > 0:
        print(f"   Class imbalance ratio: {class_counts.max() / class_counts.min():.2f}x")
    else:
        print(f"   Class imbalance ratio: {class_counts.max() / (class_counts.min() + 1e-8):.2f}x (some classes have 0 samples)")
    
    # 4. Per-class analysis
    print("\n4. PER-CLASS ANALYSIS (Top 10 most common organs):")
    top_10_idx = np.argsort(class_counts)[-10:][::-1]
    
    # Load organ mapping
    organ_mapping_path = Path("/vol/bitbucket/mz325/totalseg_organ_recognition_data/organ_mapping.json")
    with open(organ_mapping_path, 'r') as f:
        organ_mapping = json.load(f)
    
    idx_to_organ = {v-1: k for k, v in organ_mapping.items()}
    
    for idx in top_10_idx:
        organ_name = idx_to_organ.get(idx, f"Class {idx}")
        count = class_counts[idx]
        if count > 0:
            avg_prob = probs[:, idx][all_labels[:, idx] == 1].mean()
        else:
            avg_prob = 0
        print(f"   {organ_name:30s}: {count:5.0f} samples, avg prob when present: {avg_prob:.4f}")
    
    # 5. Prediction quality
    print("\n5. PREDICTION QUALITY:")
    preds_binary = (probs > 0.5).astype(int)
    tp = (preds_binary * all_labels).sum()
    fp = (preds_binary * (1 - all_labels)).sum()
    fn = ((1 - preds_binary) * all_labels).sum()
    
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    
    print(f"   True Positives: {tp:.0f}")
    print(f"   False Positives: {fp:.0f}")
    print(f"   False Negatives: {fn:.0f}")
    print(f"   Precision (0.5 threshold): {precision:.4f}")
    print(f"   Recall (0.5 threshold): {recall:.4f}")
    
    # 6. Recommendations
    print("\n6. RECOMMENDATIONS:")
    recommendations = []
    
    if probs.mean() < 0.3:
        recommendations.append("⚠️  Model outputs are too conservative (low probabilities)")
        recommendations.append("   → Try increasing learning rate or adjusting loss weights")
    
    if probs.std() < 0.1:
        recommendations.append("⚠️  Model outputs have low variance")
        recommendations.append("   → Model may be underfitting or not learning well")
    
    if class_counts.max() / (class_counts.min() + 1e-8) > 100:
        recommendations.append("⚠️  Severe class imbalance detected")
        recommendations.append("   → Consider using weighted loss or class balancing")
    
    if precision < 0.5:
        recommendations.append("⚠️  Precision is too low")
        recommendations.append("   → Model is making too many false positives")
    
    if recall < 0.5:
        recommendations.append("⚠️  Recall is too low")
        recommendations.append("   → Model is missing too many positive samples")
    
    if len(recommendations) == 0:
        print("   ✅ No major issues detected!")
    else:
        for rec in recommendations:
            print(f"   {rec}")
    
    print("\n" + "="*80)

if __name__ == "__main__":
    analyze_model_predictions(
        model_path="/vol/bitbucket/mz325/projects/dinov3-main/output/best_model.pth",
        data_dir="/vol/bitbucket/mz325/totalseg_organ_recognition_data/val"
    )
