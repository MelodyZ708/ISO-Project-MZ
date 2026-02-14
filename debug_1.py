#!/usr/bin/env python
# -*- coding: utf-8 -*-

import json
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import transforms

class OrganRecognitionDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.cases = sorted([d for d in self.data_dir.iterdir() if d.is_dir()])
        self.slices = []
        self.labels = {}
        
        organ_mapping_path = Path("/vol/bitbucket/mz325/totalseg_organ_recognition_data/organ_mapping.json")
        with open(organ_mapping_path, 'r') as f:
            self.organ_mapping = json.load(f)
        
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
    
    def __len__(self):
        return len(self.slices)
    
    def __getitem__(self, idx):
        slice_key = self.slices[idx]
        label = self.labels[slice_key]
        return label

# 加载验证集
val_dataset = OrganRecognitionDataset(data_dir=Path("/vol/bitbucket/mz325/totalseg_organ_recognition_data/val"))
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0)

print("=" * 80)
print("FILTERING TEST")
print("=" * 80)

all_labels = []
for batch in val_loader:
    all_labels.append(batch)

all_labels = torch.cat(all_labels, dim=0)

print(f"Original shape: {all_labels.shape}")

# 过滤
pos_counts = all_labels.sum(dim=0)
valid_classes = (pos_counts > 0).nonzero(as_tuple=True)[0]
all_labels_filtered = all_labels[:, valid_classes]

print(f"Filtered shape: {all_labels_filtered.shape}")
print(f"Valid classes: {len(valid_classes)} / 104")

# 检查过滤后的数据
pos_counts_filtered = all_labels_filtered.sum(dim=0)
print(f"\nFiltered label statistics:")
print(f"  Min positive samples per class: {pos_counts_filtered.min().item()}")
print(f"  Max positive samples per class: {pos_counts_filtered.max().item()}")
print(f"  Mean positive samples per class: {pos_counts_filtered.mean().item():.2f}")
print(f"  Total positive samples: {pos_counts_filtered.sum().item()}")

# 检查是否有全零样本
zero_samples = (all_labels_filtered.sum(dim=1) == 0).sum().item()
print(f"  Samples with zero organs (after filtering): {zero_samples}")

# 检查二进制预测
all_preds = (torch.sigmoid(torch.randn_like(all_labels_filtered)) > 0.5).int()
print(f"\nBinary predictions statistics:")
print(f"  Positive predictions per class:")
pos_preds = all_preds.sum(dim=0)
print(f"    Min: {pos_preds.min().item()}")
print(f"    Max: {pos_preds.max().item()}")
print(f"    Mean: {pos_preds.mean().item():.2f}")

# 检查是否有类别全是 0 或全是 1
all_zero_classes = (pos_preds == 0).sum().item()
all_one_classes = (pos_preds == all_preds.shape[0]).sum().item()
print(f"  Classes with all zero predictions: {all_zero_classes}")
print(f"  Classes with all one predictions: {all_one_classes}")

print("=" * 80)


