#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
====================================================================
Diagnostic Script for DINOv3 Organ Recognition Model
Identifies inconsistencies between model, dataset, and organ mapping
====================================================================
"""

import argparse
import json
import logging
from pathlib import Path
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

# Assuming DINOv3 is in the python path
import dinov3.models.vision_transformer as vits

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def load_organ_mapping(mapping_path):
    """Load organ mapping from JSON file."""
    with open(mapping_path, 'r') as f:
        data = json.load(f)
        if isinstance(data, list):
            organ_list = data
        elif isinstance(data, dict):
            if all(isinstance(k, str) for k in data.keys()):
                organ_list = list(data.keys())
            else:
                organ_list = list(data.values())
        else:
            raise ValueError("Unknown organ list format")
    
    organ_mapping = {organ: i+1 for i, organ in enumerate(organ_list)}
    return organ_list, organ_mapping

def load_model(model_path, num_classes):
    """Load DINOv3 model."""
    logger.info(f"Loading model from: {model_path}")
    model = vits.vit_small(patch_size=16)
    model.head = nn.Linear(model.embed_dim, num_classes)
    
    state_dict = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state_dict, strict=True)
    
    logger.info("Model loaded successfully.")
    return model

def check_dataset_samples(data_dir, organ_mapping, num_samples=5):
    """Check a few samples from the dataset."""
    data_dir = Path(data_dir)
    case_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    
    samples = []
    for case_path in case_dirs[:3]:  # Check first 3 cases
        labels_path = case_path / "labels.json"
        if not labels_path.exists():
            continue
            
        with open(labels_path, 'r') as f:
            case_labels = json.load(f)
        
        for slice_info in case_labels[:num_samples]:
            organs = slice_info.get("organs", [])
            samples.append({
                'case': case_path.name,
                'slice_idx': slice_info['slice_idx'],
                'organs': organs,
                'num_organs': len(organs)
            })
            
            if len(samples) >= num_samples:
                break
        if len(samples) >= num_samples:
            break
    
    return samples

def run_single_prediction(model, data_dir, organ_mapping, device):
    """Run prediction on a single sample to check output."""
    data_dir = Path(data_dir)
    case_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    
    # Find first valid sample
    for case_path in case_dirs:
        labels_path = case_path / "labels.json"
        if not labels_path.exists():
            continue
            
        with open(labels_path, 'r') as f:
            case_labels = json.load(f)
        
        if not case_labels:
            continue
            
        slice_info = case_labels[0]
        npz_path = case_path / f"slice_{slice_info['slice_idx']:04d}.npz"
        
        if not npz_path.exists():
            continue
        
        # Load image
        data = np.load(npz_path)
        image = data["image"]
        
        if len(image.shape) == 2:
            image = np.stack([image] * 3, axis=-1)
        
        image = (image - image.min()) / (image.max() - image.min() + 1e-8) * 255
        image = image.astype(np.uint8)
        image_pil = Image.fromarray(image)
        
        # Transform
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        image_tensor = transform(image_pil).unsqueeze(0).to(device)
        
        # Predict
        model.eval()
        with torch.no_grad():
            output = model(image_tensor)
            scores = torch.sigmoid(output).cpu().numpy()[0]
            preds = (scores > 0.5).astype(int)
        
        # Ground truth
        organ_list = [name for name, _ in sorted(organ_mapping.items(), key=lambda x: x[1])]
        true_organs = slice_info.get("organs", [])
        true_vector = [0] * len(organ_list)
        for organ_name in true_organs:
            if organ_name in organ_mapping:
                organ_idx = organ_mapping[organ_name] - 1
                true_vector[organ_idx] = 1
        
        return {
            'case': case_path.name,
            'slice_idx': slice_info['slice_idx'],
            'true_organs': true_organs,
            'true_vector': true_vector,
            'pred_vector': preds.tolist(),
            'pred_organs': [organ_list[i] for i, v in enumerate(preds) if v == 1],
            'top5_scores': [(organ_list[i], scores[i]) for i in np.argsort(scores)[-5:][::-1]]
        }
    
    return None

def diagnose(args):
    """Main diagnostic function."""
    print("="*80)
    print("DIAGNOSTIC REPORT FOR DINOV3 ORGAN RECOGNITION MODEL")
    print("="*80)
    print()
    
    # 1. Load organ mapping
    print("1. ORGAN MAPPING CHECK")
    print("-" * 80)
    organ_list, organ_mapping = load_organ_mapping(args.organ_mapping)
    print(f"✓ Total organs in mapping: {len(organ_list)}")
    print(f"✓ First 10 organs: {organ_list[:10]}")
    print(f"✓ Last 10 organs: {organ_list[-10:]}")
    print()
    
    # 2. Load model
    print("2. MODEL CHECK")
    print("-" * 80)
    model = load_model(args.model_path, len(organ_list))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    print(f"✓ Model head output dimension: {model.head.weight.shape[0]}")
    print(f"✓ Expected output dimension: {len(organ_list)}")
    
    if model.head.weight.shape[0] != len(organ_list):
        print(f"❌ ERROR: Model output dim ({model.head.weight.shape[0]}) != organ mapping size ({len(organ_list)})")
        print("   This is likely the cause of the problem!")
        return
    else:
        print(f"✓ Model output dimension matches organ mapping size")
    print()
    
    # 3. Check dataset
    print("3. DATASET CHECK")
    print("-" * 80)
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"❌ ERROR: Data directory does not exist: {data_dir}")
        return
    
    case_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    print(f"✓ Found {len(case_dirs)} case directories")
    
    # Check samples
    samples = check_dataset_samples(args.data_dir, organ_mapping, num_samples=5)
    print(f"✓ Checked {len(samples)} samples:")
    for i, sample in enumerate(samples, 1):
        print(f"   Sample {i}: {sample['case']}/slice_{sample['slice_idx']:04d}")
        print(f"      Organs: {sample['organs'][:3]}{'...' if len(sample['organs']) > 3 else ''} (total: {sample['num_organs']})")
    
    # Check for unknown organs
    all_organs_in_data = set()
    for sample in samples:
        all_organs_in_data.update(sample['organs'])
    
    unknown_organs = all_organs_in_data - set(organ_mapping.keys())
    if unknown_organs:
        print(f"⚠️  WARNING: Found {len(unknown_organs)} organs in data that are NOT in mapping:")
        print(f"   {list(unknown_organs)[:5]}{'...' if len(unknown_organs) > 5 else ''}")
    else:
        print(f"✓ All organs in samples are present in organ_mapping")
    print()
    
    # 4. Run single prediction
    print("4. SINGLE PREDICTION TEST")
    print("-" * 80)
    pred_result = run_single_prediction(model, args.data_dir, organ_mapping, device)
    
    if pred_result is None:
        print("❌ ERROR: Could not run prediction on any sample")
        return
    
    print(f"✓ Test sample: {pred_result['case']}/slice_{pred_result['slice_idx']:04d}")
    print(f"✓ Ground truth organs ({len(pred_result['true_organs'])}): {pred_result['true_organs'][:5]}{'...' if len(pred_result['true_organs']) > 5 else ''}")
    print(f"✓ Predicted organs ({len(pred_result['pred_organs'])}): {pred_result['pred_organs'][:5]}{'...' if len(pred_result['pred_organs']) > 5 else ''}")
    print(f"✓ Top 5 predicted scores:")
    for organ, score in pred_result['top5_scores']:
        print(f"   - {organ}: {score:.4f}")
    
    # Check overlap
    true_set = set(pred_result['true_organs'])
    pred_set = set(pred_result['pred_organs'])
    overlap = true_set & pred_set
    
    print(f"\n✓ Overlap between true and predicted: {len(overlap)} organs")
    if overlap:
        print(f"   Correctly predicted: {list(overlap)[:5]}{'...' if len(overlap) > 5 else ''}")
    
    if len(overlap) == 0 and len(pred_result['pred_organs']) > 0:
        print("⚠️  WARNING: No overlap between true and predicted organs!")
        print("   This suggests a severe mismatch between model and data.")
    print()
    
    # 5. Summary
    print("5. DIAGNOSTIC SUMMARY")
    print("-" * 80)
    
    issues = []
    
    if model.head.weight.shape[0] != len(organ_list):
        issues.append("Model output dimension does not match organ mapping size")
    
    if unknown_organs:
        issues.append(f"Found {len(unknown_organs)} unknown organs in dataset")
    
    if pred_result and len(overlap) == 0 and len(pred_result['pred_organs']) > 0:
        issues.append("Model predictions have no overlap with ground truth")
    
    if not issues:
        print("✓ No major issues detected.")
        print("  However, if test F1 is still very low, consider:")
        print("  - Checking if the model was trained on a different data split")
        print("  - Verifying that the organ_mapping.json used during training is identical")
        print("  - Inspecting the training log for any anomalies")
    else:
        print("❌ ISSUES DETECTED:")
        for i, issue in enumerate(issues, 1):
            print(f"  {i}. {issue}")
    
    print()
    print("="*80)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Diagnose DINOv3 Organ Recognition Model")
    parser.add_argument("--model_path", type=str, 
                        default="/vol/bitbucket/mz325/projects/dinov3-main/output_organs_v2_complete/best_model_by_macro_f1.pth",
                        help="Path to model checkpoint")
    parser.add_argument("--data_dir", type=str, 
                        default="/vol/bitbucket/mz325/totalseg_organ_recognition_data/test/",
                        help="Path to test data directory")
    parser.add_argument("--organ_mapping", type=str, 
                        default="/vol/bitbucket/mz325/totalseg_organ_recognition_data/organ_mapping.json",
                        help="Path to organ mapping JSON")
    
    args = parser.parse_args()
    diagnose(args)