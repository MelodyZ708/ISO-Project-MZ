#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Detailed visualization and analysis script for DINOv3 Linear Probing results.
(Final Corrected Version)
"""

import argparse
import json
import logging
import os
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from torchvision import transforms  # *** IMPORT transforms ***
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from train_linear_probe import build_model_for_linear_probe

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
logging.getLogger('matplotlib').setLevel(logging.WARNING)


class OrganRecognitionDataset(Dataset):
    """Dataset for organ recognition that returns image, label, and slice_key."""
    def __init__(self, data_dir, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform # *** ADDED transform attribute ***
        self.cases = sorted([d for d in self.data_dir.iterdir() if d.is_dir()])
        self.slices, self.labels, self.image_paths = [], {}, {}
        organ_mapping_path = Path("/vol/bitbucket/mz325/totalseg_organ_recognition_data/organ_mapping.json")
        with open(organ_mapping_path, "r") as f: self.organ_mapping = json.load(f)
        logging.info(f"Loading dataset from {data_dir}...")
        for case_path in tqdm(self.cases, desc="Loading cases"):
            labels_path = case_path / "labels.json"
            if labels_path.exists():
                with open(labels_path, "r") as f: case_labels = json.load(f)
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
                        npz_path = case_path / f"slice_{slice_info['slice_idx']:04d}.npz"
                        self.image_paths[slice_key] = npz_path
        logging.info(f"Loaded {len(self.slices)} slices from {len(self.cases)} cases")

    def __len__(self): return len(self.slices)

    def __getitem__(self, idx):
        slice_key = self.slices[idx]
        npz_path = self.image_paths[slice_key]
        data = np.load(npz_path); image = data["image"]
        if len(image.shape) == 2: image = np.stack([image] * 3, axis=0)
        else: image = image.transpose(2, 0, 1)
        image = (image - image.min()) / (image.max() - image.min() + 1e-8)
        image = torch.from_numpy(image).float()
        
        # *** THE FIX IS HERE: Apply the transform if it exists ***
        if self.transform:
            image = self.transform(image)
            
        label = self.labels[slice_key]
        return image, label, slice_key

# (All other functions remain exactly the same as the previous version)
def parse_log_file(log_path):
    logging.info(f"Parsing log file: {log_path}")
    train_regex = re.compile(r"Epoch (\d+) Train Loss: ([\d\.]+)")
    val_regex = re.compile(r"Epoch (\d+) Val Loss: ([\d\.]+) .* Precision \(Micro\): ([\d\.]+) \| Recall \(Micro\): ([\d\.]+)")
    history = {'train_loss': [], 'val_loss': [], 'precision_micro': [], 'recall_micro': []}
    try:
        with open(log_path, 'r') as f:
            for line in f:
                train_match = train_regex.search(line)
                if train_match: history['train_loss'].append(float(train_match.group(2)))
                val_match = val_regex.search(line)
                if val_match:
                    history['val_loss'].append(float(val_match.group(2)))
                    history['precision_micro'].append(float(val_match.group(3)))
                    history['recall_micro'].append(float(val_match.group(4)))
    except FileNotFoundError:
        logging.error(f"Log file not found at {log_path}"); return None
    min_len = min(len(history[k]) for k in history)
    for key in history: history[key] = history[key][:min_len]
    logging.info(f"Successfully parsed {len(history['val_loss'])} epochs.")
    return history

def plot_training_trends(history, save_dir):
    if not history or not history['val_loss']:
        logging.warning("No data in history to plot training trends."); return
    epochs = range(1, len(history['val_loss']) + 1)
    plt.figure(figsize=(12, 5))
    plt.plot(epochs, history['train_loss'], 'bo-', label='Training Loss')
    plt.plot(epochs, history['val_loss'], 'ro-', label='Validation Loss')
    plt.title('Training & Validation Loss Trend (30 Epochs)'); plt.xlabel('Epochs'); plt.ylabel('Loss'); plt.legend(); plt.grid(True)
    save_path = os.path.join(save_dir, '1_loss_trend.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight'); plt.close()
    logging.info(f"Saved loss trend plot to {save_path}")
    plt.figure(figsize=(12, 5))
    plt.plot(epochs, history['precision_micro'], 'go-', label='Validation Precision (Micro)')
    plt.plot(epochs, history['recall_micro'], 'mo-', label='Validation Recall (Micro)')
    plt.title('Validation Precision & Recall Trend (30 Epochs)'); plt.xlabel('Epochs'); plt.ylabel('Score'); plt.ylim(0, 1.0); plt.legend(); plt.grid(True)
    save_path = os.path.join(save_dir, '2_precision_recall_trend.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight'); plt.close()
    logging.info(f"Saved precision-recall trend plot to {save_path}")

def evaluate_final_model(model, test_loader, device):
    model.eval()
    all_outputs, all_labels, all_slice_keys = [], [], []
    logging.info("Evaluating final model on the test set...")
    with torch.no_grad():
        for images, labels, slice_keys in tqdm(test_loader, desc="Testing"):
            images = images.to(device)
            outputs = model(images)
            all_outputs.append(torch.sigmoid(outputs).cpu())
            all_labels.append(labels.cpu())
            all_slice_keys.extend(slice_keys)
    return torch.cat(all_outputs).numpy(), torch.cat(all_labels).numpy(), all_slice_keys

def plot_overall_metrics_and_cm(all_outputs, all_labels, save_dir):
    all_preds = (all_outputs > 0.5).astype(int)
    tp = ((all_preds == 1) & (all_labels == 1)).sum(); fp = ((all_preds == 1) & (all_labels == 0)).sum()
    fn = ((all_preds == 0) & (all_labels == 1)).sum(); tn = ((all_preds == 0) & (all_labels == 0)).sum()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0; recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    logging.info(f"Final Test Metrics: Precision={precision:.4f}, Recall={recall:.4f}, F1={f1:.4f}")
    fig, ax = plt.subplots(figsize=(8, 6))
    metrics_names = ['Precision (Micro)', 'Recall (Micro)', 'F1 Score (Micro)']
    bars = ax.bar(metrics_names, [precision, recall, f1], color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
    ax.set_ylim([0, 1.0]); ax.set_ylabel('Score'); ax.set_title('Final Model Performance on Test Set')
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval, f'{yval:.4f}', va='bottom', ha='center')
    save_path = os.path.join(save_dir, '3_final_metrics_summary.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight'); plt.close()
    logging.info(f"Saved final metrics summary plot to {save_path}")
    cm = np.array([[tn, fp], [fn, tp]])
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Predicted Negative', 'Predicted Positive'], yticklabels=['True Negative', 'True Positive'])
    plt.title('Overall Confusion Matrix (All Classes Flattened)'); plt.xlabel('Predicted Label'); plt.ylabel('True Label')
    save_path = os.path.join(save_dir, '4_final_confusion_matrix.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight'); plt.close()
    logging.info(f"Saved final confusion matrix plot to {save_path}")

def analyze_per_class_performance(all_outputs, all_labels, organ_names, save_dir):
    logging.info("Analyzing per-class performance...")
    per_class_metrics = {}
    all_preds = (all_outputs > 0.5).astype(int)
    for i, name in enumerate(organ_names):
        y_true = all_labels[:, i]; y_pred = all_preds[:, i]
        accuracy = np.mean(y_true == y_pred)
        per_class_metrics[name] = accuracy
    sorted_metrics = sorted(per_class_metrics.items(), key=lambda item: item[1], reverse=True)
    top_20 = sorted_metrics[:20]; bottom_20 = sorted_metrics[-20:]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 16))
    ax1.barh([name for name, acc in top_20], [acc for name, acc in top_20], color='skyblue')
    ax1.set_title('Top 20 Organs by Prediction Accuracy'); ax1.set_xlabel('Accuracy'); ax1.set_xlim(0, 1); ax1.invert_yaxis()
    ax2.barh([name for name, acc in bottom_20], [acc for name, acc in bottom_20], color='lightcoral')
    ax2.set_title('Bottom 20 Organs by Prediction Accuracy'); ax2.set_xlabel('Accuracy'); ax2.set_xlim(0, 1); ax2.invert_yaxis()
    plt.tight_layout()
    save_path = os.path.join(save_dir, '5_per_class_accuracy.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight'); plt.close()
    logging.info(f"Saved per-class accuracy plot to {save_path}")

def save_example_images(dataset, all_outputs, all_labels, all_slice_keys, organ_names, save_dir):
    logging.info("Saving example prediction images...")
    examples_dir = os.path.join(save_dir, '6_prediction_examples')
    os.makedirs(examples_dir, exist_ok=True)
    all_preds = (all_outputs > 0.5).astype(int)
    for i, organ_name in enumerate(tqdm(organ_names, desc="Saving Examples")):
        organ_folder_name = organ_name.replace('/', '_').replace(' ', '_')
        organ_dir = os.path.join(examples_dir, organ_folder_name)
        y_true = all_labels[:, i]; y_pred = all_preds[:, i]; y_scores = all_outputs[:, i]
        tp_idx = np.where((y_true == 1) & (y_pred == 1))[0]
        fp_idx = np.where((y_true == 0) & (y_pred == 1))[0]
        fn_idx = np.where((y_true == 1) & (y_pred == 0))[0]
        if len(tp_idx) == 0 and len(fp_idx) == 0 and len(fn_idx) == 0: continue
        os.makedirs(organ_dir, exist_ok=True)
        for name, indices in [('TP', tp_idx), ('FP', fp_idx), ('FN', fn_idx)]:
            if len(indices) > 0:
                if name == 'FP': idx = indices[np.argmax(y_scores[indices])]
                else: idx = indices[0]
                slice_key = all_slice_keys[idx]
                npz_path = dataset.image_paths[slice_key]
                # We need to load the original image for visualization, not the transformed one
                image_data = np.load(npz_path)['image']
                plt.figure(figsize=(6, 6))
                plt.imshow(image_data, cmap='gray')
                plt.title(f'{organ_name}\nType: {name}, Score: {y_scores[idx]:.3f}')
                plt.axis('off')
                save_path = os.path.join(organ_dir, f'{name}_example.png')
                plt.savefig(save_path, bbox_inches='tight', pad_inches=0.1); plt.close()

def main(args):
    os.makedirs(args.output_dir, exist_ok=True)
    history = parse_log_file(args.log_path)
    if history: plot_training_trends(history, args.output_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model_for_linear_probe(args.pretrained_model_path, num_classes=104)
    logging.info(f"Loading best model head from: {args.model_head_path}")
    try:
        model.head.load_state_dict(torch.load(args.model_head_path, map_location="cpu"))
    except FileNotFoundError:
        logging.error(f"Model head file not found at {args.model_head_path}. Aborting evaluation."); return
    model.to(device)
    
    # *** THE FIX IS HERE: Define the transform and pass it to the Dataset ***
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
    ])
    test_dataset = OrganRecognitionDataset(data_dir=Path(args.data_path) / "test", transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    all_outputs, all_labels, all_slice_keys = evaluate_final_model(model, test_loader, device)
    with open(args.organ_mapping_path, "r") as f: organ_mapping = json.load(f)
    organ_names = [name for name, _ in sorted(organ_mapping.items(), key=lambda x: x[1])]
    
    plot_overall_metrics_and_cm(all_outputs, all_labels, args.output_dir)
    analyze_per_class_performance(all_outputs, all_labels, organ_names, args.output_dir)
    save_example_images(test_dataset, all_outputs, all_labels, all_slice_keys, organ_names, args.output_dir)
    
    logging.info(f"✅ All visualizations and analyses have been saved to: {args.output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detailed Visualization and Analysis for Linear Probing")
    parser.add_argument('--log_path', type=str, default='/vol/bitbucket/mz325/projects/dinov3-main/linear_probe.log')
    parser.add_argument('--data_path', type=str, default='/vol/bitbucket/mz325/totalseg_organ_recognition_data/')
    parser.add_argument('--pretrained_model_path', type=str, default='/vol/bitbucket/mz325/projects/dinov3-main/dinov3_vits16_pretrain_lvd1689m-08c60483.pth')
    parser.add_argument('--model_head_path', type=str, default='/vol/bitbucket/mz325/projects/dinov3-main/output_linear_probe/best_linear_probe_model.pth')
    parser.add_argument('--organ_mapping_path', type=str, default='/vol/bitbucket/mz325/totalseg_organ_recognition_data/organ_mapping.json')
    parser.add_argument('--output_dir', type=str, default='/vol/bitbucket/mz325/projects/dinov3-main/output_linear_probe/analysis_report')
    parser.add_argument('--batch_size', type=int, default=256, help='Batch size for evaluation.')
    args = parser.parse_args()
    main(args)


