#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
====================================================================
Training Trend Plotter for DINOv3 Projects
====================================================================

This script reads a training log file and generates plots for:
1.  Training and Validation Loss vs. Epoch
2.  Validation Metrics (Precision, Recall, F1, etc.) vs. Epoch
"""

import argparse
import logging
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def parse_log_file(log_file, task_type):
    """Parses the log file to extract training and validation data."""
    train_losses = []
    val_data = []

    # Regex to capture epoch, val loss, and all subsequent metrics
    val_pattern = re.compile(r"Epoch (\d+) Val Loss: ([\d\.]+)(.*)")
    train_pattern = re.compile(r"Epoch (\d+) Train Loss: ([\d\.]+)")

    with open(log_file, 'r') as f:
        for line in f:
            train_match = train_pattern.search(line)
            if train_match:
                epoch = int(train_match.group(1))
                loss = float(train_match.group(2))
                train_losses.append({'epoch': epoch, 'train_loss': loss})
                continue

            val_match = val_pattern.search(line)
            if val_match:
                epoch = int(val_match.group(1))
                val_loss = float(val_match.group(2))
                metrics_str = val_match.group(3)
                
                record = {'epoch': epoch, 'val_loss': val_loss}
                
                # Extract all key-value metrics from the rest of the string
                metric_pairs = re.findall(r"\|\s*([^:]+):\s*([\d\.]+)", metrics_str)
                for name, value in metric_pairs:
                    record[name.strip()] = float(value)
                
                val_data.append(record)

    train_df = pd.DataFrame(train_losses).set_index('epoch')
    val_df = pd.DataFrame(val_data).set_index('epoch')
    
    return train_df, val_df

def plot_loss_trends(train_df, val_df, save_path):
    """Plots training and validation loss."""
    if 'train_loss' not in train_df.columns or 'val_loss' not in val_df.columns:
        logger.warning("Loss data not found, skipping loss plot.")
        return

    plt.figure(figsize=(12, 7))
    plt.plot(train_df.index, train_df['train_loss'], 'o-', label='Training Loss', color='royalblue')
    plt.plot(val_df.index, val_df['val_loss'], 's-', label='Validation Loss', color='orangered')
    
    plt.title('Training and Validation Loss Trend', fontsize=16)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    logger.info(f"Saved loss trend plot to {save_path}")
    plt.close()

def plot_metrics_trends(val_df, save_path, task_type):
    """Plots key validation metrics."""
    
    if task_type == 'organ_recognition':
        metrics_to_plot = ['F1 (Micro)', 'F1 (Macro)', 'Precision (Micro)', 'Precision (Macro)', 'Recall (Micro)', 'Recall (Macro)']
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    else: # location_recognition
        metrics_to_plot = ['Accuracy', 'F1', 'Precision', 'Recall']
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

    plt.figure(figsize=(14, 8))
    
    for i, metric in enumerate(metrics_to_plot):
        if metric in val_df.columns:
            plt.plot(val_df.index, val_df[metric], 'o-', label=metric, color=colors[i])
            
    plt.title('Validation Metrics Trend', fontsize=16)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Score', fontsize=12)
    plt.legend(fontsize=10, loc='best')
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    logger.info(f"Saved metrics trend plot to {save_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Plot training trends from a log file.")
    parser.add_argument('--log_file', type=str, required=True, help='Path to the training log file.')
    parser.add_argument('--output_dir', type=str, required=True, help='Directory to save the plots.')
    parser.add_argument('--task_type', type=str, required=True, choices=['organ_recognition', 'location_recognition'])
    
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Parsing log file: {args.log_file}")
    train_df, val_df = parse_log_file(args.log_file, args.task_type)
    
    if not train_df.empty and not val_df.empty:
        plot_loss_trends(train_df, val_df, output_dir / 'training_loss_trend.png')
        plot_metrics_trends(val_df, output_dir / 'validation_metrics_trend.png', args.task_type)
        logger.info("Trend plotting complete.")
    else:
        logger.error("Could not parse any training or validation data from the log file. Please check the file content and format.")

if __name__ == "__main__":
    main()
