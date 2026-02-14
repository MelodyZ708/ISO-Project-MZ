#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
A robust script to parse training logs and plot metric trends.
This script is designed to be run independently to analyze any training log file.
"""

import argparse
import logging
import os
import re
import matplotlib.pyplot as plt

# --- Setup ---
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def parse_log(log_path):
    """
    Parses a log file to extract training and validation metrics for each epoch.
    This version is more robust to variations in log format.
    """
    logging.info(f"Attempting to parse log file: {log_path}")

    # Regex patterns to find the relevant lines and extract numbers
    # This pattern is more flexible and looks for key phrases.
    train_loss_regex = re.compile(r"Epoch\s+(\d+)\s+Train Loss:\s+([\d\.]+)")
    val_metrics_regex = re.compile(
        r"Epoch\s+(\d+)\s+Val Loss:\s+([\d\.]+).*?"
        r"Precision \(Micro\):\s+([\d\.]+).*?"
        r"Recall \(Micro\):\s+([\d\.]+)"
    )

    history = {
        'epochs': [],
        'train_loss': {},
        'val_loss': {},
        'precision_micro': {},
        'recall_micro': {}
    }

    try:
        with open(log_path, 'r') as f:
            for line in f:
                # Search for training loss
                train_match = train_loss_regex.search(line)
                if train_match:
                    epoch = int(train_match.group(1))
                    loss = float(train_match.group(2))
                    history['train_loss'][epoch] = loss
                    if epoch not in history['epochs']:
                        history['epochs'].append(epoch)
                    continue

                # Search for validation metrics
                val_match = val_metrics_regex.search(line)
                if val_match:
                    epoch = int(val_match.group(1))
                    val_loss = float(val_match.group(2))
                    precision = float(val_match.group(3))
                    recall = float(val_match.group(4))
                    
                    history['val_loss'][epoch] = val_loss
                    history['precision_micro'][epoch] = precision
                    history['recall_micro'][epoch] = recall
                    if epoch not in history['epochs']:
                        history['epochs'].append(epoch)

    except FileNotFoundError:
        logging.error(f"Error: Log file not found at '{log_path}'")
        return None

    # Sort epochs and create ordered lists of metrics
    history['epochs'].sort()
    
    ordered_history = {
        'epochs': history['epochs'],
        'train_loss': [history['train_loss'].get(e) for e in history['epochs']],
        'val_loss': [history['val_loss'].get(e) for e in history['epochs']],
        'precision_micro': [history['precision_micro'].get(e) for e in history['epochs']],
        'recall_micro': [history['recall_micro'].get(e) for e in history['epochs']],
    }
    
    # Filter out epochs where validation data might be missing
    num_epochs = len(ordered_history['epochs'])
    logging.info(f"Successfully parsed data for {num_epochs} epochs.")
    if num_epochs == 0:
        logging.warning("No epoch data was found. Please check the log file format and path.")
        return None

    return ordered_history

def plot_trends(history, output_dir):
    """Plots and saves the parsed metric trends."""
    if not history:
        return

    os.makedirs(output_dir, exist_ok=True)
    epochs = history['epochs']

    # 1. Plot Loss Trends
    plt.figure(figsize=(12, 6))
    plt.plot(epochs, history['train_loss'], 'o-', label='Training Loss', color='royalblue')
    plt.plot(epochs, history['val_loss'], 's-', label='Validation Loss', color='orangered')
    plt.title('Training and Validation Loss Trend', fontsize=16)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    
    save_path = os.path.join(output_dir, 'trend_loss.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    logging.info(f"Loss trend plot saved to: {save_path}")

    # 2. Plot Precision and Recall Trends
    plt.figure(figsize=(12, 6))
    plt.plot(epochs, history['precision_micro'], 'o-', label='Validation Precision (Micro)', color='forestgreen')
    plt.plot(epochs, history['recall_micro'], 's-', label='Validation Recall (Micro)', color='purple')
    plt.title('Validation Precision and Recall Trend', fontsize=16)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Score', fontsize=12)
    plt.ylim(0, 1.0)
    plt.legend(fontsize=12)
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)

    save_path = os.path.join(output_dir, 'trend_precision_recall.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    logging.info(f"Precision-Recall trend plot saved to: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Parse a training log and plot metric trends.")
    parser.add_argument('--log_path', type=str, required=True,
                        help='Path to the training log file (e.g., linear_probe.log or training.log).')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Directory to save the output plots.')
    args = parser.parse_args()

    history = parse_log(args.log_path)
    if history:
        plot_trends(history, args.output_dir)
        logging.info("✅ Trend plots generated successfully.")

if __name__ == "__main__":
    main()
