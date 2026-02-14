#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
====================================================================
Training Curves Visualization for Task 2 Linear Probe
Location Recognition
====================================================================

This script generates training and validation curves for:
- Loss (train and val)
- Accuracy (train and val)
- Precision (val)
- Recall (val)
- F1-Score (val)
"""

import argparse
import logging
from pathlib import Path
import re

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Set style
sns.set_style("whitegrid")
plt.rcParams['font.size'] = 10


def parse_log_file(log_file):
    """
    Extract training metrics from log file.
    
    Expected log format:
    Epoch 1 Train Loss: 0.1234
    Epoch 1 Val Loss: 0.5678 | Accuracy: 0.8900 | Precision: 0.8700 | Recall: 0.8900 | F1: 0.8800
    """
    train_losses = []
    val_losses = []
    val_accuracies = []
    val_precisions = []
    val_recalls = []
    val_f1s = []
    epochs = []
    
    logger.info(f"Parsing log file: {log_file}")
    
    with open(log_file, 'r') as f:
        content = f.read()
    
    # Parse train losses
    train_loss_pattern = r'Epoch (\d+) Train Loss: ([\d.]+)'
    train_matches = re.findall(train_loss_pattern, content)
    for epoch, loss in train_matches:
        train_losses.append(float(loss))
        if int(epoch) not in epochs:
            epochs.append(int(epoch))
    
    # Parse validation metrics
    val_pattern = r'Epoch (\d+) Val Loss: ([\d.]+).*?\| Accuracy: ([\d.]+).*?\| Precision: ([\d.]+).*?\| Recall: ([\d.]+).*?\| F1: ([\d.]+)'
    val_matches = re.findall(val_pattern, content)
    
    for epoch, loss, acc, prec, recall, f1 in val_matches:
        val_losses.append(float(loss))
        val_accuracies.append(float(acc))
        val_precisions.append(float(prec))
        val_recalls.append(float(recall))
        val_f1s.append(float(f1))
    
    logger.info(f"Parsed {len(train_losses)} train losses")
    logger.info(f"Parsed {len(val_losses)} validation metrics")
    
    return train_losses, val_losses, val_accuracies, val_precisions, val_recalls, val_f1s


def generate_training_curves(train_losses, val_losses, val_accuracies, 
                            val_precisions, val_recalls, val_f1s, output_dir):
    """Generate comprehensive training curves."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create figure with subplots
    fig = plt.figure(figsize=(18, 12))
    
    # Determine number of epochs
    num_epochs = len(train_losses)
    epochs = list(range(1, num_epochs + 1))
    val_epochs = list(range(1, len(val_losses) + 1))
    
    # 1. Loss curves
    ax1 = plt.subplot(2, 3, 1)
    ax1.plot(epochs, train_losses, 'o-', label='Train Loss', linewidth=2, markersize=4, color='#3498db')
    ax1.plot(val_epochs, val_losses, 's-', label='Val Loss', linewidth=2, markersize=4, color='#e74c3c')
    ax1.set_xlabel('Epoch', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Loss', fontsize=11, fontweight='bold')
    ax1.set_title('Training and Validation Loss', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=10, loc='best')
    ax1.grid(True, alpha=0.3, linestyle='--')
    
    # 2. Accuracy curve
    ax2 = plt.subplot(2, 3, 2)
    ax2.plot(val_epochs, val_accuracies, 'o-', label='Val Accuracy', linewidth=2.5, 
            markersize=5, color='#2ecc71')
    ax2.set_xlabel('Epoch', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Accuracy', fontsize=11, fontweight='bold')
    ax2.set_title('Validation Accuracy', fontsize=12, fontweight='bold')
    ax2.set_ylim([0, 1.0])
    ax2.legend(fontsize=10, loc='best')
    ax2.grid(True, alpha=0.3, linestyle='--')
    
    # Add best accuracy marker
    if val_accuracies:
        best_acc_idx = np.argmax(val_accuracies)
        ax2.plot(val_epochs[best_acc_idx], val_accuracies[best_acc_idx], 'r*', 
                markersize=15, label=f'Best: {val_accuracies[best_acc_idx]:.4f}')
        ax2.legend(fontsize=10, loc='best')
    
    # 3. Precision curve
    ax3 = plt.subplot(2, 3, 3)
    ax3.plot(val_epochs, val_precisions, 'o-', label='Val Precision', linewidth=2.5, 
            markersize=5, color='#f39c12')
    ax3.set_xlabel('Epoch', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Precision', fontsize=11, fontweight='bold')
    ax3.set_title('Validation Precision', fontsize=12, fontweight='bold')
    ax3.set_ylim([0, 1.0])
    ax3.legend(fontsize=10, loc='best')
    ax3.grid(True, alpha=0.3, linestyle='--')
    
    # 4. Recall curve
    ax4 = plt.subplot(2, 3, 4)
    ax4.plot(val_epochs, val_recalls, 'o-', label='Val Recall', linewidth=2.5, 
            markersize=5, color='#9b59b6')
    ax4.set_xlabel('Epoch', fontsize=11, fontweight='bold')
    ax4.set_ylabel('Recall', fontsize=11, fontweight='bold')
    ax4.set_title('Validation Recall', fontsize=12, fontweight='bold')
    ax4.set_ylim([0, 1.0])
    ax4.legend(fontsize=10, loc='best')
    ax4.grid(True, alpha=0.3, linestyle='--')
    
    # 5. F1-Score curve
    ax5 = plt.subplot(2, 3, 5)
    ax5.plot(val_epochs, val_f1s, 'o-', label='Val F1-Score', linewidth=2.5, 
            markersize=5, color='#1abc9c')
    ax5.set_xlabel('Epoch', fontsize=11, fontweight='bold')
    ax5.set_ylabel('F1-Score', fontsize=11, fontweight='bold')
    ax5.set_title('Validation F1-Score', fontsize=12, fontweight='bold')
    ax5.set_ylim([0, 1.0])
    ax5.legend(fontsize=10, loc='best')
    ax5.grid(True, alpha=0.3, linestyle='--')
    
    # 6. All metrics together
    ax6 = plt.subplot(2, 3, 6)
    ax6.plot(val_epochs, val_accuracies, 'o-', label='Accuracy', linewidth=2, markersize=4)
    ax6.plot(val_epochs, val_precisions, 's-', label='Precision', linewidth=2, markersize=4)
    ax6.plot(val_epochs, val_recalls, '^-', label='Recall', linewidth=2, markersize=4)
    ax6.plot(val_epochs, val_f1s, 'd-', label='F1-Score', linewidth=2, markersize=4)
    ax6.set_xlabel('Epoch', fontsize=11, fontweight='bold')
    ax6.set_ylabel('Score', fontsize=11, fontweight='bold')
    ax6.set_title('All Validation Metrics', fontsize=12, fontweight='bold')
    ax6.set_ylim([0, 1.0])
    ax6.legend(fontsize=9, loc='best')
    ax6.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    
    curves_path = output_dir / "training_curves_comprehensive.png"
    plt.savefig(curves_path, dpi=300, bbox_inches='tight')
    logger.info(f"Comprehensive training curves saved to {curves_path}")
    plt.close()
    
    # Generate individual high-resolution plots
    _generate_individual_plots(train_losses, val_losses, val_accuracies, 
                              val_precisions, val_recalls, val_f1s, output_dir)


def _generate_individual_plots(train_losses, val_losses, val_accuracies, 
                               val_precisions, val_recalls, val_f1s, output_dir):
    """Generate individual high-resolution plots for each metric."""
    
    num_epochs = len(train_losses)
    epochs = list(range(1, num_epochs + 1))
    val_epochs = list(range(1, len(val_losses) + 1))
    
    # Loss plot
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, train_losses, 'o-', label='Train Loss', linewidth=2.5, markersize=5, color='#3498db')
    ax.plot(val_epochs, val_losses, 's-', label='Val Loss', linewidth=2.5, markersize=5, color='#e74c3c')
    ax.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax.set_ylabel('Loss', fontsize=12, fontweight='bold')
    ax.set_title('Training and Validation Loss (Linear Probe)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(output_dir / "loss_curve.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # Accuracy plot
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(val_epochs, val_accuracies, 'o-', label='Accuracy', linewidth=2.5, markersize=5, color='#2ecc71')
    ax.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    ax.set_title('Validation Accuracy (Linear Probe)', fontsize=14, fontweight='bold')
    ax.set_ylim([0, 1.0])
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(output_dir / "accuracy_curve.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # Precision plot
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(val_epochs, val_precisions, 'o-', label='Precision', linewidth=2.5, markersize=5, color='#f39c12')
    ax.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax.set_ylabel('Precision', fontsize=12, fontweight='bold')
    ax.set_title('Validation Precision (Linear Probe)', fontsize=14, fontweight='bold')
    ax.set_ylim([0, 1.0])
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(output_dir / "precision_curve.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # Recall plot
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(val_epochs, val_recalls, 'o-', label='Recall', linewidth=2.5, markersize=5, color='#9b59b6')
    ax.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax.set_ylabel('Recall', fontsize=12, fontweight='bold')
    ax.set_title('Validation Recall (Linear Probe)', fontsize=14, fontweight='bold')
    ax.set_ylim([0, 1.0])
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(output_dir / "recall_curve.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # F1-Score plot
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(val_epochs, val_f1s, 'o-', label='F1-Score', linewidth=2.5, markersize=5, color='#1abc9c')
    ax.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax.set_ylabel('F1-Score', fontsize=12, fontweight='bold')
    ax.set_title('Validation F1-Score (Linear Probe)', fontsize=14, fontweight='bold')
    ax.set_ylim([0, 1.0])
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(output_dir / "f1_curve.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info("Individual metric plots saved")


def print_training_summary(train_losses, val_losses, val_accuracies, 
                          val_precisions, val_recalls, val_f1s):
    """Print training summary statistics."""
    logger.info("\n" + "="*80)
    logger.info("TRAINING SUMMARY - LINEAR PROBE")
    logger.info("="*80)
    logger.info(f"Total Epochs: {len(train_losses)}")
    logger.info(f"\nTrain Loss:")
    logger.info(f"  Initial: {train_losses[0]:.6f}")
    logger.info(f"  Final:   {train_losses[-1]:.6f}")
    logger.info(f"  Best:    {min(train_losses):.6f}")
    
    logger.info(f"\nValidation Loss:")
    logger.info(f"  Initial: {val_losses[0]:.6f}")
    logger.info(f"  Final:   {val_losses[-1]:.6f}")
    logger.info(f"  Best:    {min(val_losses):.6f} (Epoch {np.argmin(val_losses) + 1})")
    
    logger.info(f"\nValidation Accuracy:")
    logger.info(f"  Initial: {val_accuracies[0]:.4f}")
    logger.info(f"  Final:   {val_accuracies[-1]:.4f}")
    logger.info(f"  Best:    {max(val_accuracies):.4f} (Epoch {np.argmax(val_accuracies) + 1})")
    
    logger.info(f"\nValidation Precision:")
    logger.info(f"  Initial: {val_precisions[0]:.4f}")
    logger.info(f"  Final:   {val_precisions[-1]:.4f}")
    logger.info(f"  Best:    {max(val_precisions):.4f} (Epoch {np.argmax(val_precisions) + 1})")
    
    logger.info(f"\nValidation Recall:")
    logger.info(f"  Initial: {val_recalls[0]:.4f}")
    logger.info(f"  Final:   {val_recalls[-1]:.4f}")
    logger.info(f"  Best:    {max(val_recalls):.4f} (Epoch {np.argmax(val_recalls) + 1})")
    
    logger.info(f"\nValidation F1-Score:")
    logger.info(f"  Initial: {val_f1s[0]:.4f}")
    logger.info(f"  Final:   {val_f1s[-1]:.4f}")
    logger.info(f"  Best:    {max(val_f1s):.4f} (Epoch {np.argmax(val_f1s) + 1})")
    
    logger.info("="*80)


def main(args):
    """Main function."""
    log_file = Path(args.log_file)
    
    if not log_file.exists():
        logger.error(f"Log file not found: {log_file}")
        return
    
    # Parse log file
    train_losses, val_losses, val_accuracies, val_precisions, val_recalls, val_f1s = parse_log_file(log_file)
    
    if not train_losses or not val_losses:
        logger.error("Could not parse training metrics from log file")
        return
    
    # Generate curves
    generate_training_curves(train_losses, val_losses, val_accuracies, 
                            val_precisions, val_recalls, val_f1s, args.output_dir)
    
    # Print summary
    print_training_summary(train_losses, val_losses, val_accuracies, 
                         val_precisions, val_recalls, val_f1s)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate comprehensive training curves for Task 2 Linear Probe"
    )
    
    parser.add_argument(
        '--log_file',
        type=str,
        default='/vol/bitbucket/mz325/projects/dinov3-main/location_linear_probe.log',
        help='Path to training log file'
    )
    
    parser.add_argument(
        '--output_dir',
        type=str,
        default='/vol/bitbucket/mz325/projects/dinov3-main/analysis_reports/task2_location_recognition_linear_probe',
        help='Output directory for visualizations'
    )
    
    args = parser.parse_args()
    main(args)