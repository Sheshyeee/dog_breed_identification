import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict, List, Tuple, Optional
import pandas as pd
import torch
from PIL import Image
import cv2
import os

def plot_training_history(
    history: Dict[str, List[float]],
    figsize: Tuple[int, int] = (15, 10)
) -> plt.Figure:
    """
    Plot training history (loss and accuracy curves)
    
    Args:
        history: Dictionary with training history
        figsize: Figure size
    
    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    
    # Plot training and validation loss
    epochs = range(1, len(history['train_loss']) + 1)
    
    axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
    axes[0, 0].plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    axes[0, 0].set_xlabel('Epochs')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot training and validation accuracy
    axes[0, 1].plot(epochs, history['train_accuracy'], 'b-', label='Training Accuracy', linewidth=2)
    axes[0, 1].plot(epochs, history['val_accuracy'], 'r-', label='Validation Accuracy', linewidth=2)
    axes[0, 1].set_xlabel('Epochs')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].set_title('Training and Validation Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot learning rate
    if 'learning_rates' in history:
        axes[1, 0].plot(epochs, history['learning_rates'], 'g-', linewidth=2)
        axes[1, 0].set_xlabel('Epochs')
        axes[1, 0].set_ylabel('Learning Rate')
        axes[1, 0].set_title('Learning Rate Schedule')
        axes[1, 0].set_yscale('log')
        axes[1, 0].grid(True, alpha=0.3)
    
    # Plot loss difference (train - val)
    loss_diff = np.array(history['train_loss']) - np.array(history['val_loss'])
    axes[1, 1].plot(epochs, loss_diff, 'purple', linewidth=2)
    axes[1, 1].axhline(y=0, color='k', linestyle='--', alpha=0.5)
    axes[1, 1].fill_between(epochs, 0, loss_diff, where=(loss_diff > 0), 
                           color='green', alpha=0.3, label='Train > Val')
    axes[1, 1].fill_between(epochs, 0, loss_diff, where=(loss_diff < 0), 
                           color='red', alpha=0.3, label='Train < Val')
    axes[1, 1].set_xlabel('Epochs')
    axes[1, 1].set_ylabel('Loss Difference')
    axes[1, 1].set_title('Train vs Validation Loss Difference')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def visualize_data_distribution(
    data_dir: str,
    top_n: Optional[int] = None,
    figsize: Tuple[int, int] = (15, 8)
) -> plt.Figure:
    """
    Visualize distribution of images across classes
    
    Args:
        data_dir: Directory with class folders
        top_n: Show only top N classes (None for all)
        figsize: Figure size
    
    Returns:
        Matplotlib figure
    """
    # Count images per class
    class_counts = {}
    
    for class_name in os.listdir(data_dir):
        class_dir = os.path.join(data_dir, class_name)
        if os.path.isdir(class_dir):
            num_images = len([
                f for f in os.listdir(class_dir)
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))
            ])
            class_counts[class_name] = num_images
    
    # Sort by count
    sorted_counts = dict(sorted(class_counts.items(), key=lambda x: x[1], reverse=True))
    
    if top_n:
        sorted_counts = dict(list(sorted_counts.items())[:top_n])
    
    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Bar plot
    classes = list(sorted_counts.keys())
    counts = list(sorted_counts.values())
    
    axes[0].barh(range(len(classes)), counts)
    axes[0].set_yticks(range(len(classes)))
    axes[0].set_yticklabels(classes)
    axes[0].invert_yaxis()
    axes[0].set_xlabel('Number of Images')
    axes[0].set_title('Image Distribution by Class')
    
    # Pie chart (for top 10)
    top_n_pie = min(10, len(classes))
    pie_counts = counts[:top_n_pie]
    pie_classes = classes[:top_n_pie]
    
    if sum(counts[top_n_pie:]) > 0:
        pie_counts.append(sum(counts[top_n_pie:]))
        pie_classes.append('Other')
    
    axes[1].pie(pie_counts, labels=pie_classes, autopct='%1.1f%%', startangle=90)
    axes[1].axis('equal')
    axes[1].set_title(f'Top {top_n_pie} Classes Distribution')
    
    plt.tight_layout()
    
    # Print statistics
    print(f"Total classes: {len(class_counts)}")
    print(f"Total images: {sum(class_counts.values())}")
    print(f"Average images per class: {sum(class_counts.values()) / len(class_counts):.1f}")
    print(f"Min images in a class: {min(class_counts.values())}")
    print(f"Max images in a class: {max(class_counts.values())}")
    
    return fig

def visualize_sample_images(
    data_dir: str,
    n_classes: int = 5,
    n_samples: int = 5,
    figsize: Tuple[int, int] = (15, 12)
) -> plt.Figure:
    """
    Visualize sample images from each class
    
    Args:
        data_dir: Directory with class folders
        n_classes: Number of classes to show
        n_samples: Number of samples per class
        figsize: Figure size
    
    Returns:
        Matplotlib figure
    """
    # Get class folders
    class_folders = [
        f for f in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, f))
    ]
    
    if n_classes > len(class_folders):
        n_classes = len(class_folders)
    
    # Select classes (first n_classes alphabetically)
    selected_classes = sorted(class_folders)[:n_classes]
    
    # Create figure
    fig, axes = plt.subplots(n_classes, n_samples, figsize=figsize)
    
    if n_classes == 1:
        axes = axes.reshape(1, -1)
    
    for i, class_name in enumerate(selected_classes):
        class_dir = os.path.join(data_dir, class_name)
        
        # Get image files
        image_files = [
            f for f in os.listdir(class_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ]
        
        if len(image_files) < n_samples:
            n_samples_class = len(image_files)
        else:
            n_samples_class = n_samples
        
        # Randomly select samples
        selected_images = np.random.choice(image_files, n_samples_class, replace=False)
        
        for j, img_file in enumerate(selected_images):
            img_path = os.path.join(class_dir, img_file)
            
            try:
                # Load and display image
                img = Image.open(img_path)
                axes[i, j].imshow(img)
                axes[i, j].axis('off')
                
                # Add class label to first image in row
                if j == 0:
                    axes[i, j].set_ylabel(class_name, rotation=0, ha='right', va='center', fontsize=10)
            
            except Exception as e:
                print(f"Error loading {img_path}: {e}")
                axes[i, j].text(0.5, 0.5, 'Error', ha='center', va='center')
                axes[i, j].axis('off')
    
    plt.suptitle(f'Sample Images from {n_classes} Classes', fontsize=16)
    plt.tight_layout()
    
    return fig

def visualize_feature_maps(
    feature_maps: np.ndarray,
    n_maps: int = 16,
    figsize: Tuple[int, int] = (15, 10)
) -> plt.Figure:
    """
    Visualize feature maps from a convolutional layer
    
    Args:
        feature_maps: Feature maps tensor [channels, height, width]
        n_maps: Number of feature maps to display
        figsize: Figure size
    
    Returns:
        Matplotlib figure
    """
    # Get number of channels
    n_channels = feature_maps.shape[0]
    n_maps = min(n_maps, n_channels)
    
    # Select feature maps to display
    indices = np.linspace(0, n_channels - 1, n_maps, dtype=int)
    
    # Create figure
    fig, axes = plt.subplots(4, 4, figsize=figsize)
    axes = axes.flatten()
    
    for i, idx in enumerate(indices):
        if i >= len(axes):
            break
        
        # Get feature map
        fm = feature_maps[idx]
        
        # Normalize for visualization
        fm_normalized = (fm - fm.min()) / (fm.max() - fm.min() + 1e-8)
        
        # Display
        axes[i].imshow(fm_normalized, cmap='viridis')
        axes[i].set_title(f'Channel {idx}')
        axes[i].axis('off')
    
    # Hide unused subplots
    for i in range(len(indices), len(axes)):
        axes[i].axis('off')
    
    plt.suptitle('Feature Maps Visualization', fontsize=16)
    plt.tight_layout()
    
    return fig

def plot_grad_cam(
    image: np.ndarray,
    model,
    target_layer,
    target_class: Optional[int] = None,
    figsize: Tuple[int, int] = (15, 5)
) -> plt.Figure:
    """
    Plot Grad-CAM visualization
    
    Args:
        image: Input image
        model: PyTorch model
        target_layer: Target layer for Grad-CAM
        target_class: Target class index (None for predicted class)
        figsize: Figure size
    
    Returns:
        Matplotlib figure
    """
    try:
        from gradcam import GradCAM
        from gradcam.utils import visualize_cam
    except ImportError:
        print("Grad-CAM not installed. Install with: pip install grad-cam")
        return None
    
    # Create Grad-CAM
    cam = GradCAM(model, target_layer)
    
    # Prepare image
    if len(image.shape) == 2:
        image = np.stack([image] * 3, axis=-1)
    
    # Get CAM
    mask, prediction = cam(image, target_class)
    
    # Visualize
    heatmap, result = visualize_cam(mask, image)
    
    # Create figure
    fig, axes = plt.subplots(1, 4, figsize=figsize)
    
    # Original image
    axes[0].imshow(image)
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # Heatmap
    axes[1].imshow(heatmap)
    axes[1].set_title('Grad-CAM Heatmap')
    axes[1].axis('off')
    
    # Overlay
    axes[2].imshow(result)
    axes[2].set_title('Overlay')
    axes[2].axis('off')
    
    # Combined
    axes[3].imshow(image, alpha=0.5)
    axes[3].imshow(heatmap, alpha=0.5, cmap='jet')
    axes[3].set_title('Combined')
    axes[3].axis('off')
    
    plt.suptitle(f'Grad-CAM Visualization (Predicted: {prediction})', fontsize=14)
    plt.tight_layout()
    
    return fig

def visualize_prediction_results(
    images: List[np.ndarray],
    true_labels: List[str],
    pred_labels: List[str],
    probabilities: List[List[float]],
    class_names: List[str],
    n_samples: int = 10,
    figsize: Tuple[int, int] = (20, 15)
) -> plt.Figure:
    """
    Visualize prediction results
    
    Args:
        images: List of images
        true_labels: List of true labels
        pred_labels: List of predicted labels
        probabilities: List of probability vectors
        class_names: List of class names
        n_samples: Number of samples to display
        figsize: Figure size
    
    Returns:
        Matplotlib figure
    """
    n_samples = min(n_samples, len(images))
    
    # Create figure
    fig, axes = plt.subplots(n_samples, 2, figsize=figsize)
    
    if n_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(n_samples):
        # Display image
        axes[i, 0].imshow(images[i])
        axes[i, 0].axis('off')
        
        # Add title with true and predicted labels
        correct = true_labels[i] == pred_labels[i]
        color = 'green' if correct else 'red'
        axes[i, 0].set_title(f'True: {true_labels[i]}\nPred: {pred_labels[i]}', 
                           color=color, fontsize=10)
        
        # Create bar plot of top probabilities
        probs = probabilities[i]
        top_n = min(5, len(probs))
        
        # Get indices of top probabilities
        top_indices = np.argsort(probs)[-top_n:][::-1]
        top_probs = [probs[idx] for idx in top_indices]
        top_classes = [class_names[idx] for idx in top_indices]
        
        # Highlight true class
        bar_colors = []
        for class_name in top_classes:
            if class_name == true_labels[i]:
                bar_colors.append('green')
            elif class_name == pred_labels[i]:
                bar_colors.append('red')
            else:
                bar_colors.append('blue')
        
        # Create bar plot
        bars = axes[i, 1].barh(range(top_n), top_probs, color=bar_colors)
        axes[i, 1].set_yticks(range(top_n))
        axes[i, 1].set_yticklabels(top_classes, fontsize=9)
        axes[i, 1].invert_yaxis()
        axes[i, 1].set_xlim([0, 1])
        axes[i, 1].set_xlabel('Probability')
        
        # Add probability values
        for j, (bar, prob) in enumerate(zip(bars, top_probs)):
            axes[i, 1].text(prob + 0.01, bar.get_y() + bar.get_height()/2, 
                          f'{prob:.3f}', va='center', fontsize=8)
    
    plt.suptitle('Prediction Results Visualization', fontsize=16)
    plt.tight_layout()
    
    return fig

def create_training_report(
    history: Dict[str, List[float]],
    metrics: Dict[str, float],
    save_path: str = './training_report.png'
) -> None:
    """
    Create comprehensive training report
    
    Args:
        history: Training history
        metrics: Evaluation metrics
        save_path: Path to save report
    """
    fig = plt.figure(figsize=(20, 15))
    
    # Create grid
    gs = fig.add_gridspec(3, 3)
    
    # Plot 1: Loss curves
    ax1 = fig.add_subplot(gs[0, 0])
    epochs = range(1, len(history['train_loss']) + 1)
    ax1.plot(epochs, history['train_loss'], 'b-', label='Train', linewidth=2)
    ax1.plot(epochs, history['val_loss'], 'r-', label='Val', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Loss Curves')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Accuracy curves
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(epochs, history['train_accuracy'], 'b-', label='Train', linewidth=2)
    ax2.plot(epochs, history['val_accuracy'], 'r-', label='Val', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Accuracy Curves')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Learning rate
    if 'learning_rates' in history:
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.plot(epochs, history['learning_rates'], 'g-', linewidth=2)
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Learning Rate')
        ax3.set_title('Learning Rate Schedule')
        ax3.set_yscale('log')
        ax3.grid(True, alpha=0.3)
    
    # Plot 4: Metrics table
    ax4 = fig.add_subplot(gs[1, :])
    ax4.axis('tight')
    ax4.axis('off')
    
    # Create metrics table
    metric_names = list(metrics.keys())
    metric_values = [f'{v:.4f}' if isinstance(v, float) else str(v) for v in metrics.values()]
    
    table_data = [[name, value] for name, value in zip(metric_names, metric_values)]
    table = ax4.table(cellText=table_data, colLabels=['Metric', 'Value'], 
                     loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    ax4.set_title('Model Metrics', fontsize=14)
    
    # Plot 5: Best epoch marker
    ax5 = fig.add_subplot(gs[2, 0])
    best_epoch = np.argmin(history['val_loss']) + 1
    ax5.plot(epochs, history['val_loss'], 'r-', linewidth=2)
    ax5.axvline(x=best_epoch, color='k', linestyle='--', alpha=0.5)
    ax5.plot(best_epoch, history['val_loss'][best_epoch-1], 'ro', markersize=10)
    ax5.set_xlabel('Epoch')
    ax5.set_ylabel('Validation Loss')
    ax5.set_title(f'Best Epoch: {best_epoch}')
    ax5.grid(True, alpha=0.3)
    
    # Plot 6: Final accuracy
    ax6 = fig.add_subplot(gs[2, 1])
    final_train_acc = history['train_accuracy'][-1]
    final_val_acc = history['val_accuracy'][-1]
    
    bars = ax6.bar(['Train', 'Validation'], [final_train_acc, final_val_acc], 
                   color=['blue', 'red'])
    ax6.set_ylabel('Accuracy (%)')
    ax6.set_title(f'Final Accuracy\nTrain: {final_train_acc:.2f}%, Val: {final_val_acc:.2f}%')
    ax6.set_ylim([0, 100])
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax6.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{height:.2f}%', ha='center', va='bottom')
    
    # Plot 7: Training summary text
    ax7 = fig.add_subplot(gs[2, 2])
    ax7.axis('off')
    
    summary_text = f"""
    Training Summary:
    • Total Epochs: {len(epochs)}
    • Best Validation Loss: {min(history['val_loss']):.4f}
    • Best Validation Accuracy: {max(history['val_accuracy']):.2f}%
    • Final Train Accuracy: {final_train_acc:.2f}%
    • Final Val Accuracy: {final_val_acc:.2f}%
    • Overfitting: {'Yes' if final_train_acc - final_val_acc > 5 else 'No'}
    """
    
    ax7.text(0.1, 0.5, summary_text, fontsize=11, va='center')
    
    plt.suptitle('Training Report', fontsize=16, y=0.98)
    plt.tight_layout()
    
    # Save figure
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Training report saved to {save_path}")
    
    return fig