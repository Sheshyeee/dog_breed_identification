import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    roc_curve, auc, precision_recall_curve, average_precision_score
)
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Union
import pandas as pd
import torch
import torch.nn.functional as F

def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    average: str = 'macro'
) -> Dict[str, float]:
    """
    Calculate classification metrics
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_prob: Predicted probabilities (for ROC-AUC)
        average: Averaging method for multi-class metrics
    
    Returns:
        Dictionary of metrics
    """
    metrics = {}
    
    # Basic metrics
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    metrics['precision'] = precision_score(y_true, y_pred, average=average, zero_division=0)
    metrics['recall'] = recall_score(y_true, y_pred, average=average, zero_division=0)
    metrics['f1_score'] = f1_score(y_true, y_pred, average=average, zero_division=0)
    
    # ROC-AUC if probabilities provided
    if y_prob is not None:
        try:
            if len(np.unique(y_true)) > 2:  # Multi-class
                metrics['roc_auc'] = roc_auc_score(
                    y_true, y_prob, multi_class='ovr', average=average
                )
            else:  # Binary
                metrics['roc_auc'] = roc_auc_score(y_true, y_prob[:, 1])
        except:
            metrics['roc_auc'] = 0.0
    
    # Average Precision
    if y_prob is not None:
        try:
            metrics['average_precision'] = average_precision_score(
                y_true, y_prob, average=average
            )
        except:
            metrics['average_precision'] = 0.0
    
    return metrics

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None,
    normalize: bool = True,
    cmap: str = 'Blues',
    figsize: Tuple[int, int] = (12, 10)
) -> plt.Figure:
    """
    Plot confusion matrix
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
        normalize: Whether to normalize the confusion matrix
        cmap: Colormap for the plot
        figsize: Figure size
    
    Returns:
        Matplotlib figure
    """
    # Calculate confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot heatmap
    im = ax.imshow(cm, interpolation='nearest', cmap=cmap)
    ax.figure.colorbar(im, ax=ax)
    
    # Set labels
    if class_names is None:
        class_names = [f'Class {i}' for i in range(len(cm))]
    
    # Set ticks
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel='True label',
        xlabel='Predicted label'
    )
    
    # Rotate tick labels
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    # Add text annotations
    fmt = '.2f' if normalize else 'd'
    thresh = cm.max() / 2.
    
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, format(cm[i, j], fmt),
                   ha="center", va="center",
                   color="white" if cm[i, j] > thresh else "black")
    
    ax.set_title('Confusion Matrix' + (' (Normalized)' if normalize else ''))
    fig.tight_layout()
    
    return fig

def plot_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Optional[List[str]] = None,
    figsize: Tuple[int, int] = (10, 8)
) -> plt.Figure:
    """
    Plot ROC curves for multi-class classification
    
    Args:
        y_true: True labels
        y_prob: Predicted probabilities
        class_names: List of class names
        figsize: Figure size
    
    Returns:
        Matplotlib figure
    """
    n_classes = y_prob.shape[1]
    
    if class_names is None:
        class_names = [f'Class {i}' for i in range(n_classes)]
    
    # Binarize labels for One-vs-Rest ROC
    from sklearn.preprocessing import label_binarize
    y_true_bin = label_binarize(y_true, classes=range(n_classes))
    
    # Compute ROC curve and ROC area for each class
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    
    # Compute micro-average ROC curve and ROC area
    fpr["micro"], tpr["micro"], _ = roc_curve(y_true_bin.ravel(), y_prob.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot ROC curves
    colors = plt.cm.rainbow(np.linspace(0, 1, n_classes))
    
    for i, color in zip(range(n_classes), colors):
        ax.plot(fpr[i], tpr[i], color=color, lw=2,
                label=f'{class_names[i]} (AUC = {roc_auc[i]:.2f})')
    
    # Plot micro-average ROC
    ax.plot(fpr["micro"], tpr["micro"],
            label=f'Micro-average (AUC = {roc_auc["micro"]:.2f})',
            color='deeppink', linestyle=':', linewidth=4)
    
    # Plot random guessing line
    ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Guessing')
    
    # Set labels and title
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curves (One-vs-Rest)')
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    
    return fig

def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Optional[List[str]] = None,
    figsize: Tuple[int, int] = (10, 8)
) -> plt.Figure:
    """
    Plot Precision-Recall curves
    
    Args:
        y_true: True labels
        y_prob: Predicted probabilities
        class_names: List of class names
        figsize: Figure size
    
    Returns:
        Matplotlib figure
    """
    n_classes = y_prob.shape[1]
    
    if class_names is None:
        class_names = [f'Class {i}' for i in range(n_classes)]
    
    # Binarize labels
    from sklearn.preprocessing import label_binarize
    y_true_bin = label_binarize(y_true, classes=range(n_classes))
    
    # For each class
    precision = dict()
    recall = dict()
    average_precision = dict()
    
    for i in range(n_classes):
        precision[i], recall[i], _ = precision_recall_curve(y_true_bin[:, i], y_prob[:, i])
        average_precision[i] = average_precision_score(y_true_bin[:, i], y_prob[:, i])
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot precision-recall curves
    colors = plt.cm.rainbow(np.linspace(0, 1, n_classes))
    
    for i, color in zip(range(n_classes), colors):
        ax.plot(recall[i], precision[i], color=color, lw=2,
                label=f'{class_names[i]} (AP = {average_precision[i]:.2f})')
    
    # Set labels and title
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('Precision-Recall Curves')
    ax.legend(loc="lower left")
    ax.grid(True, alpha=0.3)
    
    return fig

def calculate_class_wise_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Calculate metrics for each class
    
    Returns:
        DataFrame with metrics per class
    """
    from sklearn.metrics import precision_recall_fscore_support
    
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    
    accuracy_per_class = []
    for i in range(len(precision)):
        class_mask = y_true == i
        if class_mask.any():
            class_acc = accuracy_score(y_true[class_mask], y_pred[class_mask])
        else:
            class_acc = 0.0
        accuracy_per_class.append(class_acc)
    
    if class_names is None:
        class_names = [f'Class {i}' for i in range(len(precision))]
    
    results = pd.DataFrame({
        'Class': class_names,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'Accuracy': accuracy_per_class,
        'Support': support
    })
    
    return results

def plot_top_k_accuracy(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    max_k: int = 10,
    figsize: Tuple[int, int] = (10, 6)
) -> plt.Figure:
    """
    Plot top-k accuracy
    
    Args:
        y_true: True labels
        y_prob: Predicted probabilities
        max_k: Maximum k for top-k accuracy
        figsize: Figure size
    
    Returns:
        Matplotlib figure
    """
    from sklearn.preprocessing import LabelEncoder
    
    # Encode labels if they're strings
    if y_true.dtype == object:
        le = LabelEncoder()
        y_true_encoded = le.fit_transform(y_true)
    else:
        y_true_encoded = y_true
    
    # Calculate top-k accuracy for different k values
    top_k_accuracies = []
    k_values = list(range(1, min(max_k + 1, y_prob.shape[1] + 1)))
    
    for k in k_values:
        # Get top k predictions
        top_k_preds = np.argsort(y_prob, axis=1)[:, -k:]
        
        # Check if true label is in top k predictions
        correct = 0
        for i in range(len(y_true_encoded)):
            if y_true_encoded[i] in top_k_preds[i]:
                correct += 1
        
        accuracy = correct / len(y_true_encoded)
        top_k_accuracies.append(accuracy)
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    ax.plot(k_values, top_k_accuracies, marker='o', linewidth=2, markersize=8)
    ax.set_xlabel('k (Top-k)')
    ax.set_ylabel('Accuracy')
    ax.set_title('Top-k Accuracy')
    ax.grid(True, alpha=0.3)
    ax.set_xticks(k_values)
    ax.set_ylim([0, 1.05])
    
    # Add value labels on points
    for k, acc in zip(k_values, top_k_accuracies):
        ax.annotate(f'{acc:.3f}', (k, acc), textcoords="offset points", 
                   xytext=(0,10), ha='center')
    
    return fig

def calculate_model_calibration(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10
) -> Dict[str, np.ndarray]:
    """
    Calculate model calibration (reliability diagram)
    
    Returns:
        Dictionary with calibration data
    """
    # Binarize for multi-class (use max probability)
    if len(y_prob.shape) > 1 and y_prob.shape[1] > 1:
        y_prob_max = np.max(y_prob, axis=1)
        y_pred = np.argmax(y_prob, axis=1)
        correct = (y_pred == y_true).astype(float)
    else:
        y_prob_max = y_prob
        correct = (y_prob > 0.5).astype(float) == y_true
    
    # Bin probabilities
    bins = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(y_prob_max, bins) - 1
    
    # Calculate calibration
    bin_centers = []
    bin_accuracies = []
    bin_confidences = []
    bin_counts = []
    
    for i in range(n_bins):
        mask = bin_indices == i
        if mask.any():
            bin_acc = np.mean(correct[mask])
            bin_conf = np.mean(y_prob_max[mask])
            bin_count = np.sum(mask)
            
            bin_centers.append((bins[i] + bins[i+1]) / 2)
            bin_accuracies.append(bin_acc)
            bin_confidences.append(bin_conf)
            bin_counts.append(bin_count)
    
    # Calculate Expected Calibration Error (ECE)
    ece = 0
    total_samples = len(y_true)
    
    for i in range(len(bin_counts)):
        ece += (bin_counts[i] / total_samples) * abs(bin_accuracies[i] - bin_confidences[i])
    
    return {
        'bin_centers': np.array(bin_centers),
        'accuracies': np.array(bin_accuracies),
        'confidences': np.array(bin_confidences),
        'counts': np.array(bin_counts),
        'ece': ece
    }

def plot_calibration_curve(
    calibration_data: Dict[str, np.ndarray],
    figsize: Tuple[int, int] = (10, 8)
) -> plt.Figure:
    """
    Plot calibration curve (reliability diagram)
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, gridspec_kw={'height_ratios': [3, 1]})
    
    # Plot calibration curve
    ax1.plot([0, 1], [0, 1], 'k--', label='Perfectly Calibrated')
    ax1.plot(calibration_data['confidences'], calibration_data['accuracies'], 
             's-', label='Model')
    
    ax1.set_xlabel('Mean Predicted Probability')
    ax1.set_ylabel('Fraction of Positives')
    ax1.set_title(f'Reliability Diagram (ECE = {calibration_data["ece"]:.4f})')
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)
    
    # Plot histogram
    ax2.bar(calibration_data['bin_centers'], calibration_data['counts'], 
            width=0.1, alpha=0.7)
    ax2.set_xlabel('Predicted Probability')
    ax2.set_ylabel('Count')
    ax2.set_title('Distribution of Predictions')
    
    plt.tight_layout()
    return fig

def generate_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None
) -> Dict:
    """
    Generate comprehensive classification report
    """
    report = {}
    
    # Overall metrics
    report['overall_metrics'] = calculate_metrics(y_true, y_pred, y_prob)
    
    # Class-wise metrics
    report['class_wise_metrics'] = calculate_class_wise_metrics(
        y_true, y_pred, class_names
    )
    
    # Confusion matrix
    report['confusion_matrix'] = confusion_matrix(y_true, y_pred).tolist()
    
    # Classification report text
    report['sklearn_report'] = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True
    )
    
    return report