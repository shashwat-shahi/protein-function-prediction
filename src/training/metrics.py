"""Metrics for evaluating protein function prediction."""

import numpy as np
import torch
from sklearn import metrics
from typing import Dict


def compute_metrics(
    targets: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.5
) -> Dict[str, float]:
    """Compute evaluation metrics for multi-label classification.

    Args:
        targets: Ground truth binary labels (batch_size, num_labels)
        probs: Predicted probabilities (batch_size, num_labels)
        threshold: Threshold for binary predictions

    Returns:
        Dictionary of metric names and values
    """
    # Handle edge case where there are no positive labels
    if np.sum(targets) == 0:
        return {
            "accuracy": 0.0,
            "recall": 0.0,
            "precision": 0.0,
            "auprc": 0.0,
            "auroc": 0.0,
        }

    # Convert probabilities to binary predictions
    preds = (probs >= threshold).astype(int)

    # Compute metrics
    return {
        "accuracy": metrics.accuracy_score(targets, preds),
        "recall": float(metrics.recall_score(targets, preds, average='micro', zero_division=0.0)),
        "precision": float(metrics.precision_score(targets, preds, average='micro', zero_division=0.0)),
        "auprc": float(metrics.average_precision_score(targets, probs, average='micro')),
        "auroc": float(metrics.roc_auc_score(targets, probs, average='micro')),
    }


def compute_per_sample_metrics(
    targets: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.5
) -> list:
    """Compute metrics for each sample in a batch.

    Args:
        targets: Ground truth labels (batch_size, num_labels)
        probs: Predicted probabilities (batch_size, num_labels)
        threshold: Threshold for binary predictions

    Returns:
        List of metric dictionaries, one per sample
    """
    sample_metrics = []
    for target, prob in zip(targets, probs):
        sample_metrics.append(compute_metrics(target, prob, threshold))
    return sample_metrics


def compute_batch_metrics(
    targets: torch.Tensor,
    logits: torch.Tensor,
    threshold: float = 0.5
) -> Dict[str, float]:
    """Compute metrics for a batch of predictions.

    Args:
        targets: Ground truth labels (batch_size, num_labels)
        logits: Model output logits (batch_size, num_labels)
        threshold: Threshold for binary predictions

    Returns:
        Dictionary of averaged metrics
    """
    # Convert to numpy and apply sigmoid
    probs = torch.sigmoid(logits).detach().cpu().numpy()
    targets_np = targets.detach().cpu().numpy()

    # Compute per-sample metrics and average
    sample_metrics = compute_per_sample_metrics(targets_np, probs, threshold)

    # Average across samples
    avg_metrics = {}
    if len(sample_metrics) > 0:
        metric_names = sample_metrics[0].keys()
        for metric_name in metric_names:
            avg_metrics[metric_name] = np.mean([m[metric_name] for m in sample_metrics])

    return avg_metrics


class MetricsTracker:
    """Track metrics across multiple batches."""

    def __init__(self):
        """Initialize metrics tracker."""
        self.reset()

    def reset(self):
        """Reset all tracked metrics."""
        self.metrics_list = []

    def update(self, metrics: Dict[str, float]):
        """Add metrics from a batch.

        Args:
            metrics: Dictionary of metric values
        """
        self.metrics_list.append(metrics)

    def compute(self) -> Dict[str, float]:
        """Compute average metrics across all batches.

        Returns:
            Dictionary of averaged metrics
        """
        if len(self.metrics_list) == 0:
            return {}

        # Average each metric across all batches
        avg_metrics = {}
        metric_names = self.metrics_list[0].keys()

        for metric_name in metric_names:
            values = [m[metric_name] for m in self.metrics_list]
            avg_metrics[metric_name] = np.mean(values)

        return avg_metrics

    def get_last(self) -> Dict[str, float]:
        """Get the most recent metrics.

        Returns:
            Dictionary of last recorded metrics
        """
        if len(self.metrics_list) == 0:
            return {}
        return self.metrics_list[-1]
