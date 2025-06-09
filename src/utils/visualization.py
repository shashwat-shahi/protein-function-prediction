"""Visualization utilities for protein analysis."""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict, List


def plot_training_metrics(
    train_metrics: List[Dict],
    valid_metrics: List[Dict],
    figsize=(12, 5)
):
    """Plot training and validation metrics over time.

    Args:
        train_metrics: List of training metric dictionaries
        valid_metrics: List of validation metric dictionaries
        figsize: Figure size tuple
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Plot loss
    train_steps = [m["step"] for m in train_metrics]
    train_loss = [m["loss"] for m in train_metrics]
    valid_steps = [m["step"] for m in valid_metrics]
    valid_loss = [m["loss"] for m in valid_metrics]

    axes[0].plot(train_steps, train_loss, label="Train", alpha=0.7)
    axes[0].plot(valid_steps, valid_loss, label="Validation", alpha=0.7)
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training and Validation Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Plot validation metrics
    if len(valid_metrics) > 0:
        metric_names = [k for k in valid_metrics[0].keys() if k not in ["step", "loss"]]
        for metric_name in metric_names:
            metric_values = [m[metric_name] for m in valid_metrics]
            axes[1].plot(valid_steps, metric_values, label=metric_name, alpha=0.7)

        axes[1].set_xlabel("Step")
        axes[1].set_ylabel("Metric Value")
        axes[1].set_title("Validation Metrics")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

    plt.tight_layout()
    return fig


def plot_embedding_tsne(embeddings, labels, title="t-SNE Projection", figsize=(8, 6)):
    """Plot 2D t-SNE projection of embeddings.

    Args:
        embeddings: 2D array of embeddings after t-SNE
        labels: Labels for each embedding
        title: Plot title
        figsize: Figure size
    """
    fig, ax = plt.subplots(figsize=figsize)

    unique_labels = np.unique(labels)
    for label in unique_labels:
        mask = labels == label
        ax.scatter(
            embeddings[mask, 0],
            embeddings[mask, 1],
            label=label,
            alpha=0.6,
            s=50
        )

    ax.set_xlabel("First Dimension")
    ax.set_ylabel("Second Dimension")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)

    return fig


def plot_protein_structure_3d(pdb_id: str):
    """Fetch and visualize a protein structure from PDB.

    Args:
        pdb_id: PDB ID of the protein (e.g., "3I40" for insulin)

    Returns:
        py3Dmol view object
    """
    try:
        import py3Dmol
        import requests
    except ImportError:
        print("py3Dmol or requests not installed. Install with: pip install py3Dmol requests")
        return None

    url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
    response = requests.get(url)

    if response.status_code != 200:
        print(f"Failed to fetch PDB structure for {pdb_id}")
        return None

    pdb_structure = response.text

    view = py3Dmol.view(width=400, height=300)
    view.addModel(pdb_structure, "pdb")
    view.setStyle({"cartoon": {"color": "spectrum"}})
    view.zoomTo()

    return view


def plot_prediction_probabilities(probabilities, labels, top_k=10):
    """Plot top-k predicted function probabilities.

    Args:
        probabilities: Array of prediction probabilities
        labels: List of GO term labels
        top_k: Number of top predictions to show
    """
    top_indices = np.argsort(probabilities)[-top_k:][::-1]
    top_probs = probabilities[top_indices]
    top_labels = [labels[i] for i in top_indices]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(len(top_labels)), top_probs, color="steelblue")
    ax.set_yticks(range(len(top_labels)))
    ax.set_yticklabels(top_labels)
    ax.set_xlabel("Probability")
    ax.set_title(f"Top {top_k} Predicted Functions")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    return fig
