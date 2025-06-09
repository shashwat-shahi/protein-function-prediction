"""Training loop for protein function prediction."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from typing import Dict, Optional, Callable
import os
import json

from .metrics import MetricsTracker, compute_batch_metrics


class Trainer:
    """Trainer for protein function prediction models.

    Args:
        model: PyTorch model to train
        device: Device to train on (cuda, mps, or cpu)
        optimizer: PyTorch optimizer
        scheduler: Optional learning rate scheduler
    """

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[object] = None,
    ):
        self.model = model.to(device)
        self.device = device
        self.optimizer = optimizer
        self.scheduler = scheduler

        self.train_metrics_history = []
        self.valid_metrics_history = []

    def train_step(
        self,
        batch: tuple
    ) -> Dict[str, float]:
        """Perform a single training step.

        Args:
            batch: Tuple of (embeddings, targets)

        Returns:
            Dictionary with loss and metrics
        """
        embeddings, targets = batch
        embeddings = embeddings.to(self.device)
        targets = targets.to(self.device)

        # Forward pass
        self.model.train()
        logits = self.model(embeddings)

        # Compute loss (sigmoid BCE for multi-label classification)
        loss = F.binary_cross_entropy_with_logits(logits, targets)

        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Compute metrics
        metrics = compute_batch_metrics(targets, logits)
        metrics["loss"] = loss.item()

        return metrics

    def eval_step(
        self,
        batch: tuple
    ) -> Dict[str, float]:
        """Perform a single evaluation step.

        Args:
            batch: Tuple of (embeddings, targets)

        Returns:
            Dictionary with loss and metrics
        """
        embeddings, targets = batch
        embeddings = embeddings.to(self.device)
        targets = targets.to(self.device)

        # Forward pass (no gradient)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(embeddings)
            loss = F.binary_cross_entropy_with_logits(logits, targets)

        # Compute metrics
        metrics = compute_batch_metrics(targets, logits)
        metrics["loss"] = loss.item()

        return metrics

    def train_epoch(
        self,
        train_loader: DataLoader,
    ) -> Dict[str, float]:
        """Train for one epoch.

        Args:
            train_loader: Training data loader

        Returns:
            Dictionary of averaged training metrics
        """
        metrics_tracker = MetricsTracker()

        pbar = tqdm(train_loader, desc="Training")
        for batch in pbar:
            metrics = self.train_step(batch)
            metrics_tracker.update(metrics)

            # Update progress bar
            pbar.set_postfix(loss=metrics["loss"])

        # Compute epoch metrics
        epoch_metrics = metrics_tracker.compute()

        return epoch_metrics

    def evaluate(
        self,
        data_loader: DataLoader,
        desc: str = "Evaluating"
    ) -> Dict[str, float]:
        """Evaluate on a dataset.

        Args:
            data_loader: Data loader for evaluation
            desc: Description for progress bar

        Returns:
            Dictionary of averaged evaluation metrics
        """
        metrics_tracker = MetricsTracker()

        pbar = tqdm(data_loader, desc=desc)
        for batch in pbar:
            metrics = self.eval_step(batch)
            metrics_tracker.update(metrics)

            # Update progress bar
            pbar.set_postfix(loss=metrics["loss"])

        # Compute evaluation metrics
        eval_metrics = metrics_tracker.compute()

        return eval_metrics

    def train(
        self,
        train_loader: DataLoader,
        valid_loader: DataLoader,
        num_epochs: int = 10,
        eval_every: int = 1,
        save_path: Optional[str] = None,
        early_stopping_patience: Optional[int] = None,
        early_stopping_metric: str = "loss",
    ):
        """Train the model.

        Args:
            train_loader: Training data loader
            valid_loader: Validation data loader
            num_epochs: Number of epochs to train
            eval_every: Evaluate every N epochs
            save_path: Path to save best model checkpoint
            early_stopping_patience: Number of epochs with no improvement to wait
            early_stopping_metric: Metric to monitor for early stopping
        """
        best_valid_metric = float('inf') if early_stopping_metric == "loss" else 0.0
        epochs_without_improvement = 0

        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            print("-" * 50)

            # Train for one epoch
            train_metrics = self.train_epoch(train_loader)
            self.train_metrics_history.append({
                "epoch": epoch,
                **train_metrics
            })

            print(f"Train Loss: {train_metrics['loss']:.4f}")
            print(f"Train Metrics: {self._format_metrics(train_metrics)}")

            # Evaluate
            if (epoch + 1) % eval_every == 0:
                valid_metrics = self.evaluate(valid_loader, desc="Validating")
                self.valid_metrics_history.append({
                    "epoch": epoch,
                    **valid_metrics
                })

                print(f"Valid Loss: {valid_metrics['loss']:.4f}")
                print(f"Valid Metrics: {self._format_metrics(valid_metrics)}")

                # Learning rate scheduler step
                if self.scheduler is not None:
                    self.scheduler.step(valid_metrics["loss"])

                # Early stopping and model checkpointing
                current_metric = valid_metrics[early_stopping_metric]
                is_better = (
                    current_metric < best_valid_metric
                    if early_stopping_metric == "loss"
                    else current_metric > best_valid_metric
                )

                if is_better:
                    best_valid_metric = current_metric
                    epochs_without_improvement = 0

                    if save_path is not None:
                        self.save_checkpoint(save_path, epoch, valid_metrics)
                        print(f"Saved best model to {save_path}")
                else:
                    epochs_without_improvement += 1

                # Early stopping check
                if early_stopping_patience is not None:
                    if epochs_without_improvement >= early_stopping_patience:
                        print(f"\nEarly stopping after {epoch + 1} epochs")
                        break

        print("\nTraining completed!")
        return self.train_metrics_history, self.valid_metrics_history

    def save_checkpoint(
        self,
        path: str,
        epoch: int,
        metrics: Dict[str, float]
    ):
        """Save model checkpoint.

        Args:
            path: Path to save checkpoint
            epoch: Current epoch
            metrics: Current metrics
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "metrics": metrics,
        }

        if self.scheduler is not None:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()

        torch.save(checkpoint, path)

        # Also save metrics history
        metrics_path = path.replace(".pt", "_metrics.json")
        with open(metrics_path, "w") as f:
            json.dump({
                "train": self.train_metrics_history,
                "valid": self.valid_metrics_history,
            }, f, indent=2)

    def load_checkpoint(self, path: str):
        """Load model checkpoint.

        Args:
            path: Path to checkpoint file
        """
        checkpoint = torch.load(path, map_location=self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        if self.scheduler is not None and "scheduler_state_dict" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
        print(f"Checkpoint metrics: {self._format_metrics(checkpoint['metrics'])}")

    @staticmethod
    def _format_metrics(metrics: Dict[str, float]) -> str:
        """Format metrics for printing.

        Args:
            metrics: Dictionary of metrics

        Returns:
            Formatted string
        """
        metric_strs = []
        for key, value in metrics.items():
            if key != "loss":
                metric_strs.append(f"{key}={value:.4f}")
        return ", ".join(metric_strs)
