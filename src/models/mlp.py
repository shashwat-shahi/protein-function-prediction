"""Multi-layer perceptron for protein function prediction."""

import torch
import torch.nn as nn
from typing import Optional


class ProteinFunctionMLP(nn.Module):
    """Simple MLP for protein function prediction.

    This model takes precomputed protein embeddings as input and predicts
    multiple GO function labels (multi-label classification).

    Args:
        input_dim: Dimension of input embeddings (e.g., 640 for ESM2-150M)
        num_targets: Number of function labels to predict
        hidden_dim: Dimension of hidden layers
        dropout: Dropout probability
    """

    def __init__(
        self,
        input_dim: int,
        num_targets: int,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.num_targets = num_targets
        self.hidden_dim = hidden_dim

        # MLP layers
        self.network = nn.Sequential(
            # First hidden layer
            nn.Linear(input_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),

            # Second hidden layer
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),

            # Output layer (logits)
            nn.Linear(hidden_dim, num_targets),
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize network weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input embeddings of shape (batch_size, input_dim)

        Returns:
            Logits of shape (batch_size, num_targets)
        """
        return self.network(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Predict probabilities (apply sigmoid to logits).

        Args:
            x: Input embeddings of shape (batch_size, input_dim)

        Returns:
            Probabilities of shape (batch_size, num_targets)
        """
        logits = self.forward(x)
        return torch.sigmoid(logits)

    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """Predict binary labels.

        Args:
            x: Input embeddings of shape (batch_size, input_dim)
            threshold: Probability threshold for positive prediction

        Returns:
            Binary predictions of shape (batch_size, num_targets)
        """
        probs = self.predict_proba(x)
        return (probs >= threshold).float()


class DeepProteinFunctionMLP(nn.Module):
    """Deeper MLP with more layers for protein function prediction.

    Args:
        input_dim: Dimension of input embeddings
        num_targets: Number of function labels to predict
        hidden_dims: List of hidden layer dimensions
        dropout: Dropout probability
    """

    def __init__(
        self,
        input_dim: int,
        num_targets: int,
        hidden_dims: Optional[list] = None,
        dropout: float = 0.1,
    ):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [512, 256, 128]

        self.input_dim = input_dim
        self.num_targets = num_targets
        self.hidden_dims = hidden_dims

        # Build network layers
        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.GELU(),
                nn.BatchNorm1d(hidden_dim),
                nn.Dropout(dropout),
            ])
            prev_dim = hidden_dim

        # Output layer
        layers.append(nn.Linear(prev_dim, num_targets))

        self.network = nn.Sequential(*layers)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize network weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input embeddings of shape (batch_size, input_dim)

        Returns:
            Logits of shape (batch_size, num_targets)
        """
        return self.network(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Predict probabilities (apply sigmoid to logits).

        Args:
            x: Input embeddings of shape (batch_size, input_dim)

        Returns:
            Probabilities of shape (batch_size, num_targets)
        """
        logits = self.forward(x)
        return torch.sigmoid(logits)

    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """Predict binary labels.

        Args:
            x: Input embeddings of shape (batch_size, input_dim)
            threshold: Probability threshold for positive prediction

        Returns:
            Binary predictions of shape (batch_size, num_targets)
        """
        probs = self.predict_proba(x)
        return (probs >= threshold).float()
