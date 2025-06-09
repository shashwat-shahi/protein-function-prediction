"""PyTorch dataset for protein function prediction."""

import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from typing import Dict, Tuple, Optional


class ProteinFunctionDataset(Dataset):
    """Dataset for protein function prediction using precomputed embeddings.

    Args:
        df: DataFrame with embeddings (columns starting with 'ME:') and targets (columns starting with 'GO:')
        embeddings_prefix: Prefix for embedding columns
        target_prefix: Prefix for target/label columns
    """

    def __init__(
        self,
        df: pd.DataFrame,
        embeddings_prefix: str = "ME:",
        target_prefix: str = "GO:",
    ):
        super().__init__()

        # Extract embeddings and targets
        self.embeddings = df.filter(regex=f"^{embeddings_prefix}").to_numpy(dtype=np.float32)
        self.targets = df.filter(regex=f"^{target_prefix}").to_numpy(dtype=np.float32)

        # Store metadata
        self.entry_ids = df["EntryID"].values if "EntryID" in df.columns else None
        self.sequences = df["Sequence"].values if "Sequence" in df.columns else None
        self.lengths = df["Length"].values if "Length" in df.columns else None

        # Get label names (GO terms)
        self.label_names = [col for col in df.columns if col.startswith(target_prefix)]

        print(f"Dataset initialized with {len(self)} samples")
        print(f"  Embedding dim: {self.embeddings.shape[1]}")
        print(f"  Num labels: {self.targets.shape[1]}")

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.embeddings)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get a single sample.

        Args:
            idx: Sample index

        Returns:
            Tuple of (embedding, target) tensors
        """
        embedding = torch.tensor(self.embeddings[idx], dtype=torch.float32)
        target = torch.tensor(self.targets[idx], dtype=torch.float32)

        return embedding, target

    def get_metadata(self, idx: int) -> Dict:
        """Get metadata for a sample.

        Args:
            idx: Sample index

        Returns:
            Dictionary with metadata (EntryID, Sequence, Length)
        """
        metadata = {}
        if self.entry_ids is not None:
            metadata["EntryID"] = self.entry_ids[idx]
        if self.sequences is not None:
            metadata["Sequence"] = self.sequences[idx]
        if self.lengths is not None:
            metadata["Length"] = self.lengths[idx]
        return metadata


def create_dataloaders(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    batch_size: int = 32,
    num_workers: int = 0,
    embeddings_prefix: str = "ME:",
    target_prefix: str = "GO:",
) -> Dict[str, DataLoader]:
    """Create dataloaders for train, validation, and test sets.

    Args:
        train_df: Training dataframe
        valid_df: Validation dataframe
        test_df: Test dataframe
        batch_size: Batch size
        num_workers: Number of workers for data loading
        embeddings_prefix: Prefix for embedding columns
        target_prefix: Prefix for target columns

    Returns:
        Dictionary with 'train', 'valid', and 'test' dataloaders
    """
    # Create datasets
    train_dataset = ProteinFunctionDataset(train_df, embeddings_prefix, target_prefix)
    valid_dataset = ProteinFunctionDataset(valid_df, embeddings_prefix, target_prefix)
    test_dataset = ProteinFunctionDataset(test_df, embeddings_prefix, target_prefix)

    # Create dataloaders
    dataloaders = {
        "train": DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
        "valid": DataLoader(
            valid_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
        "test": DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
    }

    return dataloaders
