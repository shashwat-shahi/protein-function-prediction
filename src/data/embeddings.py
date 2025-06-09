"""Utilities for generating protein embeddings using ESM2."""

import torch
import numpy as np
import pandas as pd
from typing import List, Optional
from transformers import AutoTokenizer, EsmModel
from tqdm import tqdm
import os


def get_mean_embeddings(
    sequences: List[str],
    tokenizer,
    model,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Compute mean embedding for each sequence using ESM2.

    Args:
        sequences: List of protein sequences
        tokenizer: HuggingFace tokenizer
        model: HuggingFace ESM model
        device: Device to run on (CUDA, MPS, or CPU)

    Returns:
        Array of mean embeddings with shape (n_sequences, embedding_dim)
    """
    if device is None:
        device = (
            torch.device("cuda") if torch.cuda.is_available()
            else torch.device("mps") if torch.backends.mps.is_available()
            else torch.device("cpu")
        )

    # Tokenize input sequences and pad them to equal length
    model_inputs = tokenizer(sequences, padding=True, return_tensors="pt")

    # Move tokenized inputs to the target device
    model_inputs = {k: v.to(device) for k, v in model_inputs.items()}

    # Move model to the target device and set to evaluation mode
    model = model.to(device)
    model.eval()

    # Forward pass without gradient tracking to obtain embeddings
    with torch.no_grad():
        outputs = model(**model_inputs)
        # Mean pooling over the sequence dimension
        mean_embeddings = outputs.last_hidden_state.mean(dim=1)

    return mean_embeddings.detach().cpu().numpy()


def store_sequence_embeddings(
    sequence_df: pd.DataFrame,
    store_path: str,
    model_checkpoint: str = "facebook/esm2_t30_150M_UR50D",
    batch_size: int = 64,
    force: bool = False,
) -> None:
    """Extract and store mean embeddings for each protein sequence.

    Args:
        sequence_df: DataFrame with 'Sequence' column
        store_path: Path to store the embeddings
        model_checkpoint: HuggingFace model checkpoint name
        batch_size: Batch size for processing
        force: Force recomputation even if file exists
    """
    if os.path.exists(store_path) and not force:
        print(f"Embeddings already exist at {store_path}. Use force=True to recompute.")
        return

    print(f"Computing embeddings using {model_checkpoint}...")

    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)
    model = EsmModel.from_pretrained(model_checkpoint)

    device = (
        torch.device("cuda") if torch.cuda.is_available()
        else torch.device("mps") if torch.backends.mps.is_available()
        else torch.device("cpu")
    )
    print(f"Using device: {device}")

    # Iterate through protein dataframe in batches
    n_batches = int(np.ceil(sequence_df.shape[0] / batch_size))
    batches = []

    for i in tqdm(range(n_batches), desc="Processing batches"):
        batch_seqs = list(
            sequence_df["Sequence"][i * batch_size : (i + 1) * batch_size]
        )
        batch_embeddings = get_mean_embeddings(batch_seqs, tokenizer, model, device)
        batches.append(batch_embeddings)

    # Concatenate all batches
    embeddings = np.vstack(batches)

    # Create embedding dataframe
    embeddings_df = pd.DataFrame(embeddings)
    embeddings_df.columns = [f"ME:{int(i)+1}" for i in range(embeddings.shape[1])]

    # Concatenate with original dataframe
    df_with_embeddings = pd.concat(
        [sequence_df.reset_index(drop=True), embeddings_df],
        axis=1
    )

    # Save to file
    os.makedirs(os.path.dirname(store_path), exist_ok=True)
    df_with_embeddings.to_feather(store_path)
    print(f"Embeddings saved to {store_path}")
    print(f"Embedding shape: {embeddings.shape}")


def load_sequence_embeddings(store_path: str) -> pd.DataFrame:
    """Load stored embedding DataFrame from disk.

    Args:
        store_path: Path to the stored embeddings file

    Returns:
        DataFrame with sequences and embeddings
    """
    if not os.path.exists(store_path):
        raise FileNotFoundError(f"Embeddings file not found: {store_path}")

    print(f"Loading embeddings from {store_path}...")
    df = pd.read_feather(store_path)
    print(f"Loaded embeddings for {len(df)} proteins")

    return df


def one_hot_encode_sequence(sequence: str, amino_acids: Optional[List[str]] = None) -> np.ndarray:
    """Convert protein sequence to one-hot encoding.

    Args:
        sequence: Amino acid sequence string
        amino_acids: List of amino acids (default: standard 20)

    Returns:
        One-hot encoded array of shape (len(sequence), num_amino_acids)
    """
    if amino_acids is None:
        amino_acids = [
            "R", "H", "K", "D", "E", "S", "T", "N", "Q", "G",
            "P", "C", "A", "V", "I", "L", "M", "F", "Y", "W",
        ]

    amino_acid_to_index = {aa: idx for idx, aa in enumerate(amino_acids)}
    num_amino_acids = len(amino_acids)

    # Convert sequence to indices
    indices = [amino_acid_to_index.get(aa, -1) for aa in sequence]

    # Create one-hot encoding
    one_hot = np.zeros((len(sequence), num_amino_acids))
    for i, idx in enumerate(indices):
        if idx >= 0:  # Valid amino acid
            one_hot[i, idx] = 1

    return one_hot


class MaskPredictor:
    """Predict masked amino acids using a protein language model."""

    def __init__(self, tokenizer, model):
        """Initialize with a tokenizer and pretrained model.

        Args:
            tokenizer: HuggingFace tokenizer
            model: Pretrained masked language model
        """
        self.tokenizer = tokenizer
        self.model = model
        self.device = (
            torch.device("cuda") if torch.cuda.is_available()
            else torch.device("mps") if torch.backends.mps.is_available()
            else torch.device("cpu")
        )
        self.model.to(self.device)
        self.model.eval()

    def predict(self, sequence: str, mask_index: int) -> np.ndarray:
        """Return model probabilities for masked amino acid at a position.

        Args:
            sequence: Protein sequence
            mask_index: Position to mask

        Returns:
            Probability distribution over amino acids
        """
        masked_sequence = self.mask_sequence(sequence, mask_index)
        masked_inputs = self.tokenizer(masked_sequence, return_tensors="pt")
        masked_inputs = {k: v.to(self.device) for k, v in masked_inputs.items()}

        with torch.no_grad():
            model_outputs = self.model(**masked_inputs)

        # Get predictions for the masked position (+1 for <cls> token)
        mask_preds = model_outputs.logits[0, mask_index + 1].cpu().numpy()

        # Apply softmax to convert logits to probabilities
        mask_probs = torch.softmax(
            torch.tensor(mask_preds), dim=0
        ).numpy()

        return mask_probs

    @staticmethod
    def mask_sequence(sequence: str, mask_index: int) -> str:
        """Insert mask token at specified index in the input sequence.

        Args:
            sequence: Protein sequence
            mask_index: Position to mask

        Returns:
            Masked sequence string
        """
        if mask_index < 0 or mask_index >= len(sequence):
            raise ValueError("Mask index outside of sequence range.")
        return f"{sequence[:mask_index]}<mask>{sequence[mask_index + 1:]}"
