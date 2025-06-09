"""Dataset preparation utilities for CAFA3 protein data."""

import os
import pandas as pd
import obonet
from Bio import SeqIO
from pathlib import Path
from typing import Optional, Tuple, List


def get_go_term_descriptions(store_path: str) -> pd.DataFrame:
    """Retrieve GO term to description mapping, downloading if needed.

    Args:
        store_path: Path to store/load the GO term descriptions CSV

    Returns:
        DataFrame with 'term' and 'description' columns
    """
    if not os.path.exists(store_path):
        print("Downloading GO term descriptions...")
        url = "https://current.geneontology.org/ontology/go-basic.obo"
        graph = obonet.read_obo(url)

        # Extract GO term IDs and names from the graph nodes
        id_to_name = {id_: data.get("name") for id_, data in graph.nodes(data=True)}
        go_term_descriptions = pd.DataFrame(
            list(zip(id_to_name.keys(), id_to_name.values())),
            columns=["term", "description"],
        )

        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(store_path), exist_ok=True)
        go_term_descriptions.to_csv(store_path, index=False)
        print(f"GO term descriptions saved to {store_path}")
    else:
        go_term_descriptions = pd.read_csv(store_path)
        print(f"Loaded GO term descriptions from {store_path}")

    return go_term_descriptions


def load_cafa3_labels(labels_path: str) -> pd.DataFrame:
    """Load CAFA3 protein function labels.

    Args:
        labels_path: Path to train_terms.tsv file

    Returns:
        DataFrame with EntryID, term, and aspect columns
    """
    print(f"Loading labels from {labels_path}...")
    labels = pd.read_csv(labels_path, sep="\t", compression="infer")
    print(f"Loaded {len(labels)} labels for {labels['EntryID'].nunique()} proteins")
    return labels


def load_cafa3_sequences(sequences_path: str) -> pd.DataFrame:
    """Load CAFA3 protein sequences from FASTA file.

    Args:
        sequences_path: Path to train_sequences.fasta file

    Returns:
        DataFrame with EntryID, Sequence, and Length columns
    """
    print(f"Loading sequences from {sequences_path}...")
    fasta_sequences = SeqIO.parse(open(sequences_path), "fasta")

    data = []
    for fasta in fasta_sequences:
        data.append({
            "EntryID": fasta.id,
            "Sequence": str(fasta.seq),
            "Length": len(fasta.seq),
        })

    sequence_df = pd.DataFrame(data)
    print(f"Loaded {len(sequence_df)} protein sequences")
    return sequence_df


def load_cafa3_taxonomy(taxonomy_path: str) -> pd.DataFrame:
    """Load CAFA3 taxonomy information.

    Args:
        taxonomy_path: Path to train_taxonomy.tsv file

    Returns:
        DataFrame with EntryID and taxonomyID columns
    """
    print(f"Loading taxonomy from {taxonomy_path}...")
    taxonomy = pd.read_csv(taxonomy_path, sep="\t", compression="infer")
    print(f"Loaded taxonomy for {len(taxonomy)} proteins")
    return taxonomy


def prepare_protein_dataset(
    labels_path: str,
    sequences_path: str,
    taxonomy_path: str,
    go_descriptions_path: str,
    aspect: str = "MFO",
    taxonomy_id: int = 9606,
    min_function_count: int = 50,
    max_sequence_length: int = 500,
    exclude_generic_terms: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Prepare the complete protein function prediction dataset.

    Args:
        labels_path: Path to CAFA3 train_terms.tsv
        sequences_path: Path to CAFA3 train_sequences.fasta
        taxonomy_path: Path to CAFA3 train_taxonomy.tsv
        go_descriptions_path: Path to store/load GO descriptions
        aspect: GO aspect to use (MFO, BPO, or CCO)
        taxonomy_id: NCBI taxonomy ID (9606 for Homo sapiens)
        min_function_count: Minimum number of proteins per function
        max_sequence_length: Maximum protein sequence length
        exclude_generic_terms: List of generic GO terms to exclude

    Returns:
        DataFrame with protein sequences and binary function labels
    """
    if exclude_generic_terms is None:
        exclude_generic_terms = [
            "GO:0003674",  # "molecular function"
            "GO:0005488",  # "binding"
            "GO:0005515",  # "protein binding"
        ]

    # Load all data
    labels = load_cafa3_labels(labels_path)
    sequences = load_cafa3_sequences(sequences_path)
    taxonomy = load_cafa3_taxonomy(taxonomy_path)
    go_descriptions = get_go_term_descriptions(go_descriptions_path)

    # Merge descriptions onto labels
    labels = labels.merge(go_descriptions, on="term", how="left")

    # Filter by aspect (MFO, BPO, or CCO)
    print(f"\nFiltering for {aspect} annotations...")
    labels = labels[labels["aspect"] == aspect]
    print(f"Retained {len(labels)} {aspect} annotations")

    # Filter by taxonomy (e.g., human proteins)
    print(f"\nFiltering for taxonomy ID {taxonomy_id} (Homo sapiens)...")
    sequences = sequences.merge(taxonomy, on="EntryID")
    sequences = sequences[sequences["taxonomyID"] == taxonomy_id]
    print(f"Retained {len(sequences)} sequences for taxonomy {taxonomy_id}")

    # Merge sequences with labels
    sequence_df = sequences.merge(labels, on="EntryID")
    print(f"\nMerged dataset: {len(sequence_df)} rows")
    print(f"Unique proteins: {sequence_df['EntryID'].nunique()}")
    print(f"Unique {aspect} terms: {sequence_df['term'].nunique()}")

    # Remove generic/uninformative terms
    print(f"\nRemoving generic terms: {exclude_generic_terms}")
    sequence_df = sequence_df[~sequence_df["term"].isin(exclude_generic_terms)]
    print(f"After removing generic terms: {len(sequence_df)} rows")

    # Filter rare functions
    print(f"\nFiltering functions with < {min_function_count} occurrences...")
    common_functions = (
        sequence_df["term"]
        .value_counts()[sequence_df["term"].value_counts() >= min_function_count]
        .index
    )
    sequence_df = sequence_df[sequence_df["term"].isin(common_functions)]
    print(f"Retained {len(common_functions)} common functions")
    print(f"Dataset now has {len(sequence_df)} rows")

    # Pivot to multi-label format
    print("\nConverting to multi-label format...")
    sequence_df = (
        sequence_df[["EntryID", "Sequence", "Length", "term"]]
        .assign(value=1)
        .pivot(
            index=["EntryID", "Sequence", "Length"],
            columns="term",
            values="value",
        )
        .fillna(0)
        .astype(int)
        .reset_index()
    )
    print(f"Multi-label dataset shape: {sequence_df.shape}")
    print(f"  - {len(sequence_df)} proteins")
    print(f"  - {sequence_df.shape[1] - 3} function labels")

    # Filter by sequence length
    print(f"\nFiltering sequences with length <= {max_sequence_length}...")
    sequence_df = sequence_df[sequence_df["Length"] <= max_sequence_length]
    print(f"Final dataset: {len(sequence_df)} proteins")

    return sequence_df


def split_dataset(
    df: pd.DataFrame,
    train_size: float = 0.6,
    valid_size: float = 0.2,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset into train, validation, and test sets.

    Args:
        df: Input dataframe
        train_size: Fraction for training set
        valid_size: Fraction for validation set
        test_size: Fraction for test set
        random_state: Random seed

    Returns:
        Tuple of (train_df, valid_df, test_df)
    """
    from sklearn.model_selection import train_test_split

    assert abs(train_size + valid_size + test_size - 1.0) < 1e-6, \
        "Split sizes must sum to 1.0"

    # Split by EntryID to avoid data leakage
    entry_ids = df["EntryID"].unique()

    # First split: train vs (valid + test)
    train_ids, valid_test_ids = train_test_split(
        entry_ids,
        test_size=(1 - train_size),
        random_state=random_state
    )

    # Second split: valid vs test
    valid_ratio = valid_size / (valid_size + test_size)
    valid_ids, test_ids = train_test_split(
        valid_test_ids,
        test_size=(1 - valid_ratio),
        random_state=random_state
    )

    # Create split dataframes
    train_df = df[df["EntryID"].isin(train_ids)].reset_index(drop=True)
    valid_df = df[df["EntryID"].isin(valid_ids)].reset_index(drop=True)
    test_df = df[df["EntryID"].isin(test_ids)].reset_index(drop=True)

    print(f"\nDataset splits:")
    print(f"  Train: {len(train_df)} proteins")
    print(f"  Valid: {len(valid_df)} proteins")
    print(f"  Test:  {len(test_df)} proteins")

    return train_df, valid_df, test_df
