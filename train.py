"""Main training script for protein function prediction.

This script demonstrates the complete pipeline:
1. Load and prepare CAFA3 dataset
2. Generate protein embeddings using ESM2
3. Train an MLP classifier
4. Evaluate on validation and test sets
"""

import argparse
import os
import torch
import torch.optim as optim
from pathlib import Path

from src.data.prepare_dataset import (
    prepare_protein_dataset,
    split_dataset
)
from src.data.embeddings import store_sequence_embeddings, load_sequence_embeddings
from src.data.dataset import create_dataloaders
from src.models.mlp import ProteinFunctionMLP
from src.training.trainer import Trainer
from src.utils.device import get_device, print_device_info
from src.utils.visualization import plot_training_metrics


def main(args):
    """Main training function."""
    print("=" * 80)
    print("Protein Function Prediction Training")
    print("=" * 80)

    # Print device info
    print_device_info()
    device = get_device()

    # Setup paths
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    embeddings_dir = output_dir / "embeddings"
    embeddings_dir.mkdir(exist_ok=True)

    checkpoints_dir = output_dir / "checkpoints"
    checkpoints_dir.mkdir(exist_ok=True)

    # Step 1: Prepare dataset (if needed)
    print("\n" + "=" * 80)
    print("Step 1: Preparing Dataset")
    print("=" * 80)

    dataset_path = output_dir / "protein_dataset.feather"

    if not dataset_path.exists() or args.force_prepare:
        print("Preparing protein dataset from CAFA3 files...")

        protein_df = prepare_protein_dataset(
            labels_path=str(data_dir / "train_terms.tsv"),
            sequences_path=str(data_dir / "train_sequences.fasta"),
            taxonomy_path=str(data_dir / "train_taxonomy.tsv"),
            go_descriptions_path=str(data_dir / "go_term_descriptions.csv"),
            aspect=args.aspect,
            taxonomy_id=args.taxonomy_id,
            min_function_count=args.min_function_count,
            max_sequence_length=args.max_sequence_length,
        )

        # Save the prepared dataset
        protein_df.to_feather(dataset_path)
        print(f"\nSaved prepared dataset to {dataset_path}")
    else:
        print(f"Loading prepared dataset from {dataset_path}")
        import pandas as pd
        protein_df = pd.read_feather(dataset_path)
        print(f"Loaded dataset with {len(protein_df)} proteins")

    # Step 2: Split dataset
    print("\n" + "=" * 80)
    print("Step 2: Splitting Dataset")
    print("=" * 80)

    train_df, valid_df, test_df = split_dataset(
        protein_df,
        train_size=0.6,
        valid_size=0.2,
        test_size=0.2,
        random_state=42,
    )

    # Step 3: Generate embeddings
    print("\n" + "=" * 80)
    print("Step 3: Generating Protein Embeddings")
    print("=" * 80)

    for split_name, split_df in [("train", train_df), ("valid", valid_df), ("test", test_df)]:
        embedding_path = embeddings_dir / f"embeddings_{split_name}.feather"

        if not embedding_path.exists() or args.force_embeddings:
            print(f"\nComputing embeddings for {split_name} set...")
            store_sequence_embeddings(
                sequence_df=split_df,
                store_path=str(embedding_path),
                model_checkpoint=args.model_checkpoint,
                batch_size=args.embedding_batch_size,
                force=args.force_embeddings,
            )
        else:
            print(f"Embeddings for {split_name} set already exist at {embedding_path}")

    # Step 4: Load embeddings and create dataloaders
    print("\n" + "=" * 80)
    print("Step 4: Creating Data Loaders")
    print("=" * 80)

    train_df_with_emb = load_sequence_embeddings(
        str(embeddings_dir / "embeddings_train.feather")
    )
    valid_df_with_emb = load_sequence_embeddings(
        str(embeddings_dir / "embeddings_valid.feather")
    )
    test_df_with_emb = load_sequence_embeddings(
        str(embeddings_dir / "embeddings_test.feather")
    )

    dataloaders = create_dataloaders(
        train_df=train_df_with_emb,
        valid_df=valid_df_with_emb,
        test_df=test_df_with_emb,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    # Get dimensions
    sample_batch = next(iter(dataloaders["train"]))
    input_dim = sample_batch[0].shape[1]
    num_targets = sample_batch[1].shape[1]

    print(f"\nData dimensions:")
    print(f"  Input dimension: {input_dim}")
    print(f"  Number of targets: {num_targets}")

    # Step 5: Create model
    print("\n" + "=" * 80)
    print("Step 5: Creating Model")
    print("=" * 80)

    model = ProteinFunctionMLP(
        input_dim=input_dim,
        num_targets=num_targets,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    )

    print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    print(model)

    # Step 6: Create optimizer and scheduler
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)

    scheduler = None
    if args.use_scheduler:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=3,
            verbose=True
        )

    # Step 7: Train model
    print("\n" + "=" * 80)
    print("Step 6: Training Model")
    print("=" * 80)

    trainer = Trainer(
        model=model,
        device=device,
        optimizer=optimizer,
        scheduler=scheduler,
    )

    checkpoint_path = checkpoints_dir / "best_model.pt"

    train_metrics, valid_metrics = trainer.train(
        train_loader=dataloaders["train"],
        valid_loader=dataloaders["valid"],
        num_epochs=args.num_epochs,
        eval_every=args.eval_every,
        save_path=str(checkpoint_path),
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_metric=args.early_stopping_metric,
    )

    # Step 8: Load best model and evaluate on test set
    print("\n" + "=" * 80)
    print("Step 7: Final Evaluation on Test Set")
    print("=" * 80)

    if checkpoint_path.exists():
        trainer.load_checkpoint(str(checkpoint_path))

    test_metrics = trainer.evaluate(dataloaders["test"], desc="Testing")

    print("\nTest Set Results:")
    print(f"  Loss: {test_metrics['loss']:.4f}")
    for metric_name, value in test_metrics.items():
        if metric_name != "loss":
            print(f"  {metric_name}: {value:.4f}")

    # Step 9: Visualize training
    print("\n" + "=" * 80)
    print("Step 8: Saving Training Visualizations")
    print("=" * 80)

    fig = plot_training_metrics(train_metrics, valid_metrics)
    plot_path = output_dir / "training_metrics.png"
    fig.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"Saved training plot to {plot_path}")

    print("\n" + "=" * 80)
    print("Training Complete!")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train protein function prediction model"
    )

    # Data arguments
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/raw",
        help="Directory containing CAFA3 data files"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="output",
        help="Directory to save outputs"
    )
    parser.add_argument(
        "--aspect",
        type=str,
        default="MFO",
        choices=["MFO", "BPO", "CCO"],
        help="GO aspect (MFO=molecular function, BPO=biological process, CCO=cellular component)"
    )
    parser.add_argument(
        "--taxonomy_id",
        type=int,
        default=9606,
        help="NCBI taxonomy ID (9606 for Homo sapiens)"
    )
    parser.add_argument(
        "--min_function_count",
        type=int,
        default=50,
        help="Minimum number of proteins per function"
    )
    parser.add_argument(
        "--max_sequence_length",
        type=int,
        default=500,
        help="Maximum protein sequence length"
    )

    # Embedding arguments
    parser.add_argument(
        "--model_checkpoint",
        type=str,
        default="facebook/esm2_t30_150M_UR50D",
        help="ESM2 model checkpoint"
    )
    parser.add_argument(
        "--embedding_batch_size",
        type=int,
        default=64,
        help="Batch size for embedding generation"
    )

    # Training arguments
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Training batch size"
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=10,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=0.001,
        help="Learning rate"
    )
    parser.add_argument(
        "--hidden_dim",
        type=int,
        default=256,
        help="Hidden dimension size"
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.1,
        help="Dropout probability"
    )
    parser.add_argument(
        "--eval_every",
        type=int,
        default=1,
        help="Evaluate every N epochs"
    )
    parser.add_argument(
        "--early_stopping_patience",
        type=int,
        default=5,
        help="Early stopping patience (epochs)"
    )
    parser.add_argument(
        "--early_stopping_metric",
        type=str,
        default="loss",
        help="Metric to monitor for early stopping"
    )
    parser.add_argument(
        "--use_scheduler",
        action="store_true",
        help="Use learning rate scheduler"
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="Number of data loading workers"
    )

    # Force flags
    parser.add_argument(
        "--force_prepare",
        action="store_true",
        help="Force dataset preparation even if it exists"
    )
    parser.add_argument(
        "--force_embeddings",
        action="store_true",
        help="Force embedding computation even if they exist"
    )

    args = parser.parse_args()
    main(args)
