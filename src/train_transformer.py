
"""
Train and compare four tennis shot prediction Transformers.

Configurations:
    sequence       - Shot history + serve context
    player         - Shot history + serve + player identity
    surface        - Shot history + serve + court surface
    player_surface - All available context

Dataset modes:
    Default  - Small smoke test
    --subset - Fixed, match-based experiment subset
    --full   - Complete training and validation datasets

Saves the best model and training history for each experiment.
"""

import argparse
import csv
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from tennis_dataset import create_dataloader, load_vocabularies
from transformer_model import TennisTransformer


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

CONFIGURATIONS = {
    "sequence": (False, False),
    "player": (True, False),
    "surface": (False, True),
    "player_surface": (True, True),
}


def set_seed(seed):
    """Make model initialization and data shuffling reproducible."""

    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move_batch_to_device(batch, device):
    """Move every tensor in a batch to the selected device."""

    return {
        name: tensor.to(device)
        for name, tensor in batch.items()
    }


def calculate_loss(type_logits, direction_logits, batch):
    """
    Calculate the combined prediction loss.

    The model predicts:
        1. Next shot type
        2. Next shot direction

    Both losses have equal weight.
    """

    # Padding and unknown are not valid target shot types.
    type_logits = type_logits.clone()
    type_logits[:, :2] = -1e9

    type_loss = F.cross_entropy(
        type_logits,
        batch["target_types"],
    )

    direction_loss = F.cross_entropy(
        direction_logits,
        batch["target_directions"],
    )

    return type_loss + direction_loss, type_logits, direction_logits


def run_epoch(
    model,
    dataloader,
    device,
    optimizer=None,
    max_batches=0,
    log_interval=500,
):
    """
    Run one training or validation epoch.

    If optimizer is provided, model weights are updated.

    max_batches=0 processes the entire selected dataset.
    """

    is_training = optimizer is not None

    model.train(is_training)

    total_loss = 0.0
    total_examples = 0
    correct_types = 0
    correct_directions = 0
    correct_both = 0
    batches_processed = 0

    for batch_number, batch in enumerate(dataloader):

        if max_batches > 0 and batch_number >= max_batches:
            break

        batch = move_batch_to_device(batch, device)

        if is_training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_training):

            type_logits, direction_logits = model(
                shot_types=batch["shot_types"],
                directions=batch["directions"],
                serve_numbers=batch["serve_numbers"],
                serve_directions=batch["serve_directions"],
                player_ids=batch["player_ids"],
                surface_ids=batch["surface_ids"],
            )

            loss, type_logits, direction_logits = calculate_loss(
                type_logits,
                direction_logits,
                batch,
            )

            if is_training:
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                )

                optimizer.step()

        batch_size = batch["target_types"].size(0)

        type_predictions = type_logits.argmax(dim=1)
        direction_predictions = direction_logits.argmax(dim=1)

        type_correct = (
            type_predictions == batch["target_types"]
        )

        direction_correct = (
            direction_predictions == batch["target_directions"]
        )

        correct_types += type_correct.sum().item()
        correct_directions += direction_correct.sum().item()

        correct_both += (
            type_correct & direction_correct
        ).sum().item()

        total_loss += loss.item() * batch_size
        total_examples += batch_size
        batches_processed += 1

        if (
            log_interval > 0
            and batches_processed % log_interval == 0
        ):
            stage = "Training" if is_training else "Validation"

            print(
                f"{stage}: {batches_processed:,} batches, "
                f"{total_examples:,} examples, "
                f"loss = {total_loss / total_examples:.4f}",
                flush=True,
            )

    if total_examples == 0:
        raise ValueError("No examples were processed.")

    return {
        "loss": total_loss / total_examples,
        "type_accuracy": correct_types / total_examples,
        "direction_accuracy": correct_directions / total_examples,
        "joint_accuracy": correct_both / total_examples,
        "examples": total_examples,
        "batches": batches_processed,
    }


def print_metrics(name, metrics):
    """Print the results of a training or validation epoch."""

    print(f"\n{name}")
    print(f"Examples: {metrics['examples']:,}")
    print(f"Batches: {metrics['batches']:,}")
    print(f"Loss: {metrics['loss']:.4f}")

    print(
        f"Shot type accuracy: "
        f"{metrics['type_accuracy']:.2%}"
    )

    print(
        f"Direction accuracy: "
        f"{metrics['direction_accuracy']:.2%}"
    )

    print(
        f"Joint accuracy: "
        f"{metrics['joint_accuracy']:.2%}"
    )


def save_history(history, output_path):
    """Write epoch-by-epoch results to a CSV file."""

    if not history:
        return

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(history[0].keys()),
        )

        writer.writeheader()
        writer.writerows(history)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        choices=CONFIGURATIONS.keys(),
        default="sequence",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--max-val-batches",
        type=int,
        default=20,
    )

    dataset_group = parser.add_mutually_exclusive_group()

    dataset_group.add_argument(
        "--subset",
        action="store_true",
        help="Use the fixed experimental subsets.",
    )

    dataset_group.add_argument(
        "--full",
        action="store_true",
        help="Use the complete datasets.",
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive.")

    if args.patience < 1 or args.learning_rate <= 0:
        parser.error("Invalid patience or learning rate.")

    if (
        args.max_train_batches < 0
        or args.max_val_batches < 0
    ):
        parser.error("Batch limits cannot be negative.")

    # Experiment modes use their entire selected datasets.
    if args.subset or args.full:
        args.max_train_batches = 0
        args.max_val_batches = 0

    if args.subset:
        experiment_type = "subset"
    elif args.full:
        experiment_type = "full"
    else:
        experiment_type = "smoke"

    set_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    use_player, use_surface = CONFIGURATIONS[args.config]

    print("Device:", device)
    print("Configuration:", args.config)
    print("Dataset mode:", experiment_type)
    print("Batch size:", args.batch_size)
    print("Maximum epochs:", args.epochs)
    print("Early stopping patience:", args.patience)

    vocabularies = load_vocabularies()

    vocab_sizes = {
        name: len(vocab)
        for name, vocab in vocabularies.items()
    }

    train_loader = create_dataloader(
        split="train",
        vocabularies=vocabularies,
        batch_size=args.batch_size,
        max_seq_len=128,
        subset=args.subset,
    )

    val_loader = create_dataloader(
        split="val",
        vocabularies=vocabularies,
        batch_size=args.batch_size,
        max_seq_len=128,
        subset=args.subset,
    )

    print("Training file:", train_loader.dataset.file_path.name)
    print("Validation file:", val_loader.dataset.file_path.name)

    model = TennisTransformer(
        vocab_sizes=vocab_sizes,
        use_player=use_player,
        use_surface=use_surface,
        d_model=128,
        nhead=4,
        num_layers=3,
        dropout=0.1,
        max_seq_len=128,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=0.01,
    )

    parameter_count = sum(
        p.numel() for p in model.parameters()
    )

    print(
        "Learnable parameters:",
        f"{parameter_count:,}",
    )

    model_dir = MODELS_DIR / experiment_type
    results_dir = RESULTS_DIR / experiment_type

    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = (
        model_dir / f"{args.config}_transformer.pt"
    )

    history_path = (
        results_dir / f"{args.config}_history.csv"
    )

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    history = []

    for epoch in range(1, args.epochs + 1):

        epoch_start = time.perf_counter()

        print(f"\n{'=' * 45}")
        print(f"EPOCH {epoch}/{args.epochs}")
        print("=" * 45, flush=True)

        # Different shuffle order for each training epoch.
        train_loader.dataset.seed = args.seed + epoch - 1

        train_metrics = run_epoch(
            model=model,
            dataloader=train_loader,
            device=device,
            optimizer=optimizer,
            max_batches=args.max_train_batches,
        )

        val_metrics = run_epoch(
            model=model,
            dataloader=val_loader,
            device=device,
            max_batches=args.max_val_batches,
        )

        epoch_seconds = time.perf_counter() - epoch_start

        print_metrics("TRAINING", train_metrics)
        print_metrics("VALIDATION", val_metrics)

        print(
            f"\nEpoch duration: {epoch_seconds / 60:.2f} minutes"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "val_loss": val_metrics["loss"],
            "train_type_accuracy": train_metrics["type_accuracy"],
            "val_type_accuracy": val_metrics["type_accuracy"],
            "train_direction_accuracy": train_metrics["direction_accuracy"],
            "val_direction_accuracy": val_metrics["direction_accuracy"],
            "train_joint_accuracy": train_metrics["joint_accuracy"],
            "val_joint_accuracy": val_metrics["joint_accuracy"],
            "train_examples": train_metrics["examples"],
            "val_examples": val_metrics["examples"],
            "epoch_seconds": epoch_seconds,
        })

        save_history(history, history_path)

        # Save only when validation loss improves.
        if val_metrics["loss"] < best_val_loss:

            best_val_loss = val_metrics["loss"]
            epochs_without_improvement = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "configuration": args.config,
                    "dataset_mode": experiment_type,
                    "vocab_sizes": vocab_sizes,
                    "epoch": epoch,
                    "validation_loss": best_val_loss,
                    "seed": args.seed,
                    "batch_size": args.batch_size,
                    "learning_rate": args.learning_rate,
                    "max_seq_len": 128,
                    "d_model": 128,
                    "nhead": 4,
                    "num_layers": 3,
                    "dropout": 0.1,
                },
                checkpoint_path,
            )

            print(
                "\nNew best model saved:",
                checkpoint_path,
            )

        else:
            epochs_without_improvement += 1

            print(
                "\nEpochs without improvement:",
                epochs_without_improvement,
            )

        if epochs_without_improvement >= args.patience:
            print("\nEarly stopping triggered.")
            break

    print("\nTraining experiment complete.")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print("Checkpoint:", checkpoint_path)
    print("History:", history_path)


if __name__ == "__main__":
    main()
