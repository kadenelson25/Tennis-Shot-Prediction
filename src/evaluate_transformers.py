
"""
Evaluate all four tennis Transformers on held-out test matches.

Outputs:
    results/evaluation/test_summary.csv
    results/evaluation/test_by_surface.csv
    results/evaluation/test_by_player_coverage.csv
    results/evaluation/test_per_class.csv
    results/evaluation/accuracy_comparison.png
    results/evaluation/loss_comparison.png

No training occurs in this script.
"""

import argparse
import csv
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from tennis_dataset import create_dataloader, load_vocabularies
from transformer_model import TennisTransformer


ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "subset"

CONFIGS = {
    "sequence": (False, False),
    "player": (True, False),
    "surface": (False, True),
    "player_surface": (True, True),
}

SURFACES = ("Hard", "Clay", "Grass")


class MetricAccumulator:
    """Collect classification metrics without storing predictions."""

    def __init__(self, num_types):
        self.count = 0
        self.loss_sum = 0.0
        self.joint_correct = 0

        self.type_cm = torch.zeros(
            (num_types, num_types),
            dtype=torch.long,
        )
        self.direction_cm = torch.zeros(
            (3, 3),
            dtype=torch.long,
        )

    def update(
        self,
        mask,
        target_types,
        predicted_types,
        target_directions,
        predicted_directions,
        losses,
    ):
        if not mask.any().item():
            return

        true_type = target_types[mask]
        pred_type = predicted_types[mask]

        true_direction = target_directions[mask]
        pred_direction = predicted_directions[mask]

        count = true_type.numel()
        num_types = self.type_cm.shape[0]

        self.count += count
        self.loss_sum += losses[mask].sum().item()

        self.joint_correct += (
            (true_type == pred_type)
            & (true_direction == pred_direction)
        ).sum().item()

        type_indices = true_type * num_types + pred_type

        self.type_cm += torch.bincount(
            type_indices,
            minlength=num_types * num_types,
        ).reshape(num_types, num_types).cpu()

        direction_indices = (
            true_direction * 3 + pred_direction
        )

        self.direction_cm += torch.bincount(
            direction_indices,
            minlength=9,
        ).reshape(3, 3).cpu()


def classification_metrics(cm, valid_ids):
    """
    Compute accuracy and macro/weighted classification metrics.

    Rows of the confusion matrix are true classes.
    Columns are predicted classes.
    """

    total = cm.sum().item()

    if total == 0:
        return {
            "accuracy": 0.0,
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "macro_f1": 0.0,
            "weighted_f1": 0.0,
        }

    class_scores = []

    for index in valid_ids:
        tp = cm[index, index].item()
        support = cm[index, :].sum().item()
        predicted = cm[:, index].sum().item()

        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

        class_scores.append({
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        })

    return {
        "accuracy": cm.diag().sum().item() / total,
        "macro_precision": sum(
            item["precision"] for item in class_scores
        ) / len(class_scores),
        "macro_recall": sum(
            item["recall"] for item in class_scores
        ) / len(class_scores),
        "macro_f1": sum(
            item["f1"] for item in class_scores
        ) / len(class_scores),
        "weighted_f1": sum(
            item["f1"] * item["support"]
            for item in class_scores
        ) / total,
    }


def summarize(accumulator, model_name, group):
    """Convert accumulated predictions into one results row."""

    if accumulator.count == 0:
        return None

    type_scores = classification_metrics(
        accumulator.type_cm,
        list(range(2, accumulator.type_cm.shape[0])),
    )

    direction_scores = classification_metrics(
        accumulator.direction_cm,
        [0, 1, 2],
    )

    return {
        "model": model_name,
        "group": group,
        "examples": accumulator.count,
        "loss": accumulator.loss_sum / accumulator.count,
        "type_accuracy": type_scores["accuracy"],
        "direction_accuracy": direction_scores["accuracy"],
        "joint_accuracy": (
            accumulator.joint_correct / accumulator.count
        ),
        "type_macro_precision": type_scores["macro_precision"],
        "type_macro_recall": type_scores["macro_recall"],
        "type_macro_f1": type_scores["macro_f1"],
        "type_weighted_f1": type_scores["weighted_f1"],
        "direction_macro_precision": (
            direction_scores["macro_precision"]
        ),
        "direction_macro_recall": (
            direction_scores["macro_recall"]
        ),
        "direction_macro_f1": direction_scores["macro_f1"],
        "direction_weighted_f1": (
            direction_scores["weighted_f1"]
        ),
    }


def per_class_rows(accumulator, model_name, vocabularies):
    """Return precision, recall, F1, and support for each class."""

    rows = []

    inverse_type = {
        index: name
        for name, index in vocabularies["shot_type"].items()
    }

    for task, cm, valid_ids in (
        (
            "shot_type",
            accumulator.type_cm,
            range(2, accumulator.type_cm.shape[0]),
        ),
        ("direction", accumulator.direction_cm, range(3)),
    ):
        for index in valid_ids:
            tp = cm[index, index].item()
            support = cm[index, :].sum().item()
            predicted = cm[:, index].sum().item()

            precision = tp / predicted if predicted else 0.0
            recall = tp / support if support else 0.0

            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall
                else 0.0
            )

            name = (
                inverse_type.get(index, str(index))
                if task == "shot_type"
                else str(index + 1)
            )

            rows.append({
                "model": model_name,
                "task": task,
                "class": name,
                "support": support,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            })

    return rows


def get_training_players(vocabularies):
    """
    Identify players actually represented in the sampled training
    data, not merely players listed in the full vocabulary.
    """

    path = (
        ROOT / "data" / "processed"
        / "train_subset_sequences.jsonl.gz"
    )

    player_vocab = vocabularies["player"]
    type_vocab = vocabularies["shot_type"]

    seen_ids = set()

    with gzip.open(path, "rt", encoding="utf-8") as file:
        for line in file:
            point = json.loads(line)

            for shot in point["shots"][1:]:
                if shot["direction"] not in ("1", "2", "3"):
                    continue

                type_id = type_vocab.get(shot["type"], -1)

                if type_id < 2:
                    continue

                player_id = player_vocab.get(
                    shot["player"],
                    0,
                )

                if player_id > 0:
                    seen_ids.add(player_id)

    return seen_ids


def load_model(config, vocabularies, device):
    """Reconstruct a Transformer and load its saved weights."""

    checkpoint_path = (
        MODEL_DIR / f"{config}_transformer.pt"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Missing checkpoint: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint.get("configuration") != config:
        raise ValueError(
            f"Checkpoint configuration mismatch: {config}"
        )

    if checkpoint.get("dataset_mode") != "subset":
        raise ValueError(
            f"Expected a subset checkpoint for {config}."
        )

    vocab_sizes = {
        name: len(vocab)
        for name, vocab in vocabularies.items()
    }

    if checkpoint.get("vocab_sizes") != vocab_sizes:
        raise ValueError(
            f"Vocabulary sizes do not match for {config}."
        )

    use_player, use_surface = CONFIGS[config]

    model = TennisTransformer(
        vocab_sizes=vocab_sizes,
        use_player=use_player,
        use_surface=use_surface,
        d_model=checkpoint["d_model"],
        nhead=checkpoint["nhead"],
        num_layers=checkpoint["num_layers"],
        dropout=checkpoint["dropout"],
        max_seq_len=checkpoint["max_seq_len"],
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    print(
        f"{config}: loaded best checkpoint "
        f"from epoch {checkpoint['epoch']}"
    )

    return model


def evaluate_model(
    config,
    vocabularies,
    seen_player_ids,
    device,
    batch_size,
    max_batches,
):
    """Evaluate one model over the same held-out test examples."""

    model = load_model(config, vocabularies, device)

    loader = create_dataloader(
        split="test",
        vocabularies=vocabularies,
        batch_size=batch_size,
        max_seq_len=128,
        subset=False,
    )

    num_types = len(vocabularies["shot_type"])
    surface_vocab = vocabularies["surface"]

    overall = MetricAccumulator(num_types)

    by_surface = {
        surface: MetricAccumulator(num_types)
        for surface in SURFACES
    }

    by_coverage = {
        "seen_in_subset": MetricAccumulator(num_types),
        "unseen_in_subset": MetricAccumulator(num_types),
        "unknown_player": MetricAccumulator(num_types),
    }

    seen_lookup = torch.zeros(
        len(vocabularies["player"]),
        dtype=torch.bool,
        device=device,
    )

    for player_id in seen_player_ids:
        seen_lookup[player_id] = True

    processed = 0

    with torch.inference_mode():

        for batch_index, batch in enumerate(loader):

            if max_batches and batch_index >= max_batches:
                break

            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            type_logits, direction_logits = model(
                shot_types=batch["shot_types"],
                directions=batch["directions"],
                serve_numbers=batch["serve_numbers"],
                serve_directions=batch["serve_directions"],
                player_ids=batch["player_ids"],
                surface_ids=batch["surface_ids"],
            )

            # Match the training loss and prediction rules.
            type_logits = type_logits.clone()
            type_logits[:, :2] = -1e9

            losses = (
                F.cross_entropy(
                    type_logits,
                    batch["target_types"],
                    reduction="none",
                )
                + F.cross_entropy(
                    direction_logits,
                    batch["target_directions"],
                    reduction="none",
                )
            )

            type_predictions = type_logits.argmax(dim=1)
            direction_predictions = direction_logits.argmax(dim=1)

            target_types = batch["target_types"]
            target_directions = batch["target_directions"]

            def add_metrics(accumulator, mask):
                accumulator.update(
                    mask,
                    target_types,
                    type_predictions,
                    target_directions,
                    direction_predictions,
                    losses,
                )

            all_mask = torch.ones_like(
                target_types,
                dtype=torch.bool,
            )

            add_metrics(overall, all_mask)

            for surface in SURFACES:
                surface_id = surface_vocab.get(surface)

                if surface_id is not None:
                    add_metrics(
                        by_surface[surface],
                        batch["surface_ids"] == surface_id,
                    )

            player_ids = batch["player_ids"]

            add_metrics(
                by_coverage["seen_in_subset"],
                (player_ids != 0) & seen_lookup[player_ids],
            )

            add_metrics(
                by_coverage["unseen_in_subset"],
                (player_ids != 0) & ~seen_lookup[player_ids],
            )

            add_metrics(
                by_coverage["unknown_player"],
                player_ids == 0,
            )

            processed += target_types.numel()

            if (batch_index + 1) % 2000 == 0:
                print(
                    f"  {config}: {processed:,} test examples",
                    flush=True,
                )

    print(
        f"{config}: finished evaluating {processed:,} examples"
    )

    del model

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return overall, by_surface, by_coverage


def write_csv(path, rows):
    """Save a list of dictionaries as CSV."""

    if not rows:
        return

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


def make_graphs(summary_rows, output_dir):
    """Create two figures for the research report."""

    names = [
        "Sequence",
        "Player",
        "Surface",
        "Player + Surface",
    ]

    metrics = [
        ("type_accuracy", "Shot type"),
        ("direction_accuracy", "Direction"),
        ("joint_accuracy", "Both correct"),
    ]

    x_positions = list(range(4))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11, 5))

    for index, (key, label) in enumerate(metrics):
        positions = [
            x + (index - 1) * width
            for x in x_positions
        ]

        values = [
            row[key] * 100
            for row in summary_rows
        ]

        ax.bar(
            positions,
            values,
            width,
            label=label,
        )

    ax.set_xticks(x_positions)
    ax.set_xticklabels(names)
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Tennis Transformer Test Accuracy")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()
    fig.savefig(
        output_dir / "accuracy_comparison.png",
        dpi=200,
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))

    losses = [row["loss"] for row in summary_rows]

    ax.bar(names, losses)
    ax.set_ylabel("Combined test loss (lower is better)")
    ax.set_title("Tennis Transformer Test Loss")
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()
    fig.savefig(
        output_dir / "loss_comparison.png",
        dpi=200,
    )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--max-batches",
        type=int,
        default=0,
        help="Limit batches per model for a quick test; 0 uses all.",
    )

    args = parser.parse_args()

    if args.batch_size < 1 or args.max_batches < 0:
        parser.error("Invalid batch size or batch limit.")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    output_dir = (
        ROOT / "results"
        / ("evaluation_smoke" if args.max_batches else "evaluation")
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    vocabularies = load_vocabularies()
    seen_player_ids = get_training_players(vocabularies)

    print("Device:", device)
    print("Test dataset: test_sequences.jsonl.gz")
    print("Players represented in training subset:", len(seen_player_ids))

    summary_rows = []
    surface_rows = []
    coverage_rows = []
    class_rows = []

    for config in CONFIGS:

        print(f"\n{'=' * 45}")
        print("EVALUATING:", config)
        print("=" * 45, flush=True)

        overall, by_surface, by_coverage = evaluate_model(
            config,
            vocabularies,
            seen_player_ids,
            device,
            args.batch_size,
            args.max_batches,
        )

        summary_rows.append(
            summarize(overall, config, "all")
        )

        class_rows.extend(
            per_class_rows(overall, config, vocabularies)
        )

        for surface, accumulator in by_surface.items():
            row = summarize(accumulator, config, surface)

            if row is not None:
                surface_rows.append(row)

        for group, accumulator in by_coverage.items():
            row = summarize(accumulator, config, group)

            if row is not None:
                coverage_rows.append(row)

        row = summary_rows[-1]

        print(
            f"  Test loss: {row['loss']:.4f}\n"
            f"  Shot type accuracy: {row['type_accuracy']:.2%}\n"
            f"  Direction accuracy: {row['direction_accuracy']:.2%}\n"
            f"  Joint accuracy: {row['joint_accuracy']:.2%}\n"
            f"  Shot type macro F1: {row['type_macro_f1']:.4f}\n"
            f"  Direction macro F1: {row['direction_macro_f1']:.4f}"
        )

    write_csv(
        output_dir / "test_summary.csv",
        summary_rows,
    )

    write_csv(
        output_dir / "test_by_surface.csv",
        surface_rows,
    )

    write_csv(
        output_dir / "test_by_player_coverage.csv",
        coverage_rows,
    )

    write_csv(
        output_dir / "test_per_class.csv",
        class_rows,
    )

    make_graphs(summary_rows, output_dir)

    print("\n" + "=" * 45)
    print("FINAL TEST COMPARISON")
    print("=" * 45)

    for row in summary_rows:
        print(
            f"{row['model']:16s} "
            f"type={row['type_accuracy']:.2%}  "
            f"direction={row['direction_accuracy']:.2%}  "
            f"joint={row['joint_accuracy']:.2%}  "
            f"loss={row['loss']:.4f}"
        )

    print("\nResults saved to:", output_dir)
    print("Evaluation complete.")


if __name__ == "__main__":
    main()
