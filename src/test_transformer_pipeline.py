
"""
Test the complete tennis Transformer pipeline.

Loads real tennis data, passes it through all four
Transformer configurations, and calculates training loss.
"""

import torch
import torch.nn as nn

from tennis_dataset import (
    load_vocabularies,
    create_dataloader
)
from transformer_model import TennisTransformer


def test_transformer_pipeline():

    # Load vocabularies
    vocabularies = load_vocabularies()

    vocab_sizes = {
        name: len(vocab)
        for name, vocab in vocabularies.items()
    }

    # Load one batch of real tennis data
    train_loader = create_dataloader(
        split="train",
        vocabularies=vocabularies,
        batch_size=4
    )

    batch = next(iter(train_loader))

    # Loss functions for our two prediction targets
    type_loss_fn = nn.CrossEntropyLoss()
    direction_loss_fn = nn.CrossEntropyLoss()

    # Our four research configurations
    configurations = {
        "Sequence-only": (False, False),
        "Player-aware": (True, False),
        "Surface-aware": (False, True),
        "Player + Surface-aware": (True, True)
    }

    for name, (use_player, use_surface) in configurations.items():

        model = TennisTransformer(
            vocab_sizes=vocab_sizes,
            use_player=use_player,
            use_surface=use_surface
        )

        # Run real tennis data through the Transformer
        type_logits, direction_logits = model(
            shot_types=batch["shot_types"],
            directions=batch["directions"],
            serve_numbers=batch["serve_numbers"],
            serve_directions=batch["serve_directions"],
            player_ids=batch["player_ids"],
            surface_ids=batch["surface_ids"]
        )

        # Verify the output shapes
        assert type_logits.shape == (
            4, vocab_sizes["shot_type"]
        )

        assert direction_logits.shape == (4, 3)

        # Calculate prediction losses
        type_loss = type_loss_fn(
            type_logits,
            batch["target_types"]
        )

        direction_loss = direction_loss_fn(
            direction_logits,
            batch["target_directions"]
        )

        total_loss = type_loss + direction_loss

        # Verify gradients can be calculated
        total_loss.backward()

        print(f"\n{name}")
        print("Shot type loss:", round(type_loss.item(), 4))
        print("Direction loss:", round(direction_loss.item(), 4))
        print("Total loss:", round(total_loss.item(), 4))
        print("Gradient calculation: PASS")

    print("\nAll four Transformer configurations passed.")


if __name__ == "__main__":
    test_transformer_pipeline()
