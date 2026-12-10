
"""
Transformer model for tennis shot prediction.

Predicts:
    1. Next shot type
    2. Next shot direction

Supports four configurations:
    - Sequence-only
    - Player-aware
    - Surface-aware
    - Player + surface-aware
"""

import json
from pathlib import Path

import torch
import torch.nn as nn


class TennisTransformer(nn.Module):
    def __init__(
        self,
        vocab_sizes,
        use_player=False,
        use_surface=False,
        d_model=128,
        nhead=4,
        num_layers=3,
        dropout=0.1,
        max_seq_len=128
    ):
        super().__init__()

        self.use_player = use_player
        self.use_surface = use_surface
        self.max_seq_len = max_seq_len

        # Embeddings for each rally shot
        self.shot_embedding = nn.Embedding(
            vocab_sizes["shot_type"],
            d_model,
            padding_idx=0
        )

        self.direction_embedding = nn.Embedding(
            vocab_sizes["direction"],
            d_model,
            padding_idx=0
        )

        # Preserve the order of shots in a rally
        self.position_embedding = nn.Embedding(
            max_seq_len,
            d_model
        )

        # Serve information shared by all configurations
        self.serve_number_embedding = nn.Embedding(
            3,
            d_model
        )

        self.serve_direction_embedding = nn.Embedding(
            vocab_sizes["serve_direction"],
            d_model
        )

        # Optional player information
        if use_player:
            self.player_embedding = nn.Embedding(
                vocab_sizes["player"],
                d_model
            )

        # Optional court surface information
        if use_surface:
            self.surface_embedding = nn.Embedding(
                vocab_sizes["surface"],
                d_model
            )

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # Normalize the final representation
        self.layer_norm = nn.LayerNorm(d_model)

        # Separate prediction heads
        self.shot_type_head = nn.Linear(
            d_model,
            vocab_sizes["shot_type"]
        )

        self.direction_head = nn.Linear(
            d_model,
            3
        )

    def forward(
        self,
        shot_types,
        directions,
        serve_numbers,
        serve_directions,
        player_ids=None,
        surface_ids=None
    ):
        """
        Input shapes:
            shot_types:       (batch, sequence_length)
            directions:       (batch, sequence_length)
            serve_numbers:    (batch,)
            serve_directions: (batch,)
            player_ids:       (batch,) optional
            surface_ids:      (batch,) optional
        """

        batch_size, seq_len = shot_types.shape

        if seq_len == 0 or seq_len > self.max_seq_len:
            raise ValueError(
                "Sequence length must be between 1 "
                f"and {self.max_seq_len}"
            )

        # Identify padding positions
        padding_mask = shot_types == 0

        if padding_mask.all(dim=1).any():
            raise ValueError(
                "Every input sequence must have at least one shot"
            )

        # Generate positions for each shot
        positions = torch.arange(
            seq_len,
            device=shot_types.device
        ).unsqueeze(0).expand(batch_size, -1)

        # Combine shot type, direction, and position
        x = (
            self.shot_embedding(shot_types)
            + self.direction_embedding(directions)
            + self.position_embedding(positions)
        )

        # Process the previous shots using attention
        x = self.transformer(
            x,
            src_key_padding_mask=padding_mask
        )

        # Select the final real shot in each sequence
        lengths = (~padding_mask).sum(dim=1)
        batch_indices = torch.arange(
            batch_size,
            device=shot_types.device
        )

        context = x[batch_indices, lengths - 1]

        # Add serve context
        context = (
            context
            + self.serve_number_embedding(serve_numbers)
            + self.serve_direction_embedding(serve_directions)
        )

        # Add player context when enabled
        if self.use_player:
            if player_ids is None:
                raise ValueError("Player IDs are required")

            context = (
                context
                + self.player_embedding(player_ids)
            )

        # Add surface context when enabled
        if self.use_surface:
            if surface_ids is None:
                raise ValueError("Surface IDs are required")

            context = (
                context
                + self.surface_embedding(surface_ids)
            )

        context = self.layer_norm(context)

        # Predict the next shot type and direction
        type_logits = self.shot_type_head(context)
        direction_logits = self.direction_head(context)

        return type_logits, direction_logits


def load_vocab_sizes():
    """Load vocabulary sizes from our saved JSON file."""

    project_root = Path(__file__).resolve().parent.parent

    vocab_path = (
        project_root
        / "data"
        / "processed"
        / "vocabularies.json"
    )

    with open(vocab_path, "r", encoding="utf-8") as file:
        vocabularies = json.load(file)

    return {
        name: len(vocab)
        for name, vocab in vocabularies.items()
    }


if __name__ == "__main__":
    # Load the vocabularies we already created
    vocab_sizes = load_vocab_sizes()

    configurations = {
        "Sequence-only": (False, False),
        "Player-aware": (True, False),
        "Surface-aware": (False, True),
        "Player + Surface-aware": (True, True)
    }

    # Example batch with two rally histories
    # Zero represents padding
    shot_types = torch.tensor([
        [10, 2, 10],
        [2, 10, 0]
    ])

    directions = torch.tensor([
        [3, 5, 4],
        [4, 3, 0]
    ])

    serve_numbers = torch.tensor([1, 2])
    serve_directions = torch.tensor([2, 3])

    player_ids = torch.tensor([0, 0])
    surface_ids = torch.tensor([1, 2])

    for name, (use_player, use_surface) in configurations.items():
        model = TennisTransformer(
            vocab_sizes=vocab_sizes,
            use_player=use_player,
            use_surface=use_surface
        )

        model.eval()

        with torch.no_grad():
            type_logits, direction_logits = model(
                shot_types=shot_types,
                directions=directions,
                serve_numbers=serve_numbers,
                serve_directions=serve_directions,
                player_ids=player_ids,
                surface_ids=surface_ids
            )

        print(f"\n{name}")
        print("Shot type output:", type_logits.shape)
        print("Direction output:", direction_logits.shape)
        print(
            "Parameters:",
            f"{sum(p.numel() for p in model.parameters()):,}"
        )
