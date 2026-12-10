
"""
Build vocabularies for the tennis Transformer.

Vocabularies convert categorical information such as
player names, shot types, and surfaces into numerical IDs.

Only training data is used to create the vocabularies.
"""

import gzip
import json
from collections import Counter
from pathlib import Path


# Define project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

INPUT_PATH = PROCESSED_DIR / "train_sequences.jsonl.gz"
OUTPUT_PATH = PROCESSED_DIR / "vocabularies.json"


def build_vocabulary():
    """Create vocabularies using training data only."""

    shot_counts = Counter()
    player_counts = Counter()
    surface_counts = Counter()

    point_count = 0

    # Read the saved training sequences
    with gzip.open(INPUT_PATH, "rt", encoding="utf-8") as file:
        for line in file:
            point = json.loads(line)
            point_count += 1

            # Count players
            player_counts[point["server"]] += 1
            player_counts[point["returner"]] += 1

            # Count surfaces
            surface_counts[point["surface"]] += 1

            # Count shot types
            for shot in point["shots"]:
                shot_counts[shot["type"]] += 1

    # Create numerical IDs for shot types
    shot_vocab = {
        "<PAD>": 0,
        "<UNK>": 1
    }

    for shot_type in sorted(shot_counts):
        shot_vocab[shot_type] = len(shot_vocab)

    # Create numerical IDs for players
    player_vocab = {
        "<UNK>": 0
    }

    for player in sorted(player_counts):
        player_vocab[player] = len(player_vocab)

    # Create numerical IDs for surfaces
    surface_vocab = {
        "<UNK>": 0
    }

    for surface in sorted(surface_counts):
        surface_vocab[surface] = len(surface_vocab)

    # Direction codes are defined by the charting notation
    direction_vocab = {
        "<PAD>": 0,
        "<UNK>": 1,
        "0": 2,
        "1": 3,
        "2": 4,
        "3": 5
    }

    # Serve direction codes
    serve_direction_vocab = {
        "<UNK>": 0,
        "0": 1,
        "4": 2,
        "5": 3,
        "6": 4
    }

    # Combine vocabularies into one dictionary
    vocabularies = {
        "shot_type": shot_vocab,
        "direction": direction_vocab,
        "player": player_vocab,
        "surface": surface_vocab,
        "serve_direction": serve_direction_vocab
    }

    # Save vocabularies to a JSON file
    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(vocabularies, file, indent=4)

    # Display results
    print("Training points processed:", point_count)
    print("Unique shot types:", len(shot_counts))
    print("Unique players:", len(player_counts))
    print("Surfaces:", list(surface_counts.keys()))

    print("\nVocabulary sizes:")
    for name, vocab in vocabularies.items():
        print(f"{name}: {len(vocab)}")

    print("\nExample shot vocabulary:")
    print(shot_vocab)

    print("\nExample surface vocabulary:")
    print(surface_vocab)

    print("\nSaved vocabularies to:", OUTPUT_PATH)


if __name__ == "__main__":
    build_vocabulary()
