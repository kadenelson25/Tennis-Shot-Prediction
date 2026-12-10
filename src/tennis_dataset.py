
"""
PyTorch dataset for tennis next-shot prediction.

Supports full and smaller experiment datasets.
"""

import gzip
import json
import random
from pathlib import Path

import torch
from torch.utils.data import (
    IterableDataset,
    DataLoader,
    get_worker_info
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def load_vocabularies():
    path = PROCESSED_DIR / "vocabularies.json"

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


class TennisDataset(IterableDataset):

    def __init__(
        self,
        split,
        vocabularies,
        max_seq_len=128,
        shuffle=False,
        shuffle_buffer_size=10000,
        seed=42,
        subset=False
    ):
        super().__init__()

        if split not in ("train", "val", "test"):
            raise ValueError("Invalid dataset split")

        if subset and split == "test":
            raise ValueError(
                "No test subset was created. "
                "Use the full held-out test dataset."
            )

        filename = (
            f"{split}_subset_sequences.jsonl.gz"
            if subset
            else f"{split}_sequences.jsonl.gz"
        )

        self.file_path = PROCESSED_DIR / filename

        if not self.file_path.exists():
            raise FileNotFoundError(self.file_path)

        self.vocab = vocabularies
        self.max_seq_len = max_seq_len
        self.shuffle = shuffle
        self.shuffle_buffer_size = shuffle_buffer_size
        self.seed = seed

    def encode_example(self, point, shot_index):
        shots = point["shots"]
        target = shots[shot_index]

        if target["direction"] not in ("1", "2", "3"):
            return None

        shot_vocab = self.vocab["shot_type"]
        direction_vocab = self.vocab["direction"]
        player_vocab = self.vocab["player"]
        surface_vocab = self.vocab["surface"]
        serve_vocab = self.vocab["serve_direction"]

        target_type = shot_vocab.get(target["type"])

        if target_type is None or target_type < 2:
            return None

        history = shots[
            max(0, shot_index - self.max_seq_len):shot_index
        ]

        shot_types = [
            shot_vocab.get(shot["type"], shot_vocab["<UNK>"])
            for shot in history
        ]

        directions = [
            direction_vocab.get(
                shot["direction"],
                direction_vocab["<UNK>"]
            )
            for shot in history
        ]

        return {
            "shot_types": shot_types,
            "directions": directions,
            "serve_number": int(point["serve_number"]),
            "serve_direction": serve_vocab.get(
                point["serve_direction"],
                serve_vocab["<UNK>"]
            ),
            "player_id": player_vocab.get(
                target["player"],
                player_vocab["<UNK>"]
            ),
            "surface_id": surface_vocab.get(
                point["surface"],
                surface_vocab["<UNK>"]
            ),
            "target_type": target_type,
            "target_direction": int(target["direction"]) - 1
        }

    def generate_examples(self):
        worker = get_worker_info()

        with gzip.open(
            self.file_path, "rt", encoding="utf-8"
        ) as file:

            for line_number, line in enumerate(file):

                if worker is not None:
                    if line_number % worker.num_workers != worker.id:
                        continue

                point = json.loads(line)
                shots = point["shots"]

                for i in range(1, len(shots)):
                    example = self.encode_example(point, i)

                    if example is not None:
                        yield example

    def __iter__(self):
        examples = self.generate_examples()

        if not self.shuffle:
            yield from examples
            return

        worker = get_worker_info()
        worker_id = worker.id if worker is not None else 0
        rng = random.Random(self.seed + worker_id)

        buffer = []

        for example in examples:
            if len(buffer) < self.shuffle_buffer_size:
                buffer.append(example)
                continue

            index = rng.randrange(len(buffer))
            yield buffer[index]
            buffer[index] = example

        rng.shuffle(buffer)
        yield from buffer


def collate_tennis_batch(batch):
    batch_size = len(batch)

    max_length = max(
        len(example["shot_types"])
        for example in batch
    )

    shot_types = torch.zeros(
        (batch_size, max_length),
        dtype=torch.long
    )

    directions = torch.zeros(
        (batch_size, max_length),
        dtype=torch.long
    )

    for i, example in enumerate(batch):
        length = len(example["shot_types"])

        shot_types[i, :length] = torch.tensor(
            example["shot_types"],
            dtype=torch.long
        )

        directions[i, :length] = torch.tensor(
            example["directions"],
            dtype=torch.long
        )

    return {
        "shot_types": shot_types,
        "directions": directions,
        "serve_numbers": torch.tensor(
            [x["serve_number"] for x in batch],
            dtype=torch.long
        ),
        "serve_directions": torch.tensor(
            [x["serve_direction"] for x in batch],
            dtype=torch.long
        ),
        "player_ids": torch.tensor(
            [x["player_id"] for x in batch],
            dtype=torch.long
        ),
        "surface_ids": torch.tensor(
            [x["surface_id"] for x in batch],
            dtype=torch.long
        ),
        "target_types": torch.tensor(
            [x["target_type"] for x in batch],
            dtype=torch.long
        ),
        "target_directions": torch.tensor(
            [x["target_direction"] for x in batch],
            dtype=torch.long
        )
    }


def create_dataloader(
    split,
    vocabularies,
    batch_size=64,
    max_seq_len=128,
    num_workers=0,
    subset=False
):
    dataset = TennisDataset(
        split=split,
        vocabularies=vocabularies,
        max_seq_len=max_seq_len,
        shuffle=(split == "train"),
        subset=subset
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=collate_tennis_batch,
        num_workers=num_workers
    )


if __name__ == "__main__":
    vocabularies = load_vocabularies()

    for split in ("train", "val"):
        loader = create_dataloader(
            split=split,
            vocabularies=vocabularies,
            batch_size=4,
            subset=True
        )

        batch = next(iter(loader))

        print(f"\n{split.upper()} SUBSET")
        print("File:", loader.dataset.file_path.name)
        print("Shot history shape:", batch["shot_types"].shape)
        print("Target shape:", batch["target_types"].shape)

    print("\nSubset DataLoader test complete.")
