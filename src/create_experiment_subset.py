
"""
Create reproducible, surface-stratified subsets for
the tennis Transformer experiments.

Selects complete matches rather than individual shots.

Original datasets are preserved.
"""

import gzip
import json
import random
from collections import defaultdict, Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

SEED = 42

TARGET_EXAMPLES = {
    "train": 300_000,
    "val": 45_000
}


def count_examples(point):
    """Count usable next-shot prediction targets."""

    shots = point["shots"]

    return sum(
        1
        for shot in shots[1:]
        if shot["direction"] in ("1", "2", "3")
    )


def create_subset(split, target_examples):
    """Select complete matches with surface stratification."""

    input_path = (
        PROCESSED_DIR / f"{split}_sequences.jsonl.gz"
    )

    output_path = (
        PROCESSED_DIR / f"{split}_subset_sequences.jsonl.gz"
    )

    # Collect example counts for each match
    match_info = {}

    with gzip.open(input_path, "rt", encoding="utf-8") as file:
        for line in file:
            point = json.loads(line)
            match_id = point["match_id"]

            if match_id not in match_info:
                match_info[match_id] = {
                    "surface": point["surface"],
                    "examples": 0
                }

            match_info[match_id]["examples"] += (
                count_examples(point)
            )

    # Organize matches by surface
    surface_matches = defaultdict(list)
    surface_counts = Counter()

    for match_id, info in match_info.items():
        surface = info["surface"]

        surface_matches[surface].append(match_id)
        surface_counts[surface] += info["examples"]

    total_available = sum(surface_counts.values())

    rng = random.Random(SEED)
    selected_matches = set()

    # Select approximately proportional samples
    for surface, match_ids in sorted(
        surface_matches.items()
    ):

        rng.shuffle(match_ids)

        proportion = (
            surface_counts[surface] / total_available
        )

        surface_target = round(
            target_examples * proportion
        )

        selected_count = 0

        for match_id in match_ids:
            if selected_count >= surface_target:
                break

            selected_matches.add(match_id)

            selected_count += (
                match_info[match_id]["examples"]
            )

    # Save all points from selected matches
    counts = Counter()
    selected_surfaces = Counter()

    with gzip.open(
        input_path, "rt", encoding="utf-8"
    ) as source, gzip.open(
        output_path, "wt", encoding="utf-8"
    ) as destination:

        for line in source:
            point = json.loads(line)

            if point["match_id"] not in selected_matches:
                continue

            destination.write(line)

            counts["points"] += 1
            counts["shots"] += len(point["shots"])

            example_count = count_examples(point)

            counts["examples"] += example_count

            selected_surfaces[
                point["surface"]
            ] += example_count

    print(f"\n{split.upper()} SUBSET")
    print("Selected matches:", len(selected_matches))
    print("Selected points:", counts["points"])
    print("Decoded shots:", counts["shots"])
    print("Prediction examples:", counts["examples"])

    print("\nExamples by surface:")
    for surface, count in selected_surfaces.items():
        print(f"{surface}: {count:,}")

    print("\nSaved:", output_path.name)


def main():
    for split, target in TARGET_EXAMPLES.items():
        create_subset(split, target)

    print("\nExperiment subsets created successfully.")


if __name__ == "__main__":
    main()
