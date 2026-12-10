
"""
Prepare Match Charting Project data for Transformer training.

Input:
    data/processed/train_points.pkl
    data/processed/val_points.pkl
    data/processed/test_points.pkl

Output:
    data/processed/train_sequences.jsonl.gz
    data/processed/val_sequences.jsonl.gz
    data/processed/test_sequences.jsonl.gz
"""

import gzip
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from shot_decoder import parse_rally, SERVE_DIRECTIONS


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Common serve-fault notation
SERVE_FAULT_PATTERN = r"[0456]\+?[nwdxeg!];?"


def extract_point_data(row):
    """
    Extract serve information and rally notation
    from a cleaned point record.
    """

    first = row["1st"]
    second = row["2nd"]

    if not isinstance(first, str) or not first:
        return None

    # Remove and count first-serve lets
    first_lets = len(first) - len(first.lstrip("c"))
    first = first.lstrip("c")

    if not first:
        return None

    # Check whether the first serve was a fault
    first_fault = bool(
        re.fullmatch(SERVE_FAULT_PATTERN, first)
    )

    if first_fault:
        if not isinstance(second, str) or not second:
            return None

        second_lets = len(second) - len(second.lstrip("c"))
        sequence = second.lstrip("c")

        # Exclude double faults
        if re.fullmatch(SERVE_FAULT_PATTERN, sequence):
            return None

        serve_number = 2
        serve_lets = first_lets + second_lets

    else:
        sequence = first
        serve_number = 1
        serve_lets = first_lets

    # Check the serve direction
    if not sequence or sequence[0] not in SERVE_DIRECTIONS:
        return None

    serve_direction = sequence[0]

    # Identify serve-and-volley notation
    serve_and_volley = (
        len(sequence) > 1 and sequence[1] == "+"
    )

    # Separate the rally from the serve
    rally = sequence[1:]

    if serve_and_volley:
        rally = rally[1:]

    # Exclude points without rally shots
    if not rally or rally in ("*", "#"):
        return None

    return {
        "serve_number": serve_number,
        "serve_direction": serve_direction,
        "serve_and_volley": serve_and_volley,
        "serve_lets": serve_lets,
        "rally": rally
    }


def prepare_point(row):
    """
    Decode one point and assign its rally shots
    to the correct players.
    """

    point_info = extract_point_data(row)

    if point_info is None:
        return None, "skipped"

    # Decode the rally
    try:
        shots = parse_rally(point_info["rally"])
    except ValueError:
        return None, "failed"

    if not shots:
        return None, "skipped"

    # Identify server and returner
    if row["Svr"] == 1:
        server = row["Player 1"]
        returner = row["Player 2"]

    elif row["Svr"] == 2:
        server = row["Player 2"]
        returner = row["Player 1"]

    else:
        return None, "skipped"

    # Check required metadata
    if any(
        pd.isna(value)
        for value in [server, returner, row["Surface"]]
    ):
        return None, "skipped"

    decoded_shots = []

    for i, shot in enumerate(shots):
        player = returner if i % 2 == 0 else server

        decoded_shots.append({
            "player": str(player),
            "type": shot["type"],
            "direction": shot["direction"],
            "depth": shot["depth"],
            "position": shot["position"],
            "approach": shot["approach"],
            "net_cord": shot["net_cord"],
            "stop_volley": shot["stop_volley"],
            "shank": shot["shank"],
            "error": shot["error"],
            "outcome": shot["outcome"]
        })

    # Store the complete decoded point
    record = {
        "match_id": str(row["match_id"]),
        "point": str(row["Pt"]),
        "server": str(server),
        "returner": str(returner),
        "surface": str(row["Surface"]),
        "serve_number": point_info["serve_number"],
        "serve_direction": point_info["serve_direction"],
        "serve_and_volley": point_info["serve_and_volley"],
        "serve_lets": point_info["serve_lets"],
        "shots": decoded_shots
    }

    return record, "parsed"


def iter_prediction_examples(point):
    """
    Generate next-shot prediction examples from
    one decoded point without using future shots.
    """

    shots = point["shots"]

    for i in range(1, len(shots)):
        target = shots[i]

        if target["direction"] not in ("1", "2", "3"):
            continue

        yield {
            "match_id": point["match_id"],
            "point": point["point"],
            "player": target["player"],
            "surface": point["surface"],
            "serve_number": point["serve_number"],
            "serve_direction": point["serve_direction"],
            "serve_and_volley": point["serve_and_volley"],
            "shot_history": shots[:i],
            "target_type": target["type"],
            "target_direction": target["direction"]
        }


def process_split(name):
    """
    Process one saved dataset split.

    Save one decoded point per line to avoid
    keeping all decoded shots in memory.
    """

    input_path = PROCESSED_DIR / f"{name}_points.pkl"
    output_path = PROCESSED_DIR / f"{name}_sequences.jsonl.gz"

    points = pd.read_pickle(input_path)

    counts = Counter()
    preview = []

    columns = [
        "match_id", "Pt", "Svr", "1st", "2nd",
        "Player 1", "Player 2", "Surface"
    ]

    with gzip.open(output_path, "wt", encoding="utf-8") as output:

        for values in points[columns].itertuples(
            index=False, name=None
        ):
            row = dict(zip(columns, values))

            point, status = prepare_point(row)
            counts[status] += 1

            if status != "parsed":
                continue

            counts["shots"] += len(point["shots"])

            # Count usable next-shot prediction examples
            counts["examples"] += sum(
                1 for _ in iter_prediction_examples(point)
            )

            # Save the decoded point
            output.write(json.dumps(point) + "\n")

            if len(preview) < 2:
                preview.append(point)

    print(f"\n{name.upper()} RESULTS")
    print("Total points:", len(points))
    print("Parsed points:", counts["parsed"])
    print("Failed points:", counts["failed"])
    print("Skipped points:", counts["skipped"])
    print("Decoded shots:", counts["shots"])
    print("Prediction examples:", counts["examples"])
    print("Saved:", output_path.name)

    return preview


def main():
    """Prepare all three dataset splits."""

    for name in ["train", "val", "test"]:
        preview = process_split(name)

        if name == "train" and preview:
            print("\nExample decoded training point:")
            print(json.dumps(preview[0], indent=2))

    print("\nSequence preparation complete.")


if __name__ == "__main__":
    main()
