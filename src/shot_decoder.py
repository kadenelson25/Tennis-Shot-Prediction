
# Match Charting Project shot notation

SHOT_TYPES = {
    "f": "Forehand",
    "b": "Backhand",
    "r": "Forehand slice",
    "s": "Backhand slice",
    "v": "Forehand volley",
    "z": "Backhand volley",
    "o": "Overhead",
    "p": "Backhand overhead",
    "u": "Forehand drop shot",
    "y": "Backhand drop shot",
    "l": "Forehand lob",
    "m": "Backhand lob",
    "h": "Forehand half-volley",
    "i": "Backhand half-volley",
    "j": "Forehand swinging volley",
    "k": "Backhand swinging volley",
    "t": "Trick shot",
    "q": "Unknown shot"
}

SHOT_DIRECTIONS = {
    "0": "Unknown",
    "1": "Right side",
    "2": "Middle",
    "3": "Left side"
}

SERVE_DIRECTIONS = {
    "0": "Unknown",
    "4": "Wide",
    "5": "Body",
    "6": "Down the T"
}

RETURN_DEPTHS = {
    "0": "Unknown",
    "7": "Short",
    "8": "Medium",
    "9": "Deep"
}

ERROR_TYPES = {
    "n": "Net",
    "w": "Wide",
    "d": "Deep",
    "x": "Wide and deep",
    "e": "Unknown error",
    "!": "Shank"
}

RALLY_OUTCOMES = {
    "*": "Winner",
    "@": "Unforced error",
    "#": "Forced error"
}


def parse_rally(rally):
    """Convert an encoded rally into structured shots."""

    if not isinstance(rally, str) or not rally:
        return []

    shots = []
    i = 0

    while i < len(rally):
        shot_code = rally[i]

        if shot_code not in SHOT_TYPES:
            raise ValueError(
                f"Unexpected character: {shot_code}"
            )

        shot = {
            "type": SHOT_TYPES[shot_code],
            "direction": None,
            "depth": None,
            "position": None,
            "approach": False,
            "net_cord": False,
            "stop_volley": False,
            "shank": False,
            "error": None,
            "outcome": None
        }

        i += 1

        # Process annotations until the next shot begins
        while i < len(rally):
            char = rally[i]

            if char in SHOT_TYPES:
                break

            if char in ("1", "2", "3", "0"):
                if shot["direction"] is not None:
                    raise ValueError(
                        "Multiple shot directions"
                    )
                shot["direction"] = char

            elif char in ("7", "8", "9"):
                if shot["depth"] is not None:
                    raise ValueError(
                        "Multiple depth codes"
                    )
                shot["depth"] = char

            elif char == "+":
                shot["approach"] = True

            elif char == "-":
                shot["position"] = "Net"

            elif char == "=":
                shot["position"] = "Baseline"

            elif char == ";":
                shot["net_cord"] = True

            elif char == "^":
                shot["stop_volley"] = True

            elif char == "!":
                shot["shank"] = True

            elif char in ERROR_TYPES:
                if shot["error"] is not None:
                    raise ValueError(
                        "Multiple error codes"
                    )
                shot["error"] = ERROR_TYPES[char]

            elif char in RALLY_OUTCOMES:
                if shot["outcome"] is not None:
                    raise ValueError(
                        "Multiple rally outcomes"
                    )
                shot["outcome"] = RALLY_OUTCOMES[char]

            else:
                raise ValueError(
                    f"Unexpected character: {char}"
                )

            i += 1

            # Once an outcome appears, only a trailing
            # error annotation is permitted
            if shot["outcome"] is not None:
                if i < len(rally):
                    next_char = rally[i]

                    if (
                        next_char in ERROR_TYPES
                        and next_char != "!"
                        and shot["error"] is None
                        and i == len(rally) - 1
                    ):
                        shot["error"] = ERROR_TYPES[next_char]
                        i += 1

                    else:
                        raise ValueError(
                            "Unexpected notation after outcome"
                        )

                break

        shots.append(shot)

    return shots


if __name__ == "__main__":
    examples = [
        "b18f2b3n@",
        "b91b2b3f2f1s2f+1b1*",
        "s2j38+b2v17*",
        "f!3#",
        "b1#w"
    ]

    for example in examples:
        print(f"\nRally: {example}")

        try:
            decoded = parse_rally(example)

            for shot in decoded:
                print(shot)

        except ValueError as error:
            print("Parsing failed:", error)
