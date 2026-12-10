
from shot_decoder import parse_rally


def test_rally_decoder():
    test_cases = {
        "b18f2b3n@": 3,
        "f1b3*": 2,
        "f2n@": 1,
        "b+2f3*": 2,
        "f-1b3*": 2,
        "f;1b2*": 2,
        "z^2*": 1,
        "fbh*": 3
    }

    for rally, expected_count in test_cases.items():
        try:
            shots = parse_rally(rally)

            assert len(shots) == expected_count

            print(f"PASS: {rally}")

        except (AssertionError, ValueError) as error:
            print(f"FAIL: {rally} - {error}")


def test_shot_attributes():
    shots = parse_rally("b18f2b3n@")

    assert shots[0]["type"] == "Backhand"
    assert shots[0]["direction"] == "1"
    assert shots[0]["depth"] == "8"

    assert shots[1]["type"] == "Forehand"
    assert shots[1]["direction"] == "2"

    assert shots[2]["type"] == "Backhand"
    assert shots[2]["direction"] == "3"
    assert shots[2]["error"] == "Net"
    assert shots[2]["outcome"] == "Unforced error"

    print("PASS: Shot attributes")


if __name__ == "__main__":
    test_rally_decoder()
    test_shot_attributes()
