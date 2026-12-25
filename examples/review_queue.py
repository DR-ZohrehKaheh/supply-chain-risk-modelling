"""Compare two transparent ranking rules on six invented products."""
import argparse
from fractions import Fraction


HISTORY = {"A": (10, 20), "B": (20, 29), "C": (13, 21),
           "D": (16, 23), "E": (12, 14), "F": (21, 22)}
LINKS = [("A", "D"), ("B", "D"), ("C", "D")]
NEXT_PERIOD_LABELS = {"B", "D", "F"}


def rank(history, edges, weight):
    changes = {key: last - first for key, (first, last) in history.items()}
    scores = changes.copy()
    for left, right in edges:
        scores[left] += weight * changes[right]
        scores[right] += weight * changes[left]
    return sorted(scores, key=lambda key: (-scores[key], key))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capacity", type=int, choices=range(1, len(HISTORY) + 1), default=3)
    capacity = parser.parse_args().capacity
    for name, weight in [("History only", 0), ("With product links", 0.3)]:
        queue = rank(HISTORY, LINKS, weight)[:capacity]
        hits = NEXT_PERIOD_LABELS.intersection(queue)
        print(f"{name}: {', '.join(queue)} | hits {len(hits)} | "
              f"precision at {capacity} = {Fraction(len(hits), capacity)}")
        if capacity == 3:
            expected = (["A", "B", "C"], 1) if weight == 0 else (["D", "A", "B"], 2)
            if (queue, len(hits)) != expected:
                raise RuntimeError("The worked example and computed queue disagree.")


if __name__ == "__main__":
    main()

