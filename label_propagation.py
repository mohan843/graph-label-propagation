"""Semi-supervised graph label propagation for binary classification."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class PropagationResult:
    probabilities: tuple[float, ...]
    labels: tuple[int, ...]
    iterations: int
    converged: bool


def _validate(weights: Sequence[Sequence[float]], known: Sequence[int | None]) -> None:
    if not weights or len(weights) != len(known):
        raise ValueError("weights and known labels must describe the same non-empty graph")
    n = len(weights)
    if any(len(row) != n for row in weights):
        raise ValueError("weights must be a square matrix")
    if any(value < 0 for row in weights for value in row):
        raise ValueError("edge weights must be non-negative")
    if any(label not in (None, 0, 1) for label in known):
        raise ValueError("known labels must be None, 0, or 1")
    if not any(label is not None for label in known):
        raise ValueError("at least one known label is required")


def propagate_labels(
    weights: Sequence[Sequence[float]], known: Sequence[int | None], *,
    max_iterations: int = 100, tolerance: float = 1e-6
) -> PropagationResult:
    """Propagate fixed seed labels over a weighted graph."""
    _validate(weights, known)
    if max_iterations <= 0 or tolerance <= 0:
        raise ValueError("max_iterations and tolerance must be positive")
    n = len(known)
    probabilities = [0.5 if label is None else float(label) for label in known]
    converged = False
    iterations = 0
    for iterations in range(1, max_iterations + 1):
        updated = probabilities[:]
        for node in range(n):
            if known[node] is not None:
                continue
            total = sum(weights[node])
            if total > 0:
                updated[node] = sum(weights[node][neighbor] * probabilities[neighbor] for neighbor in range(n)) / total
        delta = max(abs(left - right) for left, right in zip(updated, probabilities))
        probabilities = updated
        if delta < tolerance:
            converged = True
            break
    labels = tuple(int(probability >= 0.5) for probability in probabilities)
    return PropagationResult(tuple(probabilities), labels, iterations, converged)


def main() -> None:
    parser = argparse.ArgumentParser(description="Propagate labels through a weighted similarity graph")
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    weights = [
        [0, 1, 0.2, 0], [1, 0, 0.8, 0], [0.2, 0.8, 0, 1], [0, 0, 1, 0],
    ]
    result = propagate_labels(weights, [0, None, None, 1], max_iterations=args.iterations)
    print(f"Probabilities: {[round(value, 3) for value in result.probabilities]}")
    print(f"Labels: {list(result.labels)} | iterations: {result.iterations} | converged: {result.converged}")


if __name__ == "__main__":
    main()
