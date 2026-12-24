# Graph Label Propagation

A dependency-free semi-supervised learning toolkit that propagates labels from a small set of known graph nodes to nearby unlabeled nodes using weighted message passing.

## Problem statement

In many machine learning problems, relationships between examples are easier to obtain than labels. Documents may share vocabulary, users may share connections, or images may be visually similar. Graph-based label propagation uses those relationships to extend a small labeled seed set across the similarity graph, reducing annotation effort.

## Features

- Binary semi-supervised classification on a weighted graph.
- Row-normalized iterative message passing over similarity edges.
- Fixed labeled seeds and probability estimates for unlabeled nodes.
- Configurable convergence tolerance and iteration limit.
- Convergence diagnostics and deterministic predictions.
- Validation for graph shape, weights, labels, and training parameters.
- CLI demonstration, sample graph data, and unit tests.

## Technology stack

- Python 3.10+
- Standard library: `argparse` and `dataclasses`
- No external runtime dependencies

## Installation

```bash
git clone https://github.com/mohan843/graph-label-propagation.git
cd graph-label-propagation
python -m unittest discover -s tests -v
```

## Execution

Run the built-in four-node example:

```bash
python label_propagation.py
```

Use the algorithm from Python:

```python
from label_propagation import propagate_labels

weights = [
    [0, 1, 0.2],
    [1, 0, 0.8],
    [0.2, 0.8, 0],
]
result = propagate_labels(weights, known=[0, None, 1])
print(result.probabilities)
print(result.labels)
```

Use `None` for unlabeled nodes and provide a square, non-negative similarity matrix. Labeled seed probabilities remain fixed during propagation.

## Sample output

```text
Probabilities: [0.0, 0.27, 0.608, 1.0]
Labels: [0, 0, 1, 1] | iterations: 16 | converged: True
```

The illustrative graph is stored in `data/sample_graph.csv` as source node, target node, and similarity weight columns.

## Project structure

```text
graph-label-propagation/
├── label_propagation.py
├── data/
│   └── sample_graph.csv
├── tests/
│   └── test_label_propagation.py
├── requirements.txt
└── README.md
```

## Future improvements

- Add multiclass label propagation and class-probability vectors.
- Support sparse graph representations for larger datasets.
- Add graph construction from embeddings or k-nearest neighbors.
- Compare synchronous and asynchronous propagation schedules.
- Add evaluation metrics using held-out labeled nodes.

## License

This project is released for educational and portfolio use.
