"""Utilities for building graphs from arbitrary fixed-width embeddings.

This module is intentionally independent of datasets, labels, modalities, and
GNN libraries. Nodes correspond to rows in ``embeddings``; edge indices refer
to those row positions.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from sklearn.neighbors import NearestNeighbors


@dataclass(frozen=True)
class EmbeddingGraph:
    """A weighted graph whose nodes correspond to embedding rows.

    ``edge_index`` is a NumPy int64 array with shape ``(2, E)``. PyTorch
    adapters can convert it to ``torch.long`` when they consume the graph.
    """

    edge_index: NDArray[np.int64]  # shape (2, number_of_edges)
    edge_weight: NDArray[np.float32]  # cosine similarity or metric distance
    num_nodes: int


def build_knn_graph(
    embeddings: NDArray,
    k: int = 10,
    metric: str = "cosine",
    symmetrize: Literal["union", "mutual"] = "union",
) -> EmbeddingGraph:
    """Build a weighted k-nearest-neighbor graph from an ``(n, d)`` array.

    ``union`` keeps an edge when either node selects the other; ``mutual``
    keeps it only when both select each other. Self-edges are omitted. For the
    cosine metric, edge weights are cosine similarities; otherwise they are
    distances in the requested metric.

    The returned node indices are row positions, so callers can preserve their
    own item IDs separately. This works with any modality or embedding model
    as long as all rows have the same finite dimensionality.
    """
    values = np.asarray(embeddings, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError(f"embeddings must be a 2D array, got shape {values.shape}")
    if values.shape[0] < 2:
        raise ValueError("at least two embeddings are required to build a graph")
    if values.shape[1] == 0:
        raise ValueError("embeddings must have at least one feature")
    if not np.isfinite(values).all():
        raise ValueError("embeddings must contain only finite values")
    if not 1 <= k < len(values):
        raise ValueError(f"k must be between 1 and {len(values) - 1}, got {k}")
    if symmetrize not in ("union", "mutual"):
        raise ValueError("symmetrize must be 'union' or 'mutual'")

    neighbors = NearestNeighbors(n_neighbors=k + 1, metric=metric)
    neighbors.fit(values)
    distances, indices = neighbors.kneighbors(values)

    # Drop each node itself; duplicate vectors can make self absent from a
    # tied neighbor list, so explicitly filter by row index.
    directed: dict[tuple[int, int], float] = {}
    for source, (row_indices, row_distances) in enumerate(zip(indices, distances)):
        selected = [(int(i), float(d)) for i, d in zip(row_indices, row_distances) if i != source]
        for target, distance in selected[:k]:
            directed[(source, target)] = distance

    pairs: dict[tuple[int, int], float] = {}
    for (source, target), distance in directed.items():
        reverse = directed.get((target, source))
        if symmetrize == "mutual" and reverse is None:
            continue
        # For a union graph, retain the strongest (smallest-distance) view of
        # a reciprocal pair; this also makes edge weights deterministic.
        best_distance = min(distance, reverse) if reverse is not None else distance
        pair = (min(source, target), max(source, target))
        pairs[pair] = min(pairs.get(pair, best_distance), best_distance)

    edges: list[tuple[int, int]] = []
    weights: list[float] = []
    for (left, right), distance in sorted(pairs.items()):
        weight = 1.0 - distance if metric == "cosine" else distance
        edges.extend(((left, right), (right, left)))
        weights.extend((weight, weight))

    edge_index = np.asarray(edges, dtype=np.int64).T if edges else np.empty((2, 0), dtype=np.int64)
    return EmbeddingGraph(edge_index=edge_index,
                          edge_weight=np.asarray(weights, dtype=np.float32),
                          num_nodes=len(values))
