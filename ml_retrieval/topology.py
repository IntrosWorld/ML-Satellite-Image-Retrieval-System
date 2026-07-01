from __future__ import annotations

import numpy as np
from scipy import ndimage


def _class_map(layout: np.ndarray) -> np.ndarray:
    arr = np.asarray(layout)
    if arr.ndim == 3:
        return arr.argmax(axis=0).astype(np.int32)
    if arr.ndim == 2:
        return arr.astype(np.int32)
    raise ValueError("layout must be HxW class ids or CxHxW probabilities")


def _component_stats(binary: np.ndarray) -> tuple[float, float, float, float]:
    labeled, count = ndimage.label(binary)
    if count == 0:
        return 0.0, 0.0, 0.0, 0.0
    sizes = ndimage.sum(binary, labeled, index=np.arange(1, count + 1))
    largest = float(np.max(sizes)) / binary.size
    fragmentation = float(count) / max(float(binary.sum()), 1.0)
    filled = ndimage.binary_fill_holes(binary)
    holes = float(filled.sum() - binary.sum()) / binary.size

    ys, xs = np.where(binary)
    if len(xs) < 2:
        elongation = 0.0
    else:
        coords = np.column_stack([xs, ys]).astype(np.float32)
        cov = np.cov(coords, rowvar=False)
        eigvals = np.linalg.eigvalsh(cov)
        elongation = float(eigvals[-1] / max(eigvals[0], 1e-6))
        elongation = min(elongation / 50.0, 1.0)
    return float(count), largest, fragmentation, holes + elongation


def _adjacency_score(class_map: np.ndarray, class_a: int, class_b: int) -> float:
    a = class_map == class_a
    b = class_map == class_b
    if not a.any() or not b.any():
        return 0.0
    dilated_a = ndimage.binary_dilation(a, iterations=1)
    touch = np.logical_and(dilated_a, b).sum()
    return float(touch) / max(float(b.sum()), 1.0)


def topology_fingerprint(layout: np.ndarray, num_classes: int | None = None) -> np.ndarray:
    """Convert a semantic layout into a compact topology fingerprint.

    The vector contains per-class connected-component structure plus a small
    class-adjacency matrix. It is suitable for candidate reranking after FAISS.
    """

    cmap = _class_map(layout)
    classes = int(num_classes or (cmap.max() + 1))
    features: list[float] = []
    for class_id in range(classes):
        binary = cmap == class_id
        features.extend(_component_stats(binary))
        features.append(float(binary.mean()))

    for class_a in range(classes):
        for class_b in range(classes):
            if class_a != class_b:
                features.append(_adjacency_score(cmap, class_a, class_b))

    vector = np.asarray(features, dtype=np.float32)
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else vector

