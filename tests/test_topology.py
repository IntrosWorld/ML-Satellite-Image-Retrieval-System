import numpy as np

from ml_retrieval.topology import topology_fingerprint


def test_topology_fingerprint_is_normalized_and_stable():
    layout = np.zeros((16, 16), dtype=np.int32)
    layout[2:6, 2:6] = 1
    layout[9:14, 9:14] = 2

    vector = topology_fingerprint(layout, num_classes=3)

    assert vector.ndim == 1
    assert vector.size > 0
    assert np.isclose(np.linalg.norm(vector), 1.0)


def test_probability_layout_is_supported():
    probs = np.zeros((3, 8, 8), dtype=np.float32)
    probs[0] = 0.2
    probs[1, :, :4] = 0.9
    probs[2, :, 4:] = 0.9

    vector = topology_fingerprint(probs)

    assert vector.ndim == 1
    assert vector.size > 0

