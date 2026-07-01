import numpy as np

from ml_retrieval.rerank import rerank_candidates


def test_rerank_prefers_semantic_and_topology_match():
    query = np.array([1.0, 0.0], dtype=np.float32)
    candidates = np.array([[0.8, 0.2], [0.75, 0.25]], dtype=np.float32)
    ranked = rerank_candidates(
        query_embedding=query,
        candidate_embeddings=candidates,
        query_labels={"urban", "water"},
        candidate_labels=[{"urban"}, {"urban", "water"}],
        query_topology=np.array([1.0, 0.0], dtype=np.float32),
        candidate_topologies=[
            np.array([0.0, 1.0], dtype=np.float32),
            np.array([1.0, 0.0], dtype=np.float32),
        ],
    )

    assert ranked[0][0] == 1

