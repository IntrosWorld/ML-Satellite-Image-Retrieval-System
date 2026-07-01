from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ml_retrieval.index import VectorIndex
from ml_retrieval.rerank import rerank_candidates


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", required=True)
    parser.add_argument("--query-embedding", required=True, help="1D .npy embedding for the query image")
    parser.add_argument("--query-labels", default="")
    parser.add_argument("--query-topology", default="")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--candidate-k", type=int, default=100)
    args = parser.parse_args()

    index_dir = Path(args.index)
    index = VectorIndex.load(index_dir)
    metadata = json.loads((index_dir / "metadata.json").read_text(encoding="utf-8"))
    gallery_embeddings = np.load(index_dir / "embeddings.npy")
    query_embedding = np.load(args.query_embedding).astype(np.float32)
    query_labels = set(label for label in args.query_labels.split("|") if label)
    query_topology = np.load(args.query_topology).astype(np.float32) if args.query_topology else None

    initial = index.search(query_embedding, top_k=args.candidate_k)
    candidate_indices = [item.index for item in initial]
    candidate_embeddings = gallery_embeddings[candidate_indices]
    candidate_labels = [set(metadata[i]["labels"]) for i in candidate_indices]

    topology_file = index_dir / "topologies.npy"
    topology_vectors = np.load(topology_file) if topology_file.exists() else None
    candidate_topologies = []
    for i in candidate_indices:
        topo_idx = metadata[i].get("topology_index")
        candidate_topologies.append(topology_vectors[topo_idx] if topology_vectors is not None and topo_idx is not None else None)

    reranked = rerank_candidates(
        query_embedding=query_embedding,
        candidate_embeddings=candidate_embeddings,
        query_labels=query_labels,
        candidate_labels=candidate_labels,
        query_topology=query_topology,
        candidate_topologies=candidate_topologies,
    )[: args.top_k]

    for local_idx, score in reranked:
        gallery_idx = candidate_indices[local_idx]
        print(json.dumps({"rank_score": score, **metadata[gallery_idx]}))


if __name__ == "__main__":
    main()

