# ML Satellite Image Retrieval System

Practical ML implementation scaffold for cross-sensor satellite image retrieval across Optical, SAR, and Multispectral imagery.

The implementation follows the project architecture discussed for the hackathon:

- Modality-specific image encoders.
- Shared semantic embedding space.
- FAISS or NumPy nearest-neighbor retrieval.
- Land-cover semantic similarity.
- Topology-preserving semantic layout fingerprints.
- Weighted reranking for final Top-5 and Top-10 retrieval.

## Repository Structure

```text
ml_retrieval/
  data.py              Dataset manifest loader
  models.py            PyTorch retrieval model
  topology.py          Semantic layout topology fingerprints
  index.py             FAISS-compatible vector search
  rerank.py            Embedding + label + topology reranking
scripts/
  train.py             Minimal contrastive training entry point
  build_index.py       Build gallery embedding index
  retrieve.py          Query an index and rerank results
tests/
  test_topology.py
  test_rerank.py
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

For GPU training, install the PyTorch build that matches your CUDA version from the official PyTorch install selector.

## Dataset Format

Use a CSV manifest so the code can support SEN12MS, BigEarthNet, or a custom subset.

```csv
image_path,modality,scene_id,labels,mask_path
data/sample/s1_001.png,SAR,scene_001,urban|water|vegetation,data/sample/mask_001.npy
data/sample/s2_001.png,Multispectral,scene_001,urban|water|vegetation,data/sample/mask_001.npy
```

Columns:

- `image_path`: path to image.
- `modality`: `Optical`, `SAR`, or `Multispectral`.
- `scene_id`: shared scene/group id for positive pairs.
- `labels`: pipe-separated land-cover labels.
- `mask_path`: optional `.npy` semantic layout map, either `H x W` class ids or `C x H x W` probabilities.

## Training

```bash
python scripts/train.py --manifest data/train_manifest.csv --epochs 3 --batch-size 16
```

## Build Retrieval Index

```bash
python scripts/build_index.py --manifest data/gallery_manifest.csv --checkpoint outputs/model.pt --out outputs/gallery_index
```

## Retrieve Top-K

```bash
python scripts/retrieve.py --query path/to/query.png --query-modality Optical --index outputs/gallery_index --top-k 10
```

## Practical Notes

- Start with a subset of 10,000 to 50,000 image triplets.
- Use ResNet18 first for fast experiments.
- Switch to `timm` Swin V2 backbone after the retrieval pipeline works.
- Topology reranking is applied after candidate retrieval, so it is cheap and practical.

