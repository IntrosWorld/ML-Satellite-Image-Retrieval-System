from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from ml_retrieval.data import SatelliteManifestDataset
from ml_retrieval.models import MultiModalRetrievalModel, supervised_contrastive_loss


def collate(batch):
    return {
        "image": torch.stack([item["image"] for item in batch]),
        "modality": [item["modality"] for item in batch],
        "scene_id": [item["scene_id"] for item in batch],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--backbone", default="resnet18")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out", default="outputs/model.pt")
    args = parser.parse_args()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    dataset = SatelliteManifestDataset(args.manifest, transform=transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MultiModalRetrievalModel(backbone_name=args.backbone, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)

    model.train()
    for epoch in range(args.epochs):
        pbar = tqdm(loader, desc=f"epoch {epoch + 1}/{args.epochs}")
        for batch in pbar:
            images = batch["image"].to(device)
            embeddings = []
            for i, modality in enumerate(batch["modality"]):
                output = model(images[i : i + 1], modality)
                embeddings.append(output["embedding"][0])
            embedding_tensor = torch.stack(embeddings)
            loss = supervised_contrastive_loss(embedding_tensor, batch["scene_id"])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            pbar.set_postfix(loss=float(loss.detach().cpu()))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "backbone": args.backbone}, out)
    print(f"saved checkpoint to {out}")


if __name__ == "__main__":
    main()

