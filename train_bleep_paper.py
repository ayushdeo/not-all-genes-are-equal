#python train_bleep_paper.py --slides-root ../data_spatial_omics/data/bleep_export --train-slides 151507 151508 151509 151510 151669 151670 151671 151672 151673 151674 --val-slides 151675 --epochs 5 --batch-size 64  
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader
from tqdm import tqdm

from dataset import CLIPDataset
from bleep_paper_model import BleepContrastiveModel


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def find_image_file(slide_dir: Path) -> Path:
    for pattern in ("*.tif", "*.tiff", "*.png", "*.jpg", "*.jpeg"):
        files = sorted(slide_dir.glob(pattern))
        if files:
            return files[0]
    raise FileNotFoundError(f"No image file found in {slide_dir}")


def make_dataset(slide_dir: Path, is_train: bool) -> CLIPDataset:
    image_path = find_image_file(slide_dir)
    ds = CLIPDataset(
        image_path=str(image_path),
        spatial_pos_path=str(slide_dir / "tissue_positions_list.csv"),
        barcode_path=str(slide_dir / "barcodes.tsv"),
        reduced_mtx_path=str(slide_dir / "reduced_matrix.npy"),
    )
    ds.is_train = is_train
    return ds


def make_concat_dataset(slide_root: Path, slide_names: list[str], is_train: bool) -> ConcatDataset:
    datasets = [make_dataset(slide_root / s, is_train=is_train) for s in slide_names]
    if not datasets:
        raise ValueError("No slides provided")
    return ConcatDataset(datasets)


def collate_fn(batch):
    return {
        "image": torch.stack([x["image"] for x in batch], dim=0),
        "reduced_expression": torch.stack([x["reduced_expression"] for x in batch], dim=0),
    }


@torch.no_grad()
def run_eval(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    total_n = 0
    for batch in tqdm(loader, desc="val", leave=False):
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        loss = model(batch)
        bs = batch["image"].size(0)
        total_loss += float(loss.item()) * bs
        total_n += bs
    return total_loss / max(total_n, 1)


def run_train_epoch(model: torch.nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, device: torch.device) -> float:
    model.train()
    total_loss = 0.0
    total_n = 0
    for batch in tqdm(loader, desc="train", leave=False):
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        loss = model(batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        bs = batch["image"].size(0)
        total_loss += float(loss.item()) * bs
        total_n += bs
    return total_loss / max(total_n, 1)


def infer_expression_dim(slide_root: Path, slide_name: str) -> int:
    arr = np.load(slide_root / slide_name / "reduced_matrix.npy")
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D reduced_matrix.npy, got shape {arr.shape}")
    
    print(f"[DEBUG] reduced_matrix shape for {slide_name}: {arr.shape}")
    
    # IMPORTANT: features = number of genes = second dimension
    return int(arr.shape[1])


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a BLEEP-style contrastive model.")
    parser.add_argument("--slides-root", required=True, help="Directory containing one subfolder per slide")
    parser.add_argument("--train-slides", nargs="+", required=True)
    parser.add_argument("--val-slides", nargs="+", required=True)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--projection-dim", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--image-encoder-name", default="resnet50")
    parser.add_argument("--no-smoothed-objective", dest="smoothed_objective", action="store_false")
    parser.add_argument("--smoothed-objective", dest="smoothed_objective", action="store_true")
    parser.set_defaults(smoothed_objective=True)
    parser.add_argument("--out", default="bleep_checkpoints/best.pt")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    slide_root = Path(args.slides_root)

    expr_dim = infer_expression_dim(slide_root, args.train_slides[0])

    train_ds = make_concat_dataset(slide_root, args.train_slides, is_train=True)
    val_ds = make_concat_dataset(slide_root, args.val_slides, is_train=False)
    # --- DEBUG CHECK: dataset vs inferred dim ---
    sample_expr = train_ds[0]["reduced_expression"]
    print(f"[DEBUG] sample expression shape: {sample_expr.shape}")
    print(f"[DEBUG] inferred expr_dim: {expr_dim}")

    if sample_expr.shape[-1] != expr_dim:
        raise ValueError(
            f"Mismatch: dataset expression dim {sample_expr.shape[-1]} != inferred {expr_dim}"
        )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        collate_fn=collate_fn,
    )

    model = BleepContrastiveModel(
        expression_dim=expr_dim,
        projection_dim=args.projection_dim,
        temperature=args.temperature,
        use_smoothed_objective=args.smoothed_objective,
        image_encoder_name=args.image_encoder_name,
    ).to(device)
    # --- FINAL SAFETY CHECK ---
    dataset_dim = train_ds[0]["reduced_expression"].shape[-1]
    if dataset_dim != expr_dim:
        raise ValueError(
            f"Model expects expression_dim={expr_dim}, but dataset gives {dataset_dim}"
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val = float("inf")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_loss = run_train_epoch(model, train_loader, optimizer, device)
        val_loss = run_eval(model, val_loader, device)
        print(f"epoch={epoch} train_loss={train_loss:.6f} val_loss={val_loss:.6f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "expression_dim": expr_dim,
                    "projection_dim": args.projection_dim,
                    "temperature": args.temperature,
                    "smoothed_objective": args.smoothed_objective,
                    "image_encoder_name": args.image_encoder_name,
                },
                out_path,
            )
            print(f"saved -> {out_path}")

    print(f"best_val_loss={best_val:.6f}")


if __name__ == "__main__":
    main()
