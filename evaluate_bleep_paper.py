#python evaluate_bleep_paper.py --slides-root ../data_spatial_omics/data/bleep_export --checkpoint bleep_checkpoints/best.pt --ref-slides 151507 151508 151509 151510 151669 151670 151671 151672 151673 151674 --query-slides 151675 --top-k 50 --aggregation weighted
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from dataset import CLIPDataset
from bleep_paper_model import BleepContrastiveModel


def find_image_file(slide_dir: Path) -> Path:
    for pattern in ("*.tif", "*.tiff", "*.png", "*.jpg", "*.jpeg"):
        files = sorted(slide_dir.glob(pattern))
        if files:
            return files[0]
    raise FileNotFoundError(f"No image file found in {slide_dir}")


def make_dataset(slide_dir: Path, is_train: bool = False) -> CLIPDataset:
    image_path = find_image_file(slide_dir)
    ds = CLIPDataset(
        image_path=str(image_path),
        spatial_pos_path=str(slide_dir / "tissue_positions_list.csv"),
        barcode_path=str(slide_dir / "barcodes.tsv"),
        reduced_mtx_path=str(slide_dir / "reduced_matrix.npy"),
    )
    ds.is_train = is_train
    return ds


def collate_fn(batch):
    return {
        "image": torch.stack([x["image"] for x in batch], dim=0),
        "reduced_expression": torch.stack([x["reduced_expression"] for x in batch], dim=0),
        "barcode": [x["barcode"] for x in batch],
    }


@torch.no_grad()
def embed_dataset(model: BleepContrastiveModel, loader: DataLoader, device: torch.device):
    img_embs = []
    ref_exprs = []
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        expr = batch["reduced_expression"].to(device, non_blocking=True)
        img_embs.append(model.encode_image(image).cpu())
        ref_exprs.append(expr.cpu())
    return torch.cat(img_embs, dim=0), torch.cat(ref_exprs, dim=0)


def pairwise_euclidean(query: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Return pairwise Euclidean distances with shape [n_query, n_ref]."""
    return torch.cdist(query, reference, p=2)


@torch.no_grad()
def retrieve_topk_average(
    query_img_embs: torch.Tensor,
    ref_img_embs: torch.Tensor,
    ref_expr: torch.Tensor,
    top_k: int = 50,
    aggregation: str = "average",
) -> torch.Tensor:
    if ref_img_embs.ndim != 2 or query_img_embs.ndim != 2:
        raise ValueError("Embeddings must be 2D tensors")

    top_k = max(1, min(int(top_k), ref_img_embs.size(0)))
    distances = pairwise_euclidean(query_img_embs, ref_img_embs)
    topk = torch.topk(distances, k=top_k, dim=1, largest=False)
    topk_idx = topk.indices
    topk_dist = topk.values

    preds = []
    for i in range(topk_idx.size(0)):
        neighbor_expr = ref_expr[topk_idx[i]]
        if aggregation == "simple":
            preds.append(neighbor_expr[0])
        elif aggregation == "weighted":
            weights = torch.softmax(-topk_dist[i], dim=0)
            preds.append((neighbor_expr * weights.unsqueeze(-1)).sum(dim=0))
        elif aggregation == "average":
            preds.append(neighbor_expr.mean(dim=0))
        else:
            raise ValueError(f"Unknown aggregation: {aggregation}")
    return torch.stack(preds, dim=0)


def safe_pearson_1d(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def gene_pcc(pred: np.ndarray, true: np.ndarray, gene_idx: np.ndarray | None = None) -> float:
    if gene_idx is None:
        gene_idx = np.arange(true.shape[1])
    vals = []
    for j in gene_idx:
        r = safe_pearson_1d(pred[:, j], true[:, j])
        if np.isfinite(r):
            vals.append(r)
    return float(np.mean(vals)) if vals else float("nan")


def spot_pcc(pred: np.ndarray, true: np.ndarray) -> float:
    vals = []
    for i in range(pred.shape[0]):
        r = safe_pearson_1d(pred[i], true[i])
        if np.isfinite(r):
            vals.append(r)
    return float(np.mean(vals)) if vals else float("nan")


def load_gene_list(path: Path) -> list[str]:
    return [g.strip() for g in path.read_text().splitlines() if g.strip()]


def parse_subsets(subset_args: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for item in subset_args:
        if "=" not in item:
            raise ValueError(f"Subset must look like name=/path/to/genes.txt, got: {item}")
        name, path = item.split("=", 1)
        out[name.strip()] = Path(path.strip())
    return out


def infer_model_args(checkpoint_path: Path) -> dict:
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        return {}
    return {
        "expression_dim": int(ckpt.get("expression_dim", 3467)),
        "projection_dim": int(ckpt.get("projection_dim", 256)),
        "temperature": float(ckpt.get("temperature", 1.0)),
        "use_smoothed_objective": bool(ckpt.get("smoothed_objective", True)),
        "image_encoder_name": str(ckpt.get("image_encoder_name", "resnet50")),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a BLEEP-style model with paper-faithful retrieval.")
    parser.add_argument("--slides-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--ref-slides", nargs="+", required=True)
    parser.add_argument("--query-slides", nargs="+", required=True)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--aggregation", choices=["average", "weighted", "simple"], default="average")
    parser.add_argument("--out-dir", default="bleep_eval_out")
    parser.add_argument(
        "--subset",
        action="append",
        default=[],
        help="Repeatable: name=/path/to/genes.txt. Example: --subset hvg50=hvg50.txt",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    slide_root = Path(args.slides_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model_kwargs = infer_model_args(Path(args.checkpoint))
    model = BleepContrastiveModel(**model_kwargs).to(device)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    cleaned = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(cleaned, strict=True)
    model.eval()

    ref_img_embs = []
    ref_exprs = []
    for slide in args.ref_slides:
        ds = make_dataset(slide_root / slide, is_train=False)
        loader = DataLoader(
            ds,
            batch_size=64,
            shuffle=False,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
            collate_fn=collate_fn,
        )
        img_e, expr = embed_dataset(model, loader, device)
        ref_img_embs.append(img_e)
        ref_exprs.append(expr)

    ref_img_embs = torch.cat(ref_img_embs, dim=0)
    ref_exprs = torch.cat(ref_exprs, dim=0)

    query_img_embs = []
    query_true = []
    query_barcodes: list[str] = []
    for slide in args.query_slides:
        ds = make_dataset(slide_root / slide, is_train=False)
        loader = DataLoader(
            ds,
            batch_size=64,
            shuffle=False,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
            collate_fn=collate_fn,
        )
        img_e, expr = embed_dataset(model, loader, device)
        query_img_embs.append(img_e)
        query_true.append(expr)
        query_barcodes.extend([f"{slide}:{b}" for b in ds.barcode_tsv.values[:, 0].tolist()])

    query_img_embs = torch.cat(query_img_embs, dim=0)
    query_true = torch.cat(query_true, dim=0)

    pred = retrieve_topk_average(
        query_img_embs=query_img_embs,
        ref_img_embs=ref_img_embs,
        ref_expr=ref_exprs,
        top_k=args.top_k,
        aggregation=args.aggregation,
    )

    pred_np = pred.numpy()
    true_np = query_true.numpy()

    results = {
        "overall_gene_pcc": gene_pcc(pred_np, true_np),
        "overall_spot_pcc": spot_pcc(pred_np, true_np),
    }

    gene_names = load_gene_list(slide_root / args.ref_slides[0] / "genes.txt")
    subset_map = parse_subsets(args.subset)
    for name, path in subset_map.items():
        subset_genes = load_gene_list(path)
        idx = [gene_names.index(g) for g in subset_genes if g in gene_names]
        if not idx:
            results[f"{name}_gene_pcc"] = float("nan")
            continue
        results[f"{name}_gene_pcc"] = gene_pcc(pred_np, true_np, np.asarray(idx))

    for k, v in results.items():
        print(f"{k}={v:.6f}")

    np.save(out_dir / "pred.npy", pred_np)
    np.save(out_dir / "true.npy", true_np)

    pd.DataFrame(
        {
            "barcode": query_barcodes,
            **{f"gene_{g}": pred_np[:, i] for i, g in enumerate(gene_names)},
        }
    ).to_csv(out_dir / "predictions.csv", index=False)

    pd.DataFrame(
        {
            "metric": list(results.keys()),
            "value": list(results.values()),
        }
    ).to_csv(out_dir / "metrics.csv", index=False)
    print("Total genes:", len(all_genes))
    print("HVG50 genes found:", len(hvg50_genes))

if __name__ == "__main__":
    main()
