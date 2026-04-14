#python bleep_paper_prepare.py --h5ad ../data_spatial_omics/data/adata_preprocessed.h5ad --images-dir ../data_spatial_omics/data/images --out-dir ../data_spatial_omics/data/bleep_export --use-harmony   
from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

try:
    import anndata as ad
    import scanpy as sc
except Exception as exc:  # pragma: no cover - environment dependent
    ad = None
    sc = None
    _ANNDATA_IMPORT_ERROR = exc
else:
    _ANNDATA_IMPORT_ERROR = None

try:
    import harmonypy as hm
except Exception as exc:  # pragma: no cover - environment dependent
    hm = None
    _HARMONY_IMPORT_ERROR = exc
else:
    _HARMONY_IMPORT_ERROR = None


def _require_scanpy() -> None:
    if ad is None or sc is None:
        raise RuntimeError(
            "This script requires anndata and scanpy. Install them before running."
        ) from _ANNDATA_IMPORT_ERROR


def _read_gene_list(path: Path) -> list[str]:
    genes = [g.strip() for g in path.read_text().splitlines() if g.strip()]
    if not genes:
        raise ValueError(f"No genes found in {path}")
    return genes


def _find_image_file(images_dir: Path, slide_name: str) -> Path:
    candidates: list[Path] = []
    for ext in (".tif", ".tiff", ".png", ".jpg", ".jpeg"):
        candidates.extend(sorted(images_dir.glob(f"{slide_name}*{ext}")))
        candidates.extend(sorted(images_dir.glob(f"{slide_name}{ext}")))
    if not candidates:
        raise FileNotFoundError(f"No image found for slide {slide_name} in {images_dir}")
    return candidates[0]


def _as_dense(x) -> np.ndarray:
    return x.toarray() if hasattr(x, "toarray") else np.asarray(x)


def _normalize_and_log1p(adata_slice: "ad.AnnData", target_sum: float = 1e4) -> "ad.AnnData":
    adata_slice = adata_slice.copy()
    sc.pp.normalize_total(adata_slice, target_sum=target_sum)
    sc.pp.log1p(adata_slice)
    return adata_slice


def _sorted_slide_subset(
    adata: "ad.AnnData",
    *,
    sample_col: str,
    slide_name: str,
    barcode_col: str,
) -> "ad.AnnData":
    slide = adata[adata.obs[sample_col].astype(str) == str(slide_name)].copy()
    if slide.n_obs == 0:
        raise ValueError(f"No spots found for slide {slide_name}")

    if barcode_col not in slide.obs.columns:
        raise KeyError(f"Missing obs column: {barcode_col}")

    obs = slide.obs.copy()
    obs[barcode_col] = obs[barcode_col].astype(str)
    obs = obs.sort_values(barcode_col).reset_index(drop=False)
    return slide[obs["index"].tolist(), :].copy()


def _compute_union_hvgs(
    slides: list["ad.AnnData"],
    *,
    n_top_genes: int,
    hvg_flavor: str,
) -> np.ndarray:
    hvg_masks: list[np.ndarray] = []
    for slide in slides:
        normalized = _normalize_and_log1p(slide)
        sc.pp.highly_variable_genes(
            normalized,
            n_top_genes=n_top_genes,
            flavor=hvg_flavor,
            subset=False,
        )
        hvg_masks.append(np.asarray(normalized.var["highly_variable"], dtype=bool))

    union_mask = hvg_masks[0].copy()
    for mask in hvg_masks[1:]:
        union_mask |= mask
    return union_mask


def _save_slide_exports(
    slide: "ad.AnnData",
    *,
    slide_name: str,
    image_path: Path,
    out_dir: Path,
    gene_names: list[str],
    reduced_matrix: np.ndarray,
    sample_col: str,
    barcode_col: str,
    array_row_col: str,
    array_col_col: str,
    px_row_col: str,
    px_col_col: str,
    save_reduced_name: str,
) -> None:
    slide_out = out_dir / str(slide_name)
    slide_out.mkdir(parents=True, exist_ok=True)

    np.save(slide_out / save_reduced_name, reduced_matrix.astype(np.float32))
    if save_reduced_name != "reduced_matrix.npy":
        np.save(slide_out / "reduced_matrix.npy", reduced_matrix.astype(np.float32))
    np.save(slide_out / "harmony_matrix.npy", reduced_matrix.astype(np.float32))
    np.save(slide_out / "hvg_matrix.npy", reduced_matrix.astype(np.float32))

    (slide_out / "genes.txt").write_text("\n".join(gene_names) + "\n")

    barcodes = slide.obs[barcode_col].astype(str).tolist()
    (slide_out / "barcodes.tsv").write_text("\n".join(barcodes) + "\n")

    in_tissue = slide.obs["in_tissue"].values if "in_tissue" in slide.obs.columns else np.ones(slide.n_obs, dtype=int)
    array_row = slide.obs[array_row_col].values if array_row_col in slide.obs.columns else np.zeros(slide.n_obs, dtype=int)
    array_col = slide.obs[array_col_col].values if array_col_col in slide.obs.columns else np.zeros(slide.n_obs, dtype=int)

    px_row_source = next((c for c in (px_row_col, "px_row_in_fullres", "pxl_row", "px_row", "pixel_row", "image_row") if c in slide.obs.columns), None)
    px_col_source = next((c for c in (px_col_col, "px_col_in_fullres", "pxl_col", "px_col", "pixel_col", "image_col") if c in slide.obs.columns), None)
    px_row = slide.obs[px_row_source].values if px_row_source is not None else np.zeros(slide.n_obs, dtype=float)
    px_col = slide.obs[px_col_source].values if px_col_source is not None else np.zeros(slide.n_obs, dtype=float)

    pd.DataFrame(
        {
            0: barcodes,
            1: in_tissue,
            2: array_row,
            3: array_col,
            4: px_row,
            5: px_col,
        }
    ).to_csv(slide_out / "tissue_positions_list.csv", header=False, index=False)

    image_link = slide_out / image_path.name
    if image_link.exists():
        image_link.unlink()
    try:
        image_link.symlink_to(image_path.resolve())
    except OSError:
        shutil.copy2(image_path, image_link)


def main() -> None:
    _require_scanpy()

    parser = argparse.ArgumentParser(description="Prepare BLEEP-style exports with union HVGs and optional Harmony batch correction.")
    parser.add_argument("--h5ad", required=True)
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--gene-list", default=None, help="Optional text file of allowed genes; used only for validation.")
    parser.add_argument("--sample-col", default="sample_name")
    parser.add_argument("--barcode-col", default="barcode")
    parser.add_argument("--array-row-col", default="array_row")
    parser.add_argument("--array-col-col", default="array_col")
    parser.add_argument("--px-row-col", default="pxl_row_in_fullres")
    parser.add_argument("--px-col-col", default="pxl_col_in_fullres")
    parser.add_argument("--n-top-genes", type=int, default=1000)
    parser.add_argument("--hvg-flavor", default="seurat")
    parser.add_argument("--target-sum", type=float, default=1e4)
    parser.add_argument("--use-harmony", action="store_true", help="Apply Harmony batch correction across slides.")
    parser.add_argument("--no-harmony", dest="use_harmony", action="store_false")
    parser.set_defaults(use_harmony=True)
    parser.add_argument("--harmony-batch-key", default="dataset")
    args = parser.parse_args()

    if args.use_harmony and hm is None:
        raise RuntimeError(
            "Harmony correction was requested but harmonypy is not installed. Install harmonypy or rerun with --no-harmony."
        ) from _HARMONY_IMPORT_ERROR

    adata = ad.read_h5ad(args.h5ad)
    gene_names = _read_gene_list(Path(args.gene_list)) if args.gene_list else None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    slide_names = sorted(adata.obs[args.sample_col].astype(str).unique().tolist())
    if not slide_names:
        raise ValueError(f"No slides found in {args.h5ad} using sample column {args.sample_col}")

    slides = [
        _sorted_slide_subset(adata, sample_col=args.sample_col, slide_name=s, barcode_col=args.barcode_col)
        for s in slide_names
    ]

    var_names = slides[0].var_names.astype(str).tolist()

    union_mask = _compute_union_hvgs(slides, n_top_genes=args.n_top_genes, hvg_flavor=args.hvg_flavor)
    selected_genes = [g for g, keep in zip(var_names, union_mask) if keep]
    if not selected_genes:
        raise ValueError("HVG union is empty; check the input data and HVG parameters.")

    if gene_names is not None:
        overlap = [g for g in gene_names if g in selected_genes]
        if not overlap:
            raise ValueError("The optional gene list has no overlap with the computed HVG union.")
        print(f"Optional gene list overlap with HVG union: {len(overlap)} genes")

    print(f"Selected HVG union size: {len(selected_genes)}")

    # First pass: per-slide normalized HVG matrices.
# First pass: per-slide normalized HVG matrices.
    hvg_mats: list[np.ndarray] = []
    for slide_name, slide in zip(slide_names, slides):
        image_path = _find_image_file(Path(args.images_dir), slide_name)
        normalized = _normalize_and_log1p(slide, target_sum=args.target_sum)
        normalized = normalized[:, selected_genes].copy()
        dense = _as_dense(normalized.X).astype(np.float32)  # spots x genes

        hvg_mat = dense  # keep spots x genes
        assert hvg_mat.shape[0] == slide.n_obs, f"{slide_name}: expected spots x genes, got {hvg_mat.shape}"

        hvg_mats.append(hvg_mat)

        _save_slide_exports(
            slide,
            slide_name=slide_name,
            image_path=image_path,
            out_dir=out_dir,
            gene_names=selected_genes,
            reduced_matrix=hvg_mat,
            sample_col=args.sample_col,
            barcode_col=args.barcode_col,
            array_row_col=args.array_row_col,
            array_col_col=args.array_col_col,
            px_row_col=args.px_row_col,
            px_col_col=args.px_col_col,
            save_reduced_name="hvg_matrix.npy",
        )
        print(f"Exported normalized HVG matrix for {slide_name}")

    if args.use_harmony:
        stacked = np.concatenate(hvg_mats, axis=0)  # spots x genes
        batch_labels = np.concatenate(
            [np.full(m.shape[0], slide_name, dtype=object) for m, slide_name in zip(hvg_mats, slide_names)],
            axis=0,
        )
        meta = pd.DataFrame({args.harmony_batch_key: batch_labels.astype(str)})

        harmony_out = hm.run_harmony(stacked, meta_data=meta, vars_use=[args.harmony_batch_key])
        corrected = np.asarray(harmony_out.Z_corr)

        if corrected.shape[0] != stacked.shape[0] and corrected.shape[1] == stacked.shape[0]:
            corrected = corrected.T

        start = 0
        for slide_name, hvg_mat in zip(slide_names, hvg_mats):
            n_spots = hvg_mat.shape[0]
            corrected_slice = corrected[start:start + n_spots, :]  # spots x features
            start += n_spots

            slide_out = out_dir / str(slide_name)
            np.save(slide_out / "harmony_matrix.npy", corrected_slice.astype(np.float32))
            np.save(slide_out / "reduced_matrix.npy", corrected_slice.astype(np.float32))
            print(f"Saved Harmony-corrected matrix for {slide_name}")
    else:
        for slide_name, hvg_mat in zip(slide_names, hvg_mats):
            slide_out = out_dir / str(slide_name)
            np.save(slide_out / "harmony_matrix.npy", hvg_mat.astype(np.float32))
            np.save(slide_out / "reduced_matrix.npy", hvg_mat.astype(np.float32))

if __name__ == "__main__":
    main()
