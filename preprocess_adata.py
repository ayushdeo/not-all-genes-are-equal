import scanpy as sc
import anndata as ad
from pathlib import Path

DATA_DIR = Path("data_spatial_omics/data")

adata = ad.read_h5ad(DATA_DIR / "adata.h5ad")

print("Before preprocessing:")
print("Min:", adata.X.data.min())
print("Max:", adata.X.data.max())

# Normalize per spot (library size)
sc.pp.normalize_total(adata, target_sum=1e4)

# Log1p transform
sc.pp.log1p(adata)

print("\nAfter preprocessing:")
print("Min:", adata.X.data.min())
print("Max:", adata.X.data.max())

adata.write_h5ad(DATA_DIR / "adata_preprocessed.h5ad")
print("\nSaved adata_preprocessed.h5ad")