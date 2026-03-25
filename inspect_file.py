from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd

# ============================================================
# CONFIG
# ============================================================

DATA_DIR = Path("data_spatial_omics/data")
ADATA_PATH = DATA_DIR / "adata.h5ad"

# ============================================================
# LOAD
# ============================================================

print("Loading AnnData...")
adata = ad.read_h5ad(ADATA_PATH)

print("\n================ BASIC SHAPE ================")
print(f"Total spots (rows): {adata.n_obs}")
print(f"Total genes (cols): {adata.n_vars}")

# ============================================================
# DONOR INFORMATION
# ============================================================

print("\n================ DONORS ================")
print("Unique donors:", adata.obs["subject"].nunique())
print(adata.obs["subject"].value_counts())

# ============================================================
# IMAGE / SAMPLE INFORMATION
# ============================================================

print("\n================ IMAGES (SAMPLES) ================")
print("Unique images:", adata.obs["sample_name"].nunique())
print(adata.obs["sample_name"].value_counts())

print("\nImages per donor:")
print(adata.obs.groupby("subject")["sample_name"].nunique())

# ============================================================
# SPOTS PER IMAGE
# ============================================================

print("\n================ SPOTS PER IMAGE ================")
spots_per_image = adata.obs.groupby("sample_name").size()
print(spots_per_image)

# ============================================================
# VERIFY ONE OBSERVATION = ONE SPOT
# ============================================================

print("\n================ ONE OBSERVATION CHECK ================")
spot0 = adata[0]

print("Shape of one observation gene vector:", spot0.X.shape)
print("Metadata for one spot:")
print(adata.obs.iloc[0])

# ============================================================
# SPATIAL COORDINATES
# ============================================================

print("\n================ SPATIAL COORDINATES ================")
print("Spatial array shape:", adata.obsm["spatial"].shape)

print("Example spatial coordinate (first 5):")
print(adata.obsm["spatial"][:5])

# ============================================================
# GENE METADATA
# ============================================================

print("\n================ GENE METADATA ================")
print("Gene columns:", list(adata.var.columns))
print("Number of HVGs:", adata.var["is_top_hvg"].sum())

# ============================================================
# HVG SUBSET CHECK
# ============================================================

hvg_mask = adata.var["is_top_hvg"].values
adata_hvg = adata[:, hvg_mask]

print("\nHVG subset shape:", adata_hvg.shape)

# ============================================================
# CHECK RELATIONSHIPS
# ============================================================

print("\n================ RELATIONSHIP SUMMARY ================")

print("""
Hierarchy:

Donor
  └── Image (sample_name)
        └── Spot (row in adata)
              ├── Gene expression vector
              ├── Spatial coordinate
              └── Patch (extracted 224x224 region around this spot)

Each row in adata = one spot.
Each image contains many spots.
Each donor contains multiple images.
""")

print("\nDone.")