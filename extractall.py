import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm
from PIL import Image
import anndata as ad

from uni import get_encoder

# ===================================
# CONFIG
# ===================================

DATA_DIR = Path("data_spatial_omics/data")
IMAGE_DIR = DATA_DIR / "images"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PATCH_SIZE = 224

# ===================================
# LOAD DATA
# ===================================

adata = ad.read_h5ad(DATA_DIR / "adata.h5ad")
print("Total spots:", adata.n_obs)

# ===================================
# LOAD UNI MODEL
# ===================================

model, transform = get_encoder(enc_name="uni2-h", device=DEVICE)
model.eval()

# ===================================
# PATCH EXTRACTION FUNCTION
# ===================================

def extract_patch(image_np, row, col, patch_size=224):
    half = patch_size // 2
    r1 = int(row - half)
    r2 = int(row + half)
    c1 = int(col - half)
    c2 = int(col + half)

    if r1 < 0 or c1 < 0 or r2 > image_np.shape[0] or c2 > image_np.shape[1]:
        return None

    patch = image_np[r1:r2, c1:c2]
    return Image.fromarray(patch)

# ===================================
# MAIN EXTRACTION LOOP
# ===================================

all_embeddings = np.zeros((adata.n_obs, 1536))

for slide in adata.obs["sample_name"].unique():
    print("\nProcessing slide:", slide)

    slide_mask = adata.obs["sample_name"] == slide
    slide_indices = np.where(slide_mask)[0]

    spatial_coords = adata.obsm["spatial"][slide_mask]

    image_path = IMAGE_DIR / f"{slide}.tif"
    image = Image.open(image_path)
    image_np = np.array(image)

    for idx, spot_idx in enumerate(tqdm(slide_indices)):
        row, col = spatial_coords[idx]
        patch = extract_patch(image_np, row, col, PATCH_SIZE)

        if patch is None:
            continue

        img_tensor = transform(patch).unsqueeze(0).to(DEVICE)

        with torch.inference_mode():
            emb = model(img_tensor)

        all_embeddings[spot_idx] = emb.cpu().numpy().squeeze()

# ===================================
# SAVE
# ===================================

np.save(DATA_DIR / "uni2_all_embeddings.npy", all_embeddings)
print("\nSaved: uni2_all_embeddings.npy")