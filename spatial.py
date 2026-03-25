import torch
import torch.nn as nn
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader, TensorDataset
from sklearn.utils.sparsefuncs import mean_variance_axis
import numpy as np
from scipy.stats import pearsonr
from tqdm import tqdm
import anndata as ad
from pathlib import Path

# ===============================
# CONFIG
# ===============================

DATA_DIR = Path("data_spatial_omics/data")

ADATA_PATH = DATA_DIR / "adata_preprocessed.h5ad"
EMB_PATH = DATA_DIR / "uni2_all_embeddings.npy"

K = 6
BATCH_SIZE = 256
EPOCHS = 30
LR = 3e-4

device = "cuda" if torch.cuda.is_available() else "cpu"

# ===============================
# LOAD DATA
# ===============================

print("Loading data...")

adata = ad.read_h5ad(ADATA_PATH)
embeddings = np.load(EMB_PATH)

slides = adata.obs["sample_name"].unique()

print("Slides:", len(slides))
print("Spots:", adata.n_obs)
print("Embeddings:", embeddings.shape)

# ===============================
# MODEL
# ===============================

class SpatialTransformer(nn.Module):

    def __init__(self, emb_dim=1536, tokens=7, out_dim=50):
        super().__init__()

        self.token_proj = nn.Linear(emb_dim, 256)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=256,
            nhead=8,
            dim_feedforward=512,
            dropout=0.1,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=4
        )

        self.head = nn.Sequential(
            nn.LayerNorm(256 * tokens),
            nn.Linear(256 * tokens, 256),
            nn.GELU(),
            nn.Linear(256, out_dim)
        )

    def forward(self, x):

        x = self.token_proj(x)
        x = self.transformer(x)
        x = x.flatten(1)

        return self.head(x)

# ===============================
# BUILD CONTEXT PER SLIDE
# ===============================

def build_context(mask, neighbor_indices):

    X = embeddings[mask]
    neigh_ids = neighbor_indices[mask][:, 1:K+1]

    context = []

    for i, row in enumerate(neigh_ids):
        neigh = embeddings[row]
        context.append(np.vstack([X[i], neigh]))

    return np.stack(context)

# ===============================
# TRAIN LOOP
# ===============================

all_fold_results = []

for fold, test_slide in enumerate(slides):

    print("\n==============================")
    print(f"Fold {fold+1}")
    print("Test slide:", test_slide)

    remaining = [s for s in slides if s != test_slide]
    val_slide = remaining[0]
    train_slides = [s for s in remaining if s != val_slide]

    train_idx = adata.obs["sample_name"].isin(train_slides).values
    test_idx = (adata.obs["sample_name"] == test_slide).values

    # ===============================
    # HVG SELECTION (TRAIN ONLY)
    # ===============================

    X_train_expr = adata.X[train_idx]

    mean, gene_var = mean_variance_axis(X_train_expr, axis=0)
    gene_var = np.array(gene_var)

    top50_idx = np.argsort(gene_var)[-50:]

    # ===============================
    # BUILD SPATIAL GRAPH (PER SLIDE)
    # ===============================

    coords = adata.obsm["spatial"]

    nbrs = NearestNeighbors(n_neighbors=K+1)
    nbrs.fit(coords)

    _, neighbor_indices = nbrs.kneighbors(coords)

    # ===============================
    # DATASETS
    # ===============================

    X_train = build_context(train_idx, neighbor_indices)
    y_train = adata.X[train_idx][:, top50_idx].toarray()

    X_test = build_context(test_idx, neighbor_indices)
    y_test = adata.X[test_idx][:, top50_idx].toarray()

    print("Train shape:", X_train.shape)
    print("Test shape:", X_test.shape)

    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_train).float(),
            torch.tensor(y_train).float()
        ),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    # ===============================
    # MODEL
    # ===============================

    model = SpatialTransformer(tokens=K+1).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()

    # ===============================
    # TRAIN
    # ===============================

    for epoch in range(EPOCHS):

        model.train()

        for xb, yb in tqdm(train_loader, desc=f"Fold {fold} Epoch {epoch}"):

            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()

            pred = model(xb)

            loss = loss_fn(pred, yb)

            loss.backward()
            optimizer.step()

    # ===============================
    # EVAL
    # ===============================

    model.eval()

    with torch.no_grad():

        y_pred = model(
            torch.tensor(X_test).float().to(device)
        ).cpu().numpy()

    pccs = []

    for g in range(y_test.shape[1]):
        if np.std(y_test[:, g]) > 0:
            r, _ = pearsonr(y_test[:, g], y_pred[:, g])
            pccs.append(r)

    pccs = np.array(pccs)

    print("Fold PCC:", pccs.mean())

    all_fold_results.append(pccs.mean())

# ===============================
# FINAL RESULT
# ===============================

print("\n==============================")
print("FINAL RESULT")
print("==============================")

print("Mean PCC:", np.mean(all_fold_results))
print("Std:", np.std(all_fold_results))