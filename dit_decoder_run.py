import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.utils.sparsefuncs import mean_variance_axis
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import pearsonr
import numpy as np
from tqdm import tqdm
import os
import json
import anndata as ad
from pathlib import Path

# ===============================
# CONFIG
# ===============================

DATA_DIR = Path("data_spatial_omics/data")
RESULT_DIR = Path("model_results")

EMB_PATH = DATA_DIR / "uni2_all_embeddings.npy"
ADATA_PATH = DATA_DIR / "adata_preprocessed.h5ad"

RESULT_DIR.mkdir(exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 512
EPOCHS = 15
LR = 3e-4
WEIGHT_DECAY = 1e-4

TOKEN_DIM = 256
NUM_LAYERS = 6
NUM_HEADS = 8
COND_DIM = 256

torch.manual_seed(42)
np.random.seed(42)

# ===============================
# LOGGING
# ===============================

log_file = RESULT_DIR / "training_log.txt"

def log(msg):
    print(msg)
    with open(log_file, "a") as f:
        f.write(msg + "\n")

# ===============================
# MODEL
# ===============================

class AdaLayerNorm(nn.Module):

    def __init__(self, dim, cond_dim):
        super().__init__()

        self.ln = nn.LayerNorm(dim, elementwise_affine=False)

        self.scale = nn.Linear(cond_dim, dim)
        self.shift = nn.Linear(cond_dim, dim)

    def forward(self, x, cond):

        x = self.ln(x)

        gamma = self.scale(cond).unsqueeze(1)
        beta = self.shift(cond).unsqueeze(1)

        return x * (1 + gamma) + beta


class DiTBlock(nn.Module):

    def __init__(self, dim, heads, cond_dim):
        super().__init__()

        self.attn = nn.MultiheadAttention(
            dim,
            heads,
            batch_first=True
        )

        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim)
        )

        self.ln1 = AdaLayerNorm(dim, cond_dim)
        self.ln2 = AdaLayerNorm(dim, cond_dim)

    def forward(self, x, cond):

        x = x + self.attn(
            self.ln1(x, cond),
            self.ln1(x, cond),
            self.ln1(x, cond)
        )[0]

        x = x + self.ff(self.ln2(x, cond))

        return x


class DiTDecoder(nn.Module):

    def __init__(self, emb_dim=1536, genes=50):
        super().__init__()

        self.cond_proj = nn.Linear(emb_dim, COND_DIM)

        self.tokens = nn.Parameter(
            torch.randn(1, genes, TOKEN_DIM)
        )

        self.blocks = nn.ModuleList([
            DiTBlock(TOKEN_DIM, NUM_HEADS, COND_DIM)
            for _ in range(NUM_LAYERS)
        ])

        self.head = nn.Sequential(
            nn.LayerNorm(TOKEN_DIM),
            nn.Linear(TOKEN_DIM, 1)
        )

    def forward(self, emb):

        cond = self.cond_proj(emb)

        x = self.tokens.expand(emb.shape[0], -1, -1)

        for block in self.blocks:
            x = block(x, cond)

        x = self.head(x).squeeze(-1)

        return x


# ===============================
# LOAD DATA
# ===============================

log("Loading data")

adata = ad.read_h5ad(ADATA_PATH)
embeddings = np.load(EMB_PATH)

slides = adata.obs["sample_name"].unique()

log(f"Slides: {len(slides)}")
log(f"Spots: {adata.n_obs}")

# ===============================
# LOAD CHECKPOINTS
# ===============================

result_json = RESULT_DIR / "fold_results.json"

if result_json.exists():
    with open(result_json) as f:
        fold_results = json.load(f)
else:
    fold_results = {}

# ===============================
# TRAIN LOOP
# ===============================

for fold, test_slide in enumerate(slides):

    fold_key = f"fold_{fold}"

    if fold_key in fold_results:
        log(f"Skipping fold {fold} (already done)")
        continue

    log(f"\n===== Fold {fold} =====")
    log(f"Test slide: {test_slide}")

    remaining = [s for s in slides if s != test_slide]

    val_slide = remaining[0]
    train_slides = [s for s in remaining if s != val_slide]

    train_idx = adata.obs["sample_name"].isin(train_slides).values
    val_idx = (adata.obs["sample_name"] == val_slide).values
    test_idx = (adata.obs["sample_name"] == test_slide).values

    # ------------------
    # HVG selection
    # ------------------

    X_train_expr = adata.X[train_idx]

    mean, gene_var = mean_variance_axis(X_train_expr, axis=0)

    gene_var = np.array(gene_var)

    top50_idx = np.argsort(gene_var)[-50:]

    # ------------------
    # datasets
    # ------------------

    X_train = embeddings[train_idx]
    y_train = adata.X[train_idx][:, top50_idx].toarray()

    X_val = embeddings[val_idx]
    y_val = adata.X[val_idx][:, top50_idx].toarray()

    X_test = embeddings[test_idx]
    y_test = adata.X[test_idx][:, top50_idx].toarray()

    y_mean = y_train.mean(0, keepdims=True)
    y_std = y_train.std(0, keepdims=True) + 1e-6

    y_train = (y_train - y_mean) / y_std
    y_val = (y_val - y_mean) / y_std

    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_train).float(),
            torch.tensor(y_train).float()
        ),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    model = DiTDecoder().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    loss_fn = nn.MSELoss()

    best_val = float("inf")

    # ------------------
    # TRAINING
    # ------------------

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

        model.eval()

        with torch.no_grad():

            val_pred = model(
                torch.tensor(X_val).float().to(device)
            )

            val_loss = loss_fn(
                val_pred,
                torch.tensor(y_val).float().to(device)
            )

        log(f"Epoch {epoch} val loss {val_loss.item():.4f}")
        patience_counter = 0
        if val_loss < best_val:
            best_val = val_loss
            patience_counter = 0

            torch.save(model.state_dict(), RESULT_DIR / f"model_fold{fold}.pt")

        else:
            patience_counter += 1

            if patience_counter >= 5:
                log("Early stopping triggered")
                break

            torch.save(
                model.state_dict(),
                RESULT_DIR / f"model_fold{fold}.pt"
            )

    # ------------------
    # TEST
    # ------------------

    model.load_state_dict(
        torch.load(RESULT_DIR / f"model_fold{fold}.pt")
    )

    model.eval()

    with torch.no_grad():

        pred = model(
            torch.tensor(X_test).float().to(device)
        ).cpu().numpy()

    pred = pred * y_std + y_mean

    pccs = []

    for g in range(y_test.shape[1]):
        if np.std(y_test[:, g]) > 0:
            r, _ = pearsonr(y_test[:, g], pred[:, g])
            pccs.append(r)

    pccs = np.array(pccs)

    log(f"Mean PCC {pccs.mean():.3f}")
    log(f"Median PCC {np.median(pccs):.3f}")

    fold_results[fold_key] = float(pccs.mean())

    with open(result_json, "w") as f:
        json.dump(fold_results, f, indent=2)

# ===============================
# FINAL RESULTS
# ===============================

vals = list(fold_results.values())

log("\n===== FINAL RESULTS =====")
log(f"Mean PCC {np.mean(vals):.3f}")
log(f"Std PCC {np.std(vals):.3f}")