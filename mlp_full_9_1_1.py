import numpy as np
import anndata as ad
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from scipy.stats import pearsonr
from pathlib import Path

# ===============================
# CONFIG
# ===============================

DATA_DIR = Path("data_spatial_omics/data")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 50
BATCH_SIZE = 512
LR = 1e-3

# ===============================
# LOAD DATA
# ===============================

adata = ad.read_h5ad(DATA_DIR / "adata_preprocessed.h5ad")
embeddings = np.load(DATA_DIR / "uni2_all_embeddings.npy")

slides = adata.obs["sample_name"].unique()

print("Total slides:", len(slides))

# ===============================
# MODEL
# ===============================

class MLP(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, out_dim)
        )
    def forward(self, x):
        return self.net(x)

# ===============================
# RUN 9–1–1 CROSS VALIDATION
# ===============================

all_fold_results = []

for fold, test_slide in enumerate(slides):

    remaining = [s for s in slides if s != test_slide]
    val_slide = remaining[0]
    train_slides = [s for s in remaining if s != val_slide]

    print(f"\n=== Fold {fold+1} ===")
    print("Train:", train_slides)
    print("Val:", val_slide)
    print("Test:", test_slide)

    train_idx = adata.obs["sample_name"].isin(train_slides).values
    val_idx   = (adata.obs["sample_name"] == val_slide).values
    test_idx  = (adata.obs["sample_name"] == test_slide).values

    # Top 50 HVGs (compute on train only)
    X_train_expr = adata.X[train_idx].toarray()
    gene_var = X_train_expr.var(axis=0)
    top50_idx = np.argsort(gene_var)[-50:]

    # Build datasets
    X_train = embeddings[train_idx]
    y_train = adata.X[train_idx][:, top50_idx].toarray()

    X_val = embeddings[val_idx]
    y_val = adata.X[val_idx][:, top50_idx].toarray()

    X_test = embeddings[test_idx]
    y_test = adata.X[test_idx][:, top50_idx].toarray()

    # Standardize targets using training stats only
    y_mean = y_train.mean(axis=0, keepdims=True)
    y_std = y_train.std(axis=0, keepdims=True) + 1e-6

    y_train = (y_train - y_mean) / y_std
    y_val = (y_val - y_mean) / y_std
    y_test_std = (y_test - y_mean) / y_std

    # Torch tensors
    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                      torch.tensor(y_train, dtype=torch.float32)),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    model = MLP(embeddings.shape[1], 50).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    best_val_loss = np.inf
    patience = 5
    counter = 0

    # Training loop
    for epoch in range(EPOCHS):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
            val_pred = model(torch.tensor(X_val, dtype=torch.float32).to(DEVICE))
            val_loss = criterion(val_pred, torch.tensor(y_val, dtype=torch.float32).to(DEVICE))

        if val_loss.item() < best_val_loss:
            best_val_loss = val_loss.item()
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                break

    # ===============================
    # TEST EVALUATION
    # ===============================

    model.eval()
    with torch.no_grad():
        y_pred_std = model(torch.tensor(X_test, dtype=torch.float32).to(DEVICE)).cpu().numpy()

    # De-standardize
    y_pred = y_pred_std * y_std + y_mean

    # Compute PCC
    pccs = []
    for i in range(y_test.shape[1]):
        if np.std(y_test[:, i]) > 0:
            r, _ = pearsonr(y_test[:, i], y_pred[:, i])
            pccs.append(r)
    import os

    os.makedirs("model_results", exist_ok=True)

    np.save("model_results/mlp_gene_pcc.npy", pccs)
    pccs = np.array(pccs)

    print("Mean PCC:", pccs.mean())
    print("Median PCC:", np.median(pccs))

    all_fold_results.append(pccs.mean())

# ===============================
# FINAL RESULT
# ===============================

print("\n=== FINAL RESULTS ===")
print("Mean over folds:", np.mean(all_fold_results))
print("Std over folds:", np.std(all_fold_results))