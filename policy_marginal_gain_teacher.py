#!/usr/bin/env python3
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Dict

import anndata as ad
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse
from scipy.stats import pearsonr
from torch.utils.data import DataLoader, Dataset, TensorDataset
from tqdm import tqdm


# ============================================================
# CONFIG
# ============================================================

DATA_DIR = Path("data_spatial_omics/data")
RESULT_DIR = Path("model_results")
RESULT_DIR.mkdir(parents=True, exist_ok=True)

ADATA_PATH = DATA_DIR / "adata_preprocessed.h5ad"
EMB_PATH = DATA_DIR / "uni2_all_embeddings.npy"

# ============================================================
# HVG50 LOADING
# ============================================================

adata = ad.read_h5ad(ADATA_PATH)
embeddings = np.load(EMB_PATH)

gene_names = np.array(adata.var_names)
hvg50 = [g.strip() for g in Path("BLEEP/hvg50.txt").read_text().splitlines() if g.strip()]
gene_to_idx = {g: i for i, g in enumerate(gene_names)}
FIXED_HVG50_IDX = np.array([gene_to_idx[g] for g in hvg50 if g in gene_to_idx])
assert len(FIXED_HVG50_IDX) == 50
print("Using FIXED HVG50:", len(FIXED_HVG50_IDX))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SEED = 42
BATCH_SIZE = 512
EPOCHS = 50
LR = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 5

EMB_DIM = 1536
NUM_GENES = 50

POLICY_LOSS_WEIGHT = 1.0
VALUE_LOSS_WEIGHT = 1.0

ALPHA = 0.65
BETA = 0.35


# ============================================================
# UTILS
# ============================================================

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_dense(x):
    if sparse.issparse(x):
        return x.toarray()
    return np.asarray(x)


def col_variance(X) -> np.ndarray:
    if sparse.issparse(X):
        mean = np.asarray(X.mean(axis=0)).ravel()
        mean_sq = np.asarray(X.multiply(X).mean(axis=0)).ravel()
        return mean_sq - mean**2
    return np.var(np.asarray(X), axis=0)


def minmax_norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    lo = np.nanmin(x)
    hi = np.nanmax(x)
    if np.isclose(lo, hi):
        return np.ones_like(x, dtype=np.float32)
    return (x - lo) / (hi - lo + 1e-8)


def masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return logits.masked_fill(mask.bool(), float("-inf"))


def per_gene_pcc(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    pccs = []
    for g in range(y_true.shape[1]):
        yt = y_true[:, g]
        yp = y_pred[:, g]
        if np.std(yt) > 0 and np.std(yp) > 0:
            r, _ = pearsonr(yt, yp)
            if np.isnan(r):
                r = 0.0
        else:
            r = 0.0
        pccs.append(r)
    return np.asarray(pccs, dtype=np.float32)


@torch.no_grad()
def predict_baseline(model: nn.Module, X: np.ndarray, batch_size: int = BATCH_SIZE) -> np.ndarray:
    loader = DataLoader(
        TensorDataset(torch.tensor(X, dtype=torch.float32)),
        batch_size=batch_size,
        shuffle=False,
    )
    preds = []
    model.eval()
    for (xb,) in loader:
        xb = xb.to(DEVICE)
        out = model(xb)
        preds.append(out.cpu().numpy())
    return np.concatenate(preds, axis=0)


def compute_dependency_matrix(y_std: np.ndarray) -> np.ndarray:
    C = np.corrcoef(y_std, rowvar=False)
    C = np.nan_to_num(np.abs(C), nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(C, 0.0)
    return C.astype(np.float32)


def build_marginal_gain_orders(
    y_std: np.ndarray,
    gene_score: np.ndarray,
    dep_matrix: np.ndarray,
    alpha: float = ALPHA,
    beta: float = BETA,
) -> np.ndarray:
    """
    Greedy teacher orders for each spot.

    utility(i, g | S) =
        alpha * |y_std[i, g]| * gene_score[g]
        + beta * sum_{h not selected} dep_matrix[g, h]

    This is a proxy for "which gene is most useful next".
    """
    y_abs = np.abs(y_std).astype(np.float32)
    gene_score = np.asarray(gene_score, dtype=np.float32)

    n_spots, n_genes = y_std.shape
    orders = np.zeros((n_spots, n_genes), dtype=np.int64)

    for i in range(n_spots):
        selected = np.zeros(n_genes, dtype=bool)
        order = []

        for _ in range(n_genes):
            remaining = ~selected
            dep_bonus = dep_matrix[:, remaining].sum(axis=1)
            util = alpha * (y_abs[i] * gene_score) + beta * dep_bonus
            util[selected] = -np.inf
            g = int(np.argmax(util))
            order.append(g)
            selected[g] = True

        orders[i] = np.asarray(order, dtype=np.int64)

    return orders


# ============================================================
# DATASET
# ============================================================

class SequentialStepDataset(Dataset):
    """
    One sample = one (spot, step) pair.

    Input state:
      [UNI embedding ; partial values ; mask]

    Target:
      next action gene
      full standardized expression vector for the spot
    """

    def __init__(
        self,
        embeddings: np.ndarray,
        y_std: np.ndarray,
        teacher_orders: np.ndarray,
    ) -> None:
        self.embeddings = np.asarray(embeddings, dtype=np.float32)
        self.y_std = np.asarray(y_std, dtype=np.float32)
        self.teacher_orders = np.asarray(teacher_orders, dtype=np.int64)

        assert self.embeddings.ndim == 2
        assert self.y_std.ndim == 2
        assert self.teacher_orders.ndim == 2

        self.num_spots, self.num_genes = self.teacher_orders.shape
        assert self.num_genes == NUM_GENES

    def __len__(self) -> int:
        return self.num_spots * self.num_genes

    def __getitem__(self, idx: int):
        spot_idx = idx // self.num_genes
        step_idx = idx % self.num_genes

        emb = self.embeddings[spot_idx]
        order = self.teacher_orders[spot_idx]
        y = self.y_std[spot_idx]

        partial_values = np.zeros(self.num_genes, dtype=np.float32)
        mask = np.zeros(self.num_genes, dtype=np.float32)

        if step_idx > 0:
            prev = order[:step_idx]
            partial_values[prev] = y[prev]
            mask[prev] = 1.0

        action = int(order[step_idx])

        return (
            torch.from_numpy(emb),
            torch.from_numpy(partial_values),
            torch.from_numpy(mask),
            torch.tensor(action, dtype=torch.long),
            torch.from_numpy(y.astype(np.float32)),
        )


# ============================================================
# MODELS
# ============================================================

class BaselineMLP(nn.Module):
    """
    Exactly matches your previous baseline:
      1536 -> 1024 -> 512 -> 50
    """

    def __init__(self, in_dim: int = EMB_DIM, out_dim: int = NUM_GENES):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.out = nn.Linear(512, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.out(x)


class SequentialPolicyValueMLP(nn.Module):
    """
    Sequential model with:
      - policy head: choose next gene
      - value head: predict full standardized expression vector

    State input:
      emb + partial_values + mask
    """

    def __init__(self, in_dim: int = EMB_DIM, num_genes: int = NUM_GENES):
        super().__init__()

        self.img_fc1 = nn.Linear(in_dim, 1024)
        self.img_fc2 = nn.Linear(1024, 512)

        self.state_fc1 = nn.Linear(num_genes * 2, 128)
        self.state_fc2 = nn.Linear(128, 128)

        self.policy_head = nn.Sequential(
            nn.Linear(512 + 128, 512),
            nn.GELU(),
            nn.Linear(512, num_genes),
        )

        self.value_head = nn.Sequential(
            nn.Linear(512 + 128, 512),
            nn.GELU(),
            nn.Linear(512, num_genes),
        )

    def encode(self, emb: torch.Tensor, partial_values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        img = F.relu(self.img_fc1(emb))
        img = F.relu(self.img_fc2(img))

        state = torch.cat([partial_values, mask], dim=-1)
        state = F.relu(self.state_fc1(state))
        state = F.relu(self.state_fc2(state))

        return torch.cat([img, state], dim=-1)

    def forward(
        self,
        emb: torch.Tensor,
        partial_values: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encode(emb, partial_values, mask)
        policy_logits = self.policy_head(h)
        value_pred = self.value_head(h)
        return policy_logits, value_pred


def copy_baseline_to_sequential(seq_model: SequentialPolicyValueMLP, baseline_model: BaselineMLP) -> None:
    seq_model.img_fc1.load_state_dict(baseline_model.fc1.state_dict())
    seq_model.img_fc2.load_state_dict(baseline_model.fc2.state_dict())


# ============================================================
# EVALUATION
# ============================================================

@torch.no_grad()
def eval_policy_accuracy(model: SequentialPolicyValueMLP, loader: DataLoader) -> float:
    model.eval()
    correct = 0
    total = 0

    for emb, partial_values, mask, action, _ in loader:
        emb = emb.to(DEVICE)
        partial_values = partial_values.to(DEVICE)
        mask = mask.to(DEVICE)
        action = action.to(DEVICE)

        logits, _ = model(emb, partial_values, mask)
        logits = masked_logits(logits, mask)
        pred = torch.argmax(logits, dim=-1)

        correct += (pred == action).sum().item()
        total += action.numel()

    return correct / max(total, 1)


@torch.no_grad()
def rollout_predictions(
    model: SequentialPolicyValueMLP,
    X: np.ndarray,
    y_true_std: np.ndarray,
    teacher_orders: np.ndarray,
    mode: str,
    prefix_mode: str,
) -> np.ndarray:
    """
    Args:
      mode: "oracle" or "policy"
      prefix_mode: "true" or "pred"

    Returns:
      pred_std: [N, 50], the model's predicted standardized expression.
    """
    assert mode in {"oracle", "policy"}
    assert prefix_mode in {"true", "pred"}

    model.eval()
    n = X.shape[0]
    pred_std = np.zeros((n, NUM_GENES), dtype=np.float32)

    for i in tqdm(range(n), desc=f"Rollout {mode}+{prefix_mode}"):
        emb = torch.tensor(X[i], dtype=torch.float32, device=DEVICE).unsqueeze(0)
        context_values = torch.zeros((1, NUM_GENES), dtype=torch.float32, device=DEVICE)
        mask = torch.zeros((1, NUM_GENES), dtype=torch.float32, device=DEVICE)

        order = teacher_orders[i] if mode == "oracle" else None
        true_vals = torch.tensor(y_true_std[i], dtype=torch.float32, device=DEVICE)

        for t in range(NUM_GENES):
            logits, value_pred = model(emb, context_values, mask)

            if mode == "oracle":
                g = int(order[t])
            else:
                logits_masked = masked_logits(logits, mask)
                g = int(torch.argmax(logits_masked, dim=-1).item())

            # Store the model's prediction for the gene selected at this step.
            pred_std[i, g] = float(value_pred[0, g].item())

            # Update the context for subsequent steps.
            if prefix_mode == "true":
                context_values[0, g] = true_vals[g]
            else:
                context_values[0, g] = value_pred[0, g]

            mask[0, g] = 1.0

    return pred_std


def compute_topk_mean_pcc(pccs: np.ndarray, top_idx: np.ndarray) -> float:
    return float(np.mean(pccs[top_idx]))


# ============================================================
# TRAINING RESULTS
# ============================================================

@dataclass
class BaselineFold:
    fold: int
    test_slide: str
    val_slide: str
    train_slides: List[str]
    top50_idx: List[int]
    mean_pcc: float
    median_pcc: float
    hvg50_top10_mean_pcc: float
    gene_score: np.ndarray
    model: BaselineMLP
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    y_train_std: np.ndarray
    y_val_std: np.ndarray
    y_test_std: np.ndarray
    y_mean: np.ndarray
    y_std: np.ndarray


def train_baseline_fold(
    adata: ad.AnnData,
    embeddings: np.ndarray,
    test_slide: str,
    fold_idx: int,
) -> BaselineFold:
    slides = adata.obs["sample_name"].unique().tolist()
    remaining = [s for s in slides if s != test_slide]
    val_slide = remaining[0]
    train_slides = [s for s in remaining if s != val_slide]

    train_idx = adata.obs["sample_name"].isin(train_slides).values
    val_idx = (adata.obs["sample_name"] == val_slide).values
    test_idx = (adata.obs["sample_name"] == test_slide).values

    top50_idx = FIXED_HVG50_IDX

    X_train = embeddings[train_idx]
    X_val = embeddings[val_idx]
    X_test = embeddings[test_idx]

    y_train = to_dense(adata.X[train_idx][:, top50_idx]).astype(np.float32)
    y_val = to_dense(adata.X[val_idx][:, top50_idx]).astype(np.float32)
    y_test = to_dense(adata.X[test_idx][:, top50_idx]).astype(np.float32)

    y_mean = y_train.mean(axis=0, keepdims=True)
    y_std = y_train.std(axis=0, keepdims=True) + 1e-6

    y_train_std = (y_train - y_mean) / y_std
    y_val_std = (y_val - y_mean) / y_std
    y_test_std = (y_test - y_mean) / y_std

    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train_std, dtype=torch.float32),
        ),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    val_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_val, dtype=torch.float32),
            torch.tensor(y_val_std, dtype=torch.float32),
        ),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    model = BaselineMLP().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    best_val = float("inf")
    best_path = RESULT_DIR / f"baseline_fold{fold_idx}.pt"
    patience = 0

    for epoch in range(EPOCHS):
        model.train()
        train_sum = 0.0
        train_seen = 0

        for xb, yb in tqdm(train_loader, desc=f"Baseline fold {fold_idx} epoch {epoch}"):
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()

            train_sum += loss.item() * xb.size(0)
            train_seen += xb.size(0)

        model.eval()
        val_sum = 0.0
        val_seen = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(DEVICE)
                yb = yb.to(DEVICE)
                pred = model(xb)
                loss = criterion(pred, yb)
                val_sum += loss.item() * xb.size(0)
                val_seen += xb.size(0)

        train_loss = train_sum / max(train_seen, 1)
        val_loss = val_sum / max(val_seen, 1)

        print(f"[Baseline fold {fold_idx}] epoch {epoch:02d} | train {train_loss:.4f} | val {val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            patience = 0
            torch.save(model.state_dict(), best_path)
        else:
            patience += 1
            if patience >= PATIENCE:
                print(f"[Baseline fold {fold_idx}] early stopping")
                break

    model.load_state_dict(torch.load(best_path, map_location=DEVICE))
    model.eval()

    y_pred_std = predict_baseline(model, X_test)
    y_pred = y_pred_std * y_std + y_mean
    pccs = per_gene_pcc(y_test, y_pred)

    mean_pcc = float(np.mean(pccs))
    median_pcc = float(np.median(pccs))

    train_pred_std = predict_baseline(model, X_train)
    train_pcc = per_gene_pcc(y_train_std, train_pred_std)
    gene_score = minmax_norm(np.clip(train_pcc, 0.0, None))

    top10_idx = np.argsort(gene_score)[-10:]
    hvg50_top10_mean_pcc = float(np.mean(pccs[top10_idx]))

    meta = {
        "fold": fold_idx,
        "test_slide": str(test_slide),
        "val_slide": str(val_slide),
        "train_slides": train_slides,
        "top50_idx": top50_idx.tolist(),
        "mean_pcc": mean_pcc,
        "median_pcc": median_pcc,
        "hvg50_top10_mean_pcc": hvg50_top10_mean_pcc,
        "gene_score": gene_score.tolist(),
    }
    (RESULT_DIR / f"baseline_fold{fold_idx}_meta.json").write_text(json.dumps(meta, indent=2))

    return BaselineFold(
        fold=fold_idx,
        test_slide=str(test_slide),
        val_slide=str(val_slide),
        train_slides=train_slides,
        top50_idx=top50_idx.tolist(),
        mean_pcc=mean_pcc,
        median_pcc=median_pcc,
        hvg50_top10_mean_pcc=hvg50_top10_mean_pcc,
        gene_score=gene_score,
        model=model,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        y_train_std=y_train_std,
        y_val_std=y_val_std,
        y_test_std=y_test_std,
        y_mean=y_mean,
        y_std=y_std,
    )


def train_sequential_fold(
    fold_idx: int,
    base: BaselineFold,
) -> Dict[str, object]:
    dep_matrix = compute_dependency_matrix(base.y_train_std)

    train_orders = build_marginal_gain_orders(base.y_train_std, base.gene_score, dep_matrix)
    val_orders = build_marginal_gain_orders(base.y_val_std, base.gene_score, dep_matrix)
    test_orders = build_marginal_gain_orders(base.y_test_std, base.gene_score, dep_matrix)

    train_loader = DataLoader(
        SequentialStepDataset(base.X_train, base.y_train_std, train_orders),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        SequentialStepDataset(base.X_val, base.y_val_std, val_orders),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    test_loader = DataLoader(
        SequentialStepDataset(base.X_test, base.y_test_std, test_orders),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    model = SequentialPolicyValueMLP().to(DEVICE)
    copy_baseline_to_sequential(model, base.model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    ce = nn.CrossEntropyLoss()
    mse = nn.MSELoss()

    best_val = float("inf")
    best_path = RESULT_DIR / f"sequential_fold{fold_idx}.pt"
    patience = 0

    for epoch in range(EPOCHS):
        model.train()
        train_sum = 0.0
        train_seen = 0

        for emb, partial_values, mask, action, full_target in tqdm(
            train_loader, desc=f"Sequential fold {fold_idx} epoch {epoch}"
        ):
            emb = emb.to(DEVICE)
            partial_values = partial_values.to(DEVICE)
            mask = mask.to(DEVICE)
            action = action.to(DEVICE)
            full_target = full_target.to(DEVICE)

            optimizer.zero_grad()
            logits, value_pred = model(emb, partial_values, mask)
            logits = masked_logits(logits, mask)

            policy_loss = ce(logits, action)
            value_loss = mse(value_pred, full_target)

            loss = POLICY_LOSS_WEIGHT * policy_loss + VALUE_LOSS_WEIGHT * value_loss
            loss.backward()
            optimizer.step()

            train_sum += loss.item() * emb.size(0)
            train_seen += emb.size(0)

        model.eval()
        val_sum = 0.0
        val_seen = 0
        with torch.no_grad():
            for emb, partial_values, mask, action, full_target in val_loader:
                emb = emb.to(DEVICE)
                partial_values = partial_values.to(DEVICE)
                mask = mask.to(DEVICE)
                action = action.to(DEVICE)
                full_target = full_target.to(DEVICE)

                logits, value_pred = model(emb, partial_values, mask)
                logits = masked_logits(logits, mask)

                policy_loss = ce(logits, action)
                value_loss = mse(value_pred, full_target)

                loss = POLICY_LOSS_WEIGHT * policy_loss + VALUE_LOSS_WEIGHT * value_loss
                val_sum += loss.item() * emb.size(0)
                val_seen += emb.size(0)

        train_loss = train_sum / max(train_seen, 1)
        val_loss = val_sum / max(val_seen, 1)
        val_acc = eval_policy_accuracy(model, val_loader)

        print(
            f"[Sequential fold {fold_idx}] epoch {epoch:02d} | "
            f"train {train_loss:.4f} | val {val_loss:.4f} | val policy acc {val_acc:.4f}"
        )

        if val_loss < best_val:
            best_val = val_loss
            patience = 0
            torch.save(model.state_dict(), best_path)
        else:
            patience += 1
            if patience >= PATIENCE:
                print(f"[Sequential fold {fold_idx}] early stopping")
                break

    model.load_state_dict(torch.load(best_path, map_location=DEVICE))

    # Evaluate the four diagnostics
    oracle_true_pred_std = rollout_predictions(
        model=model,
        X=base.X_test,
        y_true_std=base.y_test_std,
        teacher_orders=test_orders,
        mode="oracle",
        prefix_mode="true",
    )
    oracle_pred_pred_std = rollout_predictions(
        model=model,
        X=base.X_test,
        y_true_std=base.y_test_std,
        teacher_orders=test_orders,
        mode="oracle",
        prefix_mode="pred",
    )
    policy_true_pred_std = rollout_predictions(
        model=model,
        X=base.X_test,
        y_true_std=base.y_test_std,
        teacher_orders=test_orders,
        mode="policy",
        prefix_mode="true",
    )
    policy_pred_pred_std = rollout_predictions(
        model=model,
        X=base.X_test,
        y_true_std=base.y_test_std,
        teacher_orders=test_orders,
        mode="policy",
        prefix_mode="pred",
    )

    def eval_pred(pred_std: np.ndarray) -> Tuple[float, float, float]:
        pred = pred_std * base.y_std + base.y_mean
        pccs = per_gene_pcc(base.y_test, pred)
        mean_pcc = float(np.mean(pccs))
        median_pcc = float(np.median(pccs))
        top10_idx = np.argsort(base.gene_score)[-10:]
        top10_mean = float(np.mean(pccs[top10_idx]))
        return mean_pcc, median_pcc, top10_mean

    oracle_true_mean, oracle_true_median, oracle_true_top10 = eval_pred(oracle_true_pred_std)
    oracle_pred_mean, oracle_pred_median, oracle_pred_top10 = eval_pred(oracle_pred_pred_std)
    policy_true_mean, policy_true_median, policy_true_top10 = eval_pred(policy_true_pred_std)
    policy_pred_mean, policy_pred_median, policy_pred_top10 = eval_pred(policy_pred_pred_std)

    # Policy accuracy on the teacher-forced validation/test sequences
    policy_val_acc = eval_policy_accuracy(
        model,
        DataLoader(
            SequentialStepDataset(base.X_val, base.y_val_std, val_orders),
            batch_size=BATCH_SIZE,
            shuffle=False,
        ),
    )
    policy_test_acc = eval_policy_accuracy(model, test_loader)

    # Save an example rollout ordering
    if base.X_test.shape[0] > 0:
        emb = torch.tensor(base.X_test[0], dtype=torch.float32, device=DEVICE).unsqueeze(0)
        context = torch.zeros((1, NUM_GENES), dtype=torch.float32, device=DEVICE)
        mask = torch.zeros((1, NUM_GENES), dtype=torch.float32, device=DEVICE)
        order = []
        model.eval()
        with torch.no_grad():
            for _ in range(NUM_GENES):
                logits, _ = model(emb, context, mask)
                logits = masked_logits(logits, mask)
                g = int(torch.argmax(logits, dim=-1).item())
                order.append(g)
                context[0, g] = 0.0
                mask[0, g] = 1.0

        (RESULT_DIR / f"sequential_fold{fold_idx}_example_order.json").write_text(
            json.dumps({"predicted_order": order}, indent=2)
        )

    seq_meta = {
        "fold": fold_idx,
        "test_slide": base.test_slide,
        "val_slide": base.val_slide,
        "train_slides": base.train_slides,
        "top50_idx": base.top50_idx,
        "oracle_true": {
            "mean_pcc": oracle_true_mean,
            "median_pcc": oracle_true_median,
            "hvg50_top10_mean_pcc": oracle_true_top10,
        },
        "oracle_pred": {
            "mean_pcc": oracle_pred_mean,
            "median_pcc": oracle_pred_median,
            "hvg50_top10_mean_pcc": oracle_pred_top10,
        },
        "policy_true": {
            "mean_pcc": policy_true_mean,
            "median_pcc": policy_true_median,
            "hvg50_top10_mean_pcc": policy_true_top10,
        },
        "policy_pred": {
            "mean_pcc": policy_pred_mean,
            "median_pcc": policy_pred_median,
            "hvg50_top10_mean_pcc": policy_pred_top10,
        },
        "policy_val_acc": float(policy_val_acc),
        "policy_test_acc": float(policy_test_acc),
    }

    (RESULT_DIR / f"sequential_fold{fold_idx}_meta.json").write_text(json.dumps(seq_meta, indent=2))
    return seq_meta


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    set_seed(SEED)

    print("Loading data...")
    adata = ad.read_h5ad(ADATA_PATH)
    embeddings = np.load(EMB_PATH)

    assert adata.n_obs == embeddings.shape[0], (
        f"Mismatch: adata has {adata.n_obs} spots, embeddings has {embeddings.shape[0]}"
    )
    assert embeddings.shape[1] == EMB_DIM, f"Expected embeddings dim {EMB_DIM}, got {embeddings.shape[1]}"

    slides = adata.obs["sample_name"].unique().tolist()
    print(f"Slides: {len(slides)}")
    print(f"Spots: {adata.n_obs}")
    print(f"Embeddings: {embeddings.shape}")

    baseline_results = []
    seq_results = []

    for fold_idx, test_slide in enumerate(slides):
        print("\n" + "=" * 100)
        print(f"Fold {fold_idx} | test slide = {test_slide}")
        print("=" * 100)

        base = train_baseline_fold(adata, embeddings, test_slide, fold_idx)
        seq = train_sequential_fold(fold_idx, base)

        baseline_results.append(
            {
                "fold": base.fold,
                "test_slide": base.test_slide,
                "val_slide": base.val_slide,
                "train_slides": base.train_slides,
                "top50_idx": base.top50_idx,
                "mean_pcc": base.mean_pcc,
                "median_pcc": base.median_pcc,
                "hvg50_top10_mean_pcc": base.hvg50_top10_mean_pcc,
            }
        )
        seq_results.append(seq)

        print(
            f"[Fold {fold_idx}] baseline mean PCC = {base.mean_pcc:.4f} | "
            f"oracle+true PCC = {seq['oracle_true']['mean_pcc']:.4f} | "
            f"oracle+pred PCC = {seq['oracle_pred']['mean_pcc']:.4f} | "
            f"policy+true PCC = {seq['policy_true']['mean_pcc']:.4f} | "
            f"policy+pred PCC = {seq['policy_pred']['mean_pcc']:.4f}"
        )

    baseline_mean = float(np.mean([r["mean_pcc"] for r in baseline_results]))
    baseline_std = float(np.std([r["mean_pcc"] for r in baseline_results]))
    baseline_top10 = float(np.mean([r["hvg50_top10_mean_pcc"] for r in baseline_results]))

    def agg(path: str, key: str):
        vals = np.array([r[path][key] for r in seq_results], dtype=np.float32)
        return float(vals.mean()), float(vals.std())

    oracle_true_mean, oracle_true_std = agg("oracle_true", "mean_pcc")
    oracle_true_top10, _ = agg("oracle_true", "hvg50_top10_mean_pcc")

    oracle_pred_mean, oracle_pred_std = agg("oracle_pred", "mean_pcc")
    oracle_pred_top10, _ = agg("oracle_pred", "hvg50_top10_mean_pcc")

    policy_true_mean, policy_true_std = agg("policy_true", "mean_pcc")
    policy_true_top10, _ = agg("policy_true", "hvg50_top10_mean_pcc")

    policy_pred_mean, policy_pred_std = agg("policy_pred", "mean_pcc")
    policy_pred_top10, _ = agg("policy_pred", "hvg50_top10_mean_pcc")

    policy_val_acc = float(np.mean([r["policy_val_acc"] for r in seq_results]))
    policy_test_acc = float(np.mean([r["policy_test_acc"] for r in seq_results]))

    results = {
        "baseline": {
            "mean_pcc": baseline_mean,
            "std_pcc": baseline_std,
            "hvg50_top10_mean_pcc": baseline_top10,
            "folds": baseline_results,
        },
        "sequential_diagnostics": {
            "oracle_true": {
                "mean_pcc": oracle_true_mean,
                "std_pcc": oracle_true_std,
                "hvg50_top10_mean_pcc": oracle_true_top10,
            },
            "oracle_pred": {
                "mean_pcc": oracle_pred_mean,
                "std_pcc": oracle_pred_std,
                "hvg50_top10_mean_pcc": oracle_pred_top10,
            },
            "policy_true": {
                "mean_pcc": policy_true_mean,
                "std_pcc": policy_true_std,
                "hvg50_top10_mean_pcc": policy_true_top10,
            },
            "policy_pred": {
                "mean_pcc": policy_pred_mean,
                "std_pcc": policy_pred_std,
                "hvg50_top10_mean_pcc": policy_pred_top10,
            },
            "policy_val_acc": policy_val_acc,
            "policy_test_acc": policy_test_acc,
            "folds": seq_results,
        },
    }

    out_path = RESULT_DIR / "baseline_vs_sequential_diagnostics.json"
    out_path.write_text(json.dumps(results, indent=2))

    print("\n===== FINAL COMPARISON =====")
    print(f"Baseline mean PCC: {baseline_mean:.4f} ± {baseline_std:.4f}")
    print(f"Baseline HVG50 top10 PCC: {baseline_top10:.4f}")
    print(f"Oracle+True mean PCC: {oracle_true_mean:.4f} ± {oracle_true_std:.4f}")
    print(f"Oracle+True HVG50 top10 PCC: {oracle_true_top10:.4f}")
    print(f"Oracle+Pred mean PCC: {oracle_pred_mean:.4f} ± {oracle_pred_std:.4f}")
    print(f"Oracle+Pred HVG50 top10 PCC: {oracle_pred_top10:.4f}")
    print(f"Policy+True mean PCC: {policy_true_mean:.4f} ± {policy_true_std:.4f}")
    print(f"Policy+True HVG50 top10 PCC: {policy_true_top10:.4f}")
    print(f"Policy+Pred mean PCC: {policy_pred_mean:.4f} ± {policy_pred_std:.4f}")
    print(f"Policy+Pred HVG50 top10 PCC: {policy_pred_top10:.4f}")
    print(f"Policy val acc: {policy_val_acc:.4f}")
    print(f"Policy test acc: {policy_test_acc:.4f}")
    print(f"Saved results to: {out_path.resolve()}")


if __name__ == "__main__":
    main()