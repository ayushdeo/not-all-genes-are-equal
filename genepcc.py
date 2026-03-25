import numpy as np
import matplotlib.pyplot as plt
import anndata as ad
from pathlib import Path
from sklearn.utils.sparsefuncs import mean_variance_axis

DATA_DIR = Path("data_spatial_omics/data")

mlp = np.load("model_results/mlp_gene_pcc.npy")
knn = np.load("model_results/knn_gene_pcc.npy")
dmlp = np.load("model_results/deepmlp_gene_pcc.npy")
rmlp = np.load("model_results/deepmlp_gene_pcc_fold10.npy")
models = {
    "MLP": mlp,
    "kNN": knn,
    "Deep MLP": dmlp,
    "Residual MLP": rmlp
}

# ===============================
# HISTOGRAM COMPARISON
# ===============================

plt.figure(figsize=(8,5))

for name, pcc in models.items():
    plt.hist(pcc, bins=20, alpha=0.4, label=name)

plt.xlabel("Per-gene PCC")
plt.ylabel("Count")
plt.legend()
plt.title("Gene Prediction Performance by Model")
plt.show()

# ===============================
# BOXPLOT COMPARISON
# ===============================

data = [mlp, knn, dmlp, rmlp]

plt.figure(figsize=(6,4))
plt.boxplot(data, labels=["MLP", "kNN", "Deep MLP", "Residual MLP"])
plt.ylabel("Per-gene PCC")
plt.title("Per-gene PCC Comparison")
plt.show()

# ===============================
# LOAD ADATA + GET GENE NAMES
# ===============================

adata = ad.read_h5ad(DATA_DIR / "adata_preprocessed.h5ad")

# recompute top50 HVGs
mean, gene_var = mean_variance_axis(adata.X, axis=0)
gene_var = np.array(gene_var)
top50_idx = np.argsort(gene_var)[-50:]

gene_names = adata.var.iloc[top50_idx]["gene_name"].values

# ===============================
# BEST / WORST GENES PER MODEL
# ===============================

for name, pcc in models.items():

    best = np.argsort(pcc)[-10:]
    worst = np.argsort(pcc)[:10]

    print("\n=========================")
    print(name)

    print("\nBest genes:")
    for i in best:
        print(gene_names[i], round(pcc[i],3))

    print("\nWorst genes:")
    for i in worst:
        print(gene_names[i], round(pcc[i],3))