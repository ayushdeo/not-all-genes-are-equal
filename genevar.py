import numpy as np
import matplotlib.pyplot as plt
import anndata as ad
from sklearn.utils.sparsefuncs import mean_variance_axis

# load data
adata = ad.read_h5ad("data_spatial_omics/data/adata_preprocessed.h5ad")

# load per-gene PCC
mlp_pcc = np.load("model_results\model_fold11.pt")

# compute gene variance across spots
mean, gene_var = mean_variance_axis(adata.X, axis=0)
gene_var = np.array(gene_var)

# select same top50 genes used in experiments
top50_idx = np.argsort(gene_var)[-50:]

gene_var_top50 = gene_var[top50_idx]

# scatter plot
plt.figure(figsize=(6,5))

plt.scatter(gene_var_top50, mlp_pcc, alpha=0.7)

plt.xlabel("Gene Variance")
plt.ylabel("Prediction PCC")
plt.title("Gene Variance vs PCC")

plt.grid(True)
plt.show()