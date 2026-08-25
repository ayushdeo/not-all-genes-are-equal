<p align="center">
  <img src="assets/banner.svg" alt="Not All Genes Are Equal" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white">
  <img src="https://img.shields.io/badge/scanpy-anndata-3fb950">
  <img src="https://img.shields.io/badge/domain-spatial%20transcriptomics-9b5cff">
</p>

# Not All Genes Are Equal

> Can a model **read a slice of tissue and predict what genes are switched on** — using only the histology image? This project reproduces **BLEEP** (contrastive alignment of H&E images and spatial gene expression) and benchmarks it against a ladder of learned baselines, under a deliberately constrained compute budget.

Spatial transcriptomics links a microscope image of tissue to the gene-expression profile at each spot. Predicting expression from cheap H&E imagery — instead of expensive sequencing — is an active research frontier in computational pathology.

---

## 🧠 Approach

<p align="center">
  <img src="assets/architecture.svg" alt="BLEEP contrastive architecture" width="100%">
</p>

A **ResNet50** image encoder and an expression encoder are trained to project image patches and gene-expression vectors into a shared 256-dimensional space with a **contrastive (CLIP-style) objective**. At inference, a query image patch retrieves its nearest neighbors in the joint space and their expression profiles are aggregated to impute the query's expression.

**Faithful to the BLEEP recipe:**
- Spot-level normalization — `normalize_total` + `log1p`
- Union highly-variable-gene (HVG) selection across slides
- Optional **Harmony** batch correction
- 224×224 spot-centered patches; contrastive image ↔ expression training
- k-NN retrieval with average / weighted / top-1 aggregation
- Gene-wise and spot-wise **Pearson correlation (PCC)** evaluation on a fixed 50-gene subset

## 📊 Baselines compared

Beyond the contrastive model, the repo implements a spread of predictors so the retrieval approach can be judged against simpler learners on the same splits:

| Family | Models |
|---|---|
| Retrieval | BLEEP contrastive + k-NN |
| Neural | MLP, Deep MLP, Residual MLP |
| Classical | k-NN regressor, Random Forest |
| Expression-only | STEM (expression baseline) & STEM multimodal |

Evaluation helpers (`genepcc.py`, `genevar.py`) compare gene-wise PCC across every model so per-gene predictability — *which* genes are actually recoverable from imagery — can be inspected directly.

## 🗂️ Repository structure

```
├── bleep_paper_prepare.py   # normalization, HVG selection, Harmony, BLEEP-format export
├── train_bleep_paper.py     # ResNet50 encoder + 256-d projection, contrastive training
├── evaluate_bleep_paper.py  # k-NN retrieval, aggregation strategies, PCC metrics
├── policy_marginal_gain_teacher.py  # gene-selection policy (marginal-gain teacher)
├── hvg.py / hvg50.txt       # HVG utilities + fixed 50-gene eval subset
├── preprocess_adata.py      # AnnData preprocessing
├── mlp_full_9_1_1.py        # MLP / Deep MLP / Residual MLP baselines
├── genepcc.py / genevar.py  # per-gene PCC & variance evaluation
├── spatial.py               # spatial modeling utilities
├── rf_full_9_1_1.ipynb      # Random Forest baseline
└── stem*.ipynb              # STEM (expression-only and multimodal) baselines
```

## ⚙️ Quick start

```bash
pip install torch torchvision scanpy anndata harmonypy scikit-learn scipy pandas tqdm

# preprocess + export to BLEEP format
python bleep_paper_prepare.py

# train contrastive model
python train_bleep_paper.py --slides-root ../data/bleep_export \
  --train-slides 151507 151508 151509 --val-slides 151675 --epochs 5 --batch-size 64

# retrieval + PCC evaluation
python evaluate_bleep_paper.py --checkpoint bleep_checkpoints/best.pt \
  --query-slides 151675 --top-k 50 --aggregation weighted
```

## 🧰 Tech stack

`PyTorch` · `ResNet50` · contrastive / CLIP-style learning · `scanpy` · `anndata` · `Harmony` batch correction · `scikit-learn` · 10x Visium spatial data

---

<sub>Author: **Ayush Deo** · MS CS @ USC · [github.com/ayushdeo](https://github.com/ayushdeo) · Interests: gene-sequencing AI & multimodal ML</sub>
