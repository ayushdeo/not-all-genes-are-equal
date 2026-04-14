# Spatial Omics Project – BLEEP Reproduction & STEM Baselines

## Overview

This repository contains an implementation and evaluation of BLEEP (contrastive learning for spatial transcriptomics from H&E images), along with baseline experiments using STEM and other models.

The goal is to:
- Reproduce BLEEP’s workflow as closely as possible
- Compare its performance with alternative approaches
- Evaluate under constrained compute settings

---

## Repository Structure

### BLEEP Pipeline

bleep_paper_prepare.py  
Data preprocessing pipeline:
- Normalization (normalize_total + log1p)
- Union HVG selection
- Optional Harmony batch correction
- Export to BLEEP-compatible format

train_bleep_paper.py  
Training script:
- Image encoder: ResNet50
- Projection head: 256-dim
- Loss: Contrastive (optional smoothing)

evaluate_bleep_paper.py  
Evaluation pipeline:
- k-NN retrieval in joint embedding space
- Aggregation:
  - Average
  - Weighted
  - Simple (top-1)
- Metrics:
  - Gene-wise Pearson Correlation (PCC)
  - Spot-wise PCC

hvg.py  
HVG selection utilities

hvg50.txt  
Fixed 50-gene subset for evaluation

---

### Supporting Scripts

- preprocess_adata.py – AnnData preprocessing  
- extractall.py – Data extraction  
- inspect_file.py – Debugging  
- genepcc.py, genevar.py – Evaluation helpers  

---

### Other Experiments

- dit_decoder_run.py – DiT-based experiments  
- mlp_full_9_1_1.py – MLP baseline  
- spatial.py – Spatial modeling utilities  

---

### Notebooks

- rf_full_9_1_1.ipynb – Random Forest baseline  
- stem_expression_only.ipynb – STEM (expression-only)  
- stem.ipynb – STEM multimodal  

---

## Methodology Summary

### Matches BLEEP
- Spot-level normalization (log1p(normalize_total))
- Union HVG selection across slides
- Optional Harmony batch correction
- 224×224 spot-centered patches
- Contrastive learning (image ↔ expression)
- k-NN retrieval for imputation
- Aggregation strategies (average, weighted, simple)

### Differences
- Reduced training (5 epochs, batch size 64)
- Different dataset and splits
- Additional augmentations (flips, rotations)
- Evaluation uses overall PCC (no MG/HEG/HVG breakdown)

---

## Results

BLEEP:
- Spot PCC: ~0.57
- Gene PCC: ~0

Aggregation:
- Average ≈ Weighted
- Simple (top-1) performs worse

---

## References

BLEEP  
Paper: https://arxiv.org/abs/2306.01861  
Code: https://github.com/bowang-lab/BLEEP  

STEM  
Code: https://github.com/biomed-AI/STEM  

---

## Notes

- Implementation is compute-constrained
- This is a partial reproduction, not full benchmark replication
- HVG-based evaluation aligns qualitatively with the paper

---

## Future Work

- Increase training budget
- Add MG/HEG/HVG evaluation
- Explore hybrid multimodal architectures
