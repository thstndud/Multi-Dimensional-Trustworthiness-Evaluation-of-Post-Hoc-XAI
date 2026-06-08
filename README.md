# Multi-Dimensional Trustworthiness Evaluation of Post-Hoc XAI

**Paper:** Multi-Dimensional Trustworthiness Evaluation of Post-Hoc XAI: Integrating Faithfulness, Stability, Fairness, and Causality on Tabular Data  
**Target Journal:** IEEE Access  
**Author:** Son Suyeong, Department of Computer Software, Daegu Catholic University

---

## Overview

This repository contains the code for evaluating the trustworthiness of post-hoc XAI methods (SHAP and LIME) across nine classification models on the Adult Income Dataset. Four evaluation dimensions are integrated into the **Comprehensive Reliability Score (CRS)**:

- **Faithfulness** — PGI / PGU AUC
- **Stability** — RIS (Relative Input Stability)
- **Fairness** — MAD / Rank Difference (sex, race)
- **Causality** — CES AUC (Causal Effect Score, proposed)

---

## Requirements

```bash
pip install -r requirements.txt
```

**requirements.txt:**
```
numpy
pandas
scipy
torch
scikit-learn
xgboost
lightgbm
openxai
```

> Python 3.13 / SHAP v0.44 / scikit-learn v1.3 / XGBoost v2.0 / LightGBM v4.0

---

## Usage

Run the scripts in the following order:

```bash
# Step 1: Train 7 classification models (SVM, MLP-Shallow, MLP-Deep, DT, RF, XGBoost, LightGBM)
python 02_model_training.py

# Step 2: Generate SHAP and LIME explanations for all 9 models
python 03_xai_analysis.py

# Step 3: Evaluate Faithfulness (PGI/PGU AUC)
python 04_faithfulness.py

# Step 4: Evaluate Stability (RIS) — with checkpoint/resume support
python stabilityv3.py

# Step 5: Evaluate Fairness (MAD / Rank Difference)
python 06_fairness.py

# Step 6: Evaluate Causality (CES AUC)
python 07_causality.py

# Step 7: Compute CRS (Comprehensive Reliability Score)
python 08_crs.py
```

> **Note:** LR and ANN pretrained models are loaded directly from the OpenXAI benchmark. The remaining 7 models are trained in Step 1 and saved to `output/models/`.

---

## Output Structure

```
output/
├── models/          # Trained sklearn model files (.pkl)
├── xai/             # SHAP and LIME explanation CSVs
├── faithfulness/    # faithfulness_results.csv
├── stability/       # stability_results_v3.csv
├── fairness/        # fairness_results.csv
├── causality/       # causality_results.csv
└── crs/             # crs_final.csv, crs_by_xai.csv
```

---

## Code Attribution

### Components from OpenXAI Framework
The following components are sourced from the [OpenXAI](https://github.com/AI4LIFE-GROUP/OpenXAI) framework and used with appropriate modifications:

| Component | Usage |
|-----------|-------|
| `ReturnLoaders` | Data loading (Adult Income Dataset) |
| `LoadModel` | Loading pretrained LR and ANN models |
| `Explainer` | SHAP and LIME explanation generation |
| `eval_relative_stability` | RIS computation |
| `NormalPerturbation` | Input perturbation for stability evaluation |

> Agarwal, C., et al. "OpenXAI: Towards a Transparent Evaluation of Model Explanations." NeurIPS 2022.

### Original Contributions
The following components were independently implemented by the author:

| Component | Description |
|-----------|-------------|
| `SklearnWrapper` | PyTorch-compatible wrapper for sklearn models |
| `CES` (Causal Effect Score) | Novel metric for causal validity of XAI attributions |
| `CRS` (Comprehensive Reliability Score) | Unified 4-dimensional trustworthiness score |
| IQR-based outlier filtering | Applied to RIS values before aggregation |
| Fairness evaluation pipeline | MAD and Rank Difference for sex and race attributes |

---

## Dataset

The **Adult Income Dataset** is available through the OpenXAI benchmark:  
https://github.com/AI4LIFE-GROUP/OpenXAI

Original source: Kohavi, R. and Becker, B. "Adult Data Set." UCI Machine Learning Repository, 1996.

---

## Citation

If you use this code, please cite:

```
Son Suyeong. "Multi-Dimensional Trustworthiness Evaluation of Post-Hoc XAI:
Integrating Faithfulness, Stability, Fairness, and Causality on Tabular Data."
IEEE Access (under review), 2024.
```

---

## License

This project is for academic research purposes.
