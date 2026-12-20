# fraud-detection-benchmark
# fraud-detection-benchmark

Code and results for the paper:

> N. Naga Saranya and Syed Muneer Basha, "Benchmarking AI Frameworks for Banking Fraud Detection under Class Imbalance, Drift and Federated Learning," *2027 IEEE 16th International Conference on Communication Systems and Network Technologies (CSNT)*, Khajuraho, India, 2027.

The study compares ten model families (XGBoost, LightGBM, CatBoost, MLP, FT-Transformer, GRU, SCARF, GraphSAGE, a causal hypergraph model and federated MLP) under one protocol: chronological splits, a decision threshold fixed on validation, PR-AUC as the main metric, and block-bootstrap confidence intervals. It also tests class weighting, rolling retraining under label delay, federated averaging under client skew and noise, and attention rollout against SHAP.

## Files

| File | Contents |
|---|---|
| `fraud-detection-benchmark.ipynb` | Full Kaggle notebook with all experiments and their outputs |
| `results_label_delay_3seeds.csv` | Label-delay sweep for rolling retraining, mean and std over three seeds (Fig. 3b) |
| `results_label_delay_3seeds_per_seed.csv` | The same sweep, one row per seed |

## Datasets

The datasets are not included here; their licences do not allow redistribution. Download them from Kaggle:

| Dataset | Source |
|---|---|
| IEEE-CIS Fraud Detection | https://www.kaggle.com/competitions/ieee-fraud-detection |
| Bank Account Fraud (NeurIPS 2022), `Base.csv` | https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022 |
| ULB credit card fraud | https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud |
| PaySim | https://www.kaggle.com/datasets/ealaxi/paysim1 |

In a Kaggle notebook, add them with **Add Input**; the notebook reads them from `/kaggle/input/...`.

## Where each result comes from

Cell numbers count from 0, in the order they appear in the notebook.

| Paper item | Notebook cell(s) |
|---|---|
| Fig. 2(a): FT-Transformer, MLP, federated MLP, GraphSAGE on IEEE-CIS (3 seeds) | 31 |
| Fig. 2(a): LightGBM and CatBoost (3 seeds) | 33 |
| Fig. 2(a): GRU (3 seeds) | 26 |
| Fig. 2(a): SCARF (3 seeds) | 28 |
| Fig. 2(a): causal hypergraph (3 seeds) | 30 |
| XGBoost tuning grid on IEEE-CIS (16 settings) | 45 |
| Table IX: MLP and FT-Transformer tuning on IEEE-CIS | 50 |
| Table VII: block-bootstrap differences on IEEE-CIS | 47 |
| Fig. 2(b), Table VIII: Bank Account Fraud, default models | 43 |
| Bank Account Fraud XGBoost tuning grid | 44 |
| Bank Account Fraud tuned models and bootstrap differences | 51 |
| Class weighting and imbalance handling | 25, 39, 42 |
| Drift: static, refit, rolling and decayed retraining | 40 (IEEE-CIS), 42 (Bank Account Fraud) |
| Label delay | 41 (single seed); three-seed results in the CSV files |
| Fig. 4(a): federated skew and noise test | 48 |
| Fig. 4(b): attention rollout vs SHAP, deletion test | 49 |
| Table X: ULB cross-verification | 22 |
| Table X: PaySim cross-verification | 38 |
| Table XI: training cost | 46 |

## Environment

All experiments ran in Kaggle notebooks with one NVIDIA T4 GPU, using Python 3, XGBoost, LightGBM, CatBoost, PyTorch, scikit-learn and SHAP. Seeds 0, 1 and 2 are used throughout.

## Notes

- Some comments in the notebook are in Telugu.
- Cells 32, 34 and 36 are earlier attempts that stopped with errors (missing session variables or wrong dataset paths). The cells after them repeat the same runs correctly.
