# TPGC

## Description

- `data`: Stores datasets required for experiments.
- `modelset`: Stores pre-trained model we use.
- `TPGC_CoraCiteseer`: Runs node classification experiments on Cora and Citeseer.
- `TPGC_TU_graph`: Runs graph classification experiments on TU datasets.
- `TPGC_TU_node`: Runs node-level experiments on TU graph datasets.

## Package Dependencies

- Python 3.8.20
- PyTorch 1.11.0+cu113
- PyTorch Geometric 2.0.0
- DGL 0.9.0
- torch-scatter 2.0.9
- torch-sparse 0.6.13
- torch-cluster 1.6.0
- torch-spline-conv 1.2.1

## Running Experiments

### Node Classification for Cora and Citeseer

Default dataset is Cora. Change the corresponding parameters in
`TPGC_CoraCiteseer/execute_cora.py` to train and evaluate on other datasets.

First run `pre_prompt.py` to obtain `best_prompt_vectors.pt`, then run
`execute_cora.py` for prompt tuning and evaluation.

```bash
python TPGC_CoraCiteseer/pre_prompt.py
python TPGC_CoraCiteseer/execute_cora.py
```

### Node Classification for TU Datasets

Default dataset is ENZYMES. Change the corresponding parameters in
`TPGC_TU_node/execute.py` to train and evaluate on other datasets.

First run `pre_prompt.py` to obtain `best_prompt_vectors.pt`, then run
`execute.py` for prompt tuning and evaluation.

```bash
python TPGC_TU_node/pre_prompt.py
python TPGC_TU_node/execute.py
```

### Graph Classification for BZR, COX2, ENZYMES, and PROTEINS

Default dataset is ENZYMES. Change the corresponding parameters in
`TPGC_TU_graph/execute.py` to train and evaluate on other datasets.

First run `pre_prompt.py` to obtain `best_prompt_vectors.pt`, then run
`execute.py` for prompt tuning and evaluation.

```bash
python TPGC_TU_graph/pre_prompt.py
python TPGC_TU_graph/execute.py
```
