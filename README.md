# SE-BUN: Selective Exploitation of Boundary Unlabeled Nodes for Semi-Supervised Node Classification

This repository contains the code for **SE-BUN**, a boundary-aware semi-supervised framework for **class-imbalanced and few-shot node classification**. SE-BUN selects informative unlabeled nodes near minority-class decision boundaries, augments the graph with additional nodes and edges, and combines supervised learning with class-aware pseudo-label training.

## Project Structure

```text
SE-BUN/
├── args.py                # Training arguments
├── data_utils.py          # Dataset loading and splitting
├── main.py                # Main entry point
├── trainer.py             # Training and graph augmentation
├── utils.py               # Utility functions
├── nets/                  # GCN, GAT and GraphSAGE backbones
│   ├── __init__.py
│   ├── gcn.py
│   ├── gat.py
│   └── sage.py
├── losses/                # Loss functions
│   ├── __init__.py
│   ├── ce.py
│   ├── balanced_softmax.py
│   ├── robust_balanced.py
│   └── renode.py
└── README.md
```

## Requirements

The experiments described in the paper use **PyTorch 2.4.0** and **PyTorch Geometric 2.6.1**. Other dependencies include `torch-scatter`, `ogb`, `numpy`, `scipy`, and `scikit-learn`. Install versions compatible with your Python and CUDA environment.

## Datasets

The code supports seven benchmark datasets: **Cora**, **CiteSeer**, **PubMed**, **Coauthor CS**, **Coauthor Physics**, **ogbn-arxiv**, and **CoraFull**. The corresponding `--dataset` values are `Cora`, `CiteSeer`, `PubMed`, `cs`, `physics`, `arxiv`, and `corafull`.

Supported datasets are downloaded to the `data/` directory when necessary.

## Usage

Run training from the project root. For example:

```bash
# Cora with a GCN backbone
python main.py --dataset Cora --net GCN --imb_ratio 10 --boundary

# CiteSeer with a GCN backbone
python main.py --dataset CiteSeer --net GCN --imb_ratio 10 --boundary

# PubMed with a GCN backbone
python main.py --dataset PubMed --net GCN --imb_ratio 10 --boundary
```

Change `--dataset` to select a dataset and `--net` to select `GCN`, `GAT`, or `SAGE`. Other training options are defined in `args.py`.

The program reports **Accuracy**, **Balanced Accuracy**, and **Macro-F1**, and saves experiment summaries in the `result/` directory.

## Acknowledgements

This implementation is developed based on the open-source code of [IceBerg](https://github.com/ZhixunLEE/IceBerg). We sincerely thank the IceBerg authors for making their code publicly available. Additional source-code attributions are retained in the relevant implementation files.
