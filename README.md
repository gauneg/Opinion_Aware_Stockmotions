# Opinion-Aware Emotion Classification for Financial Text

Fine-grained emotion classification on the **StockEmotions** dataset, augmented with
structured **opinion graphs** (Unified Opinion Concepts, UOC). A transformer encoder
(BERT / RoBERTa) is fused with a **Graph Attention Network (GATv2)** over the per-sentence
opinion graph, and the combined representation drives a 12-way emotion classifier.

Incorporating opinion semantics improves classification over the plain transformer baselines
(e.g. BERT macro-F1 33.25 → 37.88 with concatenation fusion; RoBERTa 37.57 → 38.01 with gated fusion).

## Repository layout

```
src/emotion_classifier/
  train.py                     # train a model (config set at top of file)
  test.py                      # evaluate a trained checkpoint, dumps predictions to artifacts/
  models/transGAT_architecture.py   # EmoWithOpinions: transformer + GATv2 fusion
  utils/                       # dataset, collation, evaluation, span matching
  hyperparam_searcher/         # Bayesian sweep training entrypoints
  sweep_runner.py, sweep_configs.py  # W&B sweep definitions
  artifacts/                   # per-example test predictions for the reported models
src/analysis/                  # result analysis notebooks (significance, emotion Sankey)
datasets/generated/            # augmented dataset: train.json / dev.json / test.json
datasets/resources/            # lab2id.json (label map), emotion_mapping.json
datasets/stockemotions/        # source StockEmotions splits
datasets/stance_detection/     # auxiliary stance data
```

## Dataset

`datasets/generated/{train,dev,test}.json` — each record holds the sentence text, its emotion
label, and a `uocs` field: a list of opinion structures (holder / sentiment / target / aspect /
qualifier) that are converted into a graph and fed to the GAT. The 12 emotion classes and their
indices are in `datasets/resources/lab2id.json`.

## Setup

```bash
pip install -r requirements.txt
```

`torch_geometric` may require a build matched to your Torch/CUDA version — see the
[PyG install guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).

## Training

The model, fusion type, and hyperparameters are set at the top of `train.py`
(`MODEL_NAME`, config dict). Run from the module directory so the relative data paths resolve:

```bash
cd src/emotion_classifier
python train.py
```

To reproduce the hyperparameter search, use the W&B sweeps:

```bash
python sweep_runner.py
```

## Evaluation

Point `MODEL_PATH` in `test.py` at a trained checkpoint, then:

```bash
cd src/emotion_classifier
python test.py
```

This writes per-example predictions to `artifacts/<run>.json`. The reported-model prediction
dumps are already included in `artifacts/` (BERT / BERT-GNN-cat / RoBERTa / RoBERTa-GNN-gated).

## Reported results (test set macro-F1)

| Model            | Fusion        | Macro-F1 |
|------------------|---------------|----------|
| BERT             | —             | 33.25    |
| BERT-GNN         | concatenation | 37.88    |
| RoBERTa          | —             | 37.57    |
| RoBERTa-GNN      | gated         | 38.01    |

## Citation

If you use this code or the augmented dataset, please cite:

> Gaurav Negi and Paul Buitelaar. *Semantically Enriching Investor Micro-blogs for
> Opinion-Aware Emotion Analysis: A Practical Approach.* arXiv:2605.03092, 2026.

```bibtex
@article{negi2026semantically,
  title   = {Semantically Enriching Investor Micro-blogs for Opinion-Aware Emotion Analysis: A Practical Approach},
  author  = {Negi, Gaurav and Buitelaar, Paul},
  journal = {arXiv preprint arXiv:2605.03092},
  year    = {2026},
  url     = {https://arxiv.org/abs/2605.03092}
}
```
