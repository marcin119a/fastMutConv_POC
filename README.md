# fastMutConv_POC — DGMS

Lightweight variant of DeepGraphMut (Jose et al. 2025): a graph autoencoder over the NCG
protein-interaction network with a GraphSAGE-style mean-aggregation encoder (no graph
attention), pure PyTorch, no `torch_geometric`.

```
dataset.py   patient × gene binary matrix from data/joined.parquet, shared edge_index from data/NCG_network.txt
model.py     GNNLayer (mean aggregation) → GraphNorm → ELU, ×2; sigmoid-gated node decoder
losses.py    sigmoid focal loss (α = 0.25, γ = 2)
train.py     Trainer: fit / eval / best checkpoint / mean-pooled patient embeddings
main.py      CLI: train, test loss, export data/dgms_embeddings.parquet
```

`data/` is a symlink to `../data/tcga` (see the monorepo README).

## Run

```bash
pip install -r requirements.txt
python main.py --epochs 50 --batch 32 --hidden 10 --emb 10 --seed 42
#   Device: mps  …  Epoch  50/50  train=…  val=…
#   Test recon loss=…
#   Saved embeddings (7339, 10) -> data/dgms_embeddings.parquet

python main.py --no-train            # re-export embeddings from checkpoints/best.pt
python main.py --device cpu          # force a device (default: cuda > mps > cpu)
python main.py --emb-out ''          # train only, no export
python main.py --wandb --wandb-project mono_drug_deep --wandb-name dgms-50ep   # Weights & Biases
```

### Weights & Biases

`--wandb` logs the run config (all CLI args, parameter count, data sizes), per-epoch
`train/loss`, `val/loss`, `val/best_loss`, `lr`, `epoch_time_s`, gradient histograms
(`run.watch`), the test loss, the embedding std per dimension, and uploads
`dgms_embeddings.parquet` + `checkpoints/best.pt` as the `dgms_embeddings` artifact.
Log in once with `wandb login` (or set `WANDB_API_KEY`); without a login use
`--wandb-mode offline` and later `wandb sync wandb/offline-run-*`. `--wandb-entity`,
`--wandb-group`, `--wandb-tags` are passed straight to `wandb.init`.

Patient embedding = mean over the 3225 node embeddings of the encoder output (eval mode),
the same read-out as `global_mean_pool` in `DeepGraphMut_POC`. The parquet is indexed by
`case_barcode` with columns `dgms_0 … dgms_9` and feeds `../replication/compare_survival.py`.

## Input format

`joined.parquet` rows: `case_barcode`, `mutation` (float vector over the panel, non-zero =
mutated), `Hugo_Symbol_mutation` (the panel's gene order, identical in every row),
`primary_site`. Node order is the sorted gene list of the network file; the panel columns are
permuted into it. A legacy layout where `Hugo_Symbol_mutation` lists only the mutated genes
(no `mutation` column) is still accepted.
