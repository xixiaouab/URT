# URT: Unified Representation Transport for adapting frozen vision foundation models

Code for a parameter-efficient adapter that is inserted **before** each frozen backbone block. For the token matrix `H` entering block `l`, it adds

```
ΔH_l = γ_l · ( GELU(H V_l) ⊙ σ(W_g^T pool(H) + b_g) ) U_l^T
```

- `γ_l`: a learned scalar depth gate, initialised to zero (the adapted model starts as the pre-trained model) and sparsified by an ℓ1 penalty.
- `σ(·)`: an image-level gate computed from pooled tokens.
- `GELU(H V_l)`: a token-level response.
- `U_l`: a low-rank basis (rank `r`) kept close to orthonormal by a soft penalty `‖U^T U − I‖_F²`.

The backbone stays frozen and the token layout is unchanged. The implementation is in [`urt/model.py`](urt/model.py) (`TransportAdapter`, `AdaptedModel`).

## Layout

| Path | Content |
|---|---|
| `urt/model.py` | Adapter, wrapper around `timm` backbones (ViT, Swin, ConvNeXt), regularisers, ablation switches |
| `urt/train.py` | Classification from cached 224×224 arrays (VTAB-1k style); optional representation diagnostics (`--diag`, `--diag2`) |
| `urt/train_aug.py` | Classification from image files with crop/flip augmentation (FGVC, few-shot, full data) |
| `urt/train_seq.py` | Full-data and rehearsal-free class-incremental training |
| `urt/train_ms.py` | Multispectral classification (EuroSAT, 13 bands) |
| `urt/train_seg.py` | Semantic segmentation (ADE20K) |
| `urt/train_dg.py` | Domain-generalised segmentation (GTAV → Cityscapes / BDD100K / Mapillary) |
| `urt/train_det.py` | COCO detection and instance segmentation (Mask R-CNN heads) |
| `urt/mllm.py` | Vision-tower adaptation of frozen multimodal LLMs (Qwen-VL and InternVL families) |
| `data/download/` | Download scripts for public datasets and backbones |
| `data/prepare/` | Scripts that build manifests and cached arrays |
| `tools/` | Sanity check, efficiency profiling, ImageNet-C evaluation |

## Setup

```bash
pip install -r requirements.txt
export URT_ROOT=/path/to/workdir        # data, caches and model downloads live here (default: ./work)
export IMAGENET_ROOT=/path/to/imagenet  # only for the ImageNet-based protocols
export FGVC_ROOT=/path/to/fgvc          # manifests/ and images/ of the five FGVC datasets
```

`PYTHONPATH=. python tools/sanity.py` checks that an adapted backbone reproduces the pre-trained features at initialisation.

## Usage

Every entry point is a module; `--help` lists all options.

```bash
# VTAB-1k style classification from cached arrays
python -m urt.train --cache $URT_ROOT/cache --task caltech101 --train-split train800 --eval-splits val \
    --backbone vit_base_patch16_224.orig_in21k --rank 16 --lr 1e-3 --wd 0 --out runs/caltech101

# ADE20K segmentation; keep 500 training images aside for model selection
python -m urt.train_seg --out runs/ade --rank 16 --lr 1e-3 --holdout 500 --eval holdout

# domain-generalised segmentation
python -m urt.train_dg --out runs/dg --rank 64 --lr 3e-4 --holdout 500 --eval holdout cityscapes bdd mapillary

# multimodal vision tower (one process per GPU)
python -m torch.distributed.run --nproc_per_node=8 -m urt.mllm --model qwen --out runs/qwen --rank 16 --lr 1e-4 --eval held
```

Key options shared by the trainers: `--rank` (basis rank), `--lam-orth` and `--lam-depth` (penalty weights, defaults `1e-2` and `1e-3`), and `--variant`, a comma-separated list of ablation switches: `nogamma`, `nogate`, `nolocal`, `nostiefel`, `cls`, `gammanormal`, `cayley`.

Each run writes `result.json` (arguments, training log, metrics, adapter and backbone parameter counts) into `--out`.

## Protocol

Hyper-parameters are selected only on data held out from the training set (`train800`/`val` for VTAB-1k, `--holdout` elsewhere). The test or validation split of a benchmark is evaluated once with the selected configuration.

## Data

Run the scripts in `data/download/` and then the matching ones in `data/prepare/`. Cityscapes, ACDC and Mapillary Vistas require an account with their providers and are not downloaded automatically. Weights and datasets are not included in this repository.
