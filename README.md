<div align="center">

<h1>Unified Representation Transport</h1>

<h3>Rethinking Vision Foundation Model Adaptation:<br>A Unified Representation Transport Framework</h3>

<p>
<b>Xi Xiao</b><sup>1</sup> &nbsp;·&nbsp;
<b>Yuqi Li</b><sup>2</sup> &nbsp;·&nbsp;
<b>Hao Xu</b><sup>3</sup> &nbsp;·&nbsp;
<b>Tianyang Wang</b><sup>1</sup> &nbsp;·&nbsp;
<b>Yingli Tian</b><sup>2</sup>, <i>IEEE Fellow</i> &nbsp;·&nbsp;
<b>Haibin Ling</b><sup>4</sup>, <i>IEEE Fellow</i>
</p>

<p>
<img src="assets/affiliations/uab.png" width="32" height="32" align="middle" alt=""> &nbsp;<sup>1</sup> University of Alabama at Birmingham
&nbsp;&nbsp;&nbsp;
<img src="assets/affiliations/ccny.png" width="32" height="32" align="middle" alt=""> &nbsp;<sup>2</sup> The City College of New York, CUNY
<br>
<img src="assets/affiliations/harvard.png" width="32" height="32" align="middle" alt=""> &nbsp;<sup>3</sup> Harvard University
&nbsp;&nbsp;&nbsp;
<img src="assets/affiliations/westlake.png" width="32" height="32" align="middle" alt=""> &nbsp;<sup>4</sup> Westlake University
</p>

<p>Contact: <a href="mailto:xxiao@uab.edu">xxiao@uab.edu</a></p>

<p>
<a href="#reproduce-the-paper-in-one-line"><img src="https://img.shields.io/badge/reproduce-one%20command-2ea44f" alt="Reproduce with one command"></a>
<a href="https://github.com/xixiaouab/URT/releases/tag/checkpoints-v1"><img src="https://img.shields.io/badge/checkpoints-613%20released-1f6feb" alt="613 checkpoints"></a>
<img src="https://img.shields.io/badge/python-3.9%2B-3776ab?logo=python&logoColor=white" alt="Python 3.9+">
<img src="https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch 2.1+">
<a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-yellow" alt="MIT license"></a>
<img src="https://img.shields.io/badge/status-under%20review-lightgrey" alt="Under review">
</p>

<p>
<a href="#quick-start">Quick start</a> ·
<a href="#reproduce-the-paper-in-one-line">Reproduce the paper</a> ·
<a href="#results">Results</a> ·
<a href="#train-your-own">Train your own</a> ·
<a href="#data">Data</a> ·
<a href="#citation">Citation</a>
</p>

<img src="assets/architecture.png" width="94%" alt="Architecture of the transport adapter">

</div>

> **One small adapter, placed in front of every frozen block.** The same module covers image classification, dense prediction, continual learning, distribution shift and the vision towers of multimodal LLMs, with the backbone untouched.

## Highlights

- **One operator, many settings.** The identical adapter is used with ViT, Swin, ConvNeXt, DINOv2, EVA-02, CLIP and the vision towers of Qwen3-VL and InternVL3.5.
- **Small.** Typically 0.1–2% of the backbone parameters; 78.9 on VTAB-1k with DINOv2 ViT-G/14 at 0.26%.
- **Safe to insert.** The depth gate starts at zero, so the adapted model is exactly the pre-trained model before training.
- **Reproducible.** All 613 checkpoints behind the reported numbers are released, and one command re-evaluates any of them.

## What it does

The backbone stays frozen. Before each block `l`, the token matrix `H` receives a low-rank residual:

```
ΔH_l = γ_l · ( GELU(H V_l) ⊙ σ(W_gᵀ pool(H) + b_g) ) U_lᵀ
```

| Part | Role |
|---|---|
| `GELU(H V_l)` | token-level response: every token is projected onto `r` directions |
| `σ(W_gᵀ pool(H) + b_g)` | image-level gate computed from the pooled tokens |
| `U_l` | rank-`r` basis that writes the update back, kept near-orthonormal by `‖UᵀU − I‖²` |
| `γ_l` | scalar depth gate, zero at initialisation (the model starts exactly as the pre-trained one) and sparsified by an ℓ1 penalty |

The token layout is untouched, so the same module drops into ViT, Swin, ConvNeXt, detection and segmentation backbones, and the vision towers of multimodal LLMs. The whole method is about 60 lines in [`urt/model.py`](urt/model.py).

## Quick start

```bash
git clone https://github.com/xixiaouab/URT.git && cd URT
pip install -r requirements.txt
export URT_ROOT=/path/to/workdir          # data, caches, checkpoints and outputs live here (default: ./work)

PYTHONPATH=. python tools/sanity.py       # adapted backbone == pre-trained backbone at initialisation
```

## Reproduce the paper in one line

Every "Ours" number in the paper has a released checkpoint. One command downloads the checkpoints of a group, evaluates them on the benchmark's test split, and prints the result next to the recorded value:

```bash
python reproduce.py vtab_vit_b16          # one group
python reproduce.py fgvc fewshot --gpus 8 # several groups, 8 GPUs
python reproduce.py all --gpus 8          # everything
python reproduce.py list                  # show the groups
```

Nothing is trained and no hyper-parameter is chosen at this stage. The benchmark data has to be prepared first (see [Data](#data)); checkpoints are fetched automatically into `$URT_ROOT/checkpoints/`.

| Group | Benchmark | Checkpoints | Size |
|---|---|---:|---:|
| `vtab_vit_b16` | VTAB-1k, ViT-B/16 (IN-21k), 19 tasks × 3 seeds | 57 | 194 MB |
| `vtab_vit_l16` · `vtab_mae_b16` · `vtab_mocov3_b16` | VTAB-1k on ViT-L/16, MAE, MoCo v3 | 57 each | 577 · 179 · 217 MB |
| `vtab_dinov2_b14` · `vtab_dinov2_l14` | VTAB-1k on DINOv2 B/14, L/14 | 57 each | 236 · 740 MB |
| `vtab_swin_b` · `vtab_convnext_b` | VTAB-1k on Swin-B, ConvNeXt-B | 57 each | 335 · 351 MB |
| `vtab_dinov2_g14` | VTAB-1k on DINOv2 G/14 (full operator of the ablation table) | 19 | 231 MB |
| `fgvc` | CUB, NABirds, Flowers, Dogs, Cars × 3 seeds | 15 | 23 MB |
| `fewshot` | 5 datasets × 1/2/4/8/16 shots × 3 seeds | 75 | 186 MB |
| `fulldata` | CIFAR-100, Food-101, Aircraft, UCF101, ImageNet-1K | 13 | 37 MB |
| `continual` | Split CIFAR-100, Split ImageNet-R, DomainNet (class-incremental) | 9 | 9 MB |
| `imagenet_16shot` | 16-shot ImageNet-1K → V2 / R / A | 3 | 10 MB |
| `robust_science` | Waterbirds, PathMNIST, OCTMNIST, EuroSAT (13 bands) | 12 | 59 MB |
| `dense_ade20k` | ADE20K segmentation (DINOv2-G, EVA-02-L, CLIP-G) | 3 | 306 MB |
| `dense_coco` | COCO detection and instance segmentation | 3 | 521 MB |
| `dense_dgss` | GTAV → Cityscapes / BDD100K / Mapillary | 3 | 371 MB |
| `mllm` | Qwen3-VL-8B and InternVL3.5-8B vision towers | 2 | 6 MB |

A checkpoint holds only the trained parameters (adapters and task head); frozen backbones come from `timm` / the HuggingFace hub. The full list with the exact arguments and recorded numbers of every checkpoint is [`checkpoints/manifest.json`](checkpoints/manifest.json).

<details>
<summary><b>What the output looks like</b></summary>

```
== vtab_vit_b16: VTAB-1k, ViT-B/16 (IN-21k)
   task                       metric          recorded  this run   seeds
   caltech101                 test               93.14     93.14       3
   ...
   recorded  Natural 80.9 | Specialized 85.3 | Structured 58.1 | mean of the three groups 74.8
   this run  Natural 80.9 | Specialized 85.3 | Structured 58.1 | mean of the three groups 74.8
   57 of 57 numbers evaluated; largest |difference| from the recorded value: 0.000
```

</details>

## Results

All numbers are means over three seeds unless a single run is noted. "Params" is the share of trainable adapter parameters relative to the backbone.

**VTAB-1k** (mean of the Natural / Specialized / Structured group means)

| Backbone | Natural | Specialized | Structured | Mean | Params (%) |
|---|---:|---:|---:|---:|---:|
| ViT-B/16 (IN-21k) | 80.9 | 85.3 | 58.1 | **74.8** | 0.94 |
| ViT-L/16 | 82.8 | 85.3 | 56.8 | **75.0** | 0.81 |
| MAE ViT-B/16 | 67.0 | 81.9 | 57.9 | **68.9** | 0.86 |
| MoCo v3 ViT-B/16 | 75.5 | 84.2 | 62.3 | **74.0** | 1.06 |
| DINOv2 ViT-B/14 | 83.0 | 85.7 | 58.6 | **75.8** | 1.16 |
| DINOv2 ViT-L/14 | 84.2 | 87.3 | 64.7 | **78.7** | 1.05 |
| Swin-B | 81.3 | 86.1 | 58.2 | **75.2** | 1.62 |
| ConvNeXt-B | 82.1 | 85.2 | 62.3 | **76.5** | 1.68 |
| DINOv2 ViT-G/14, fixed rank 16 | 85.2 | 87.3 | 64.4 | **78.9** | 0.26 |

**Fine-grained, few-shot and full-data classification** (ViT-B/16)

| FGVC | CUB | NABirds | Flowers | Dogs | Cars |
|---|---:|---:|---:|---:|---:|
| Top-1 | 88.6 | 86.3 | 99.3 | 92.6 | 85.6 |

| Few-shot (shots) | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| Aircraft | 9.6 | 13.0 | 20.6 | 32.5 | 49.1 |
| Cars | 10.9 | 16.8 | 28.9 | 50.7 | 71.3 |
| Flowers | 94.3 | 97.7 | 98.8 | 99.2 | 99.5 |
| Food-101 | 51.1 | 65.3 | 72.0 | 77.1 | 80.4 |
| Pets | 75.6 | 87.9 | 89.3 | 91.0 | 91.4 |

| Full data | CIFAR-100 | Food-101 | Aircraft | UCF101 | ImageNet-1K (1 run) |
|---|---:|---:|---:|---:|---:|
| Top-1 | 91.7 | 90.4 | 76.5 | 85.8 | 82.5 |

**Continual learning and distribution shift**

| Class-incremental | Split CIFAR-100 | Split ImageNet-R | DomainNet |
|---|---:|---:|---:|
| Final accuracy A_T | 85.9 | 68.1 | 84.0 |
| Forgetting F_T | 4.6 | 6.4 | 4.4 |

| 16-shot ImageNet-1K | IN-val | IN-V2 | IN-R | IN-A |
|---|---:|---:|---:|---:|
| Top-1 | 79.6 | 69.3 | 42.8 | 28.4 |

| | Waterbirds (avg / worst group) | PathMNIST | OCTMNIST | EuroSAT (13 bands) |
|---|---:|---:|---:|---:|
| Top-1 | 95.7 / 82.4 | 93.7 | 91.9 | 99.3 |

**Dense prediction** (single run each)

| Backbone | ADE20K mIoU (ss / ms) | COCO AP box / mask | GTAV → Citys. / BDD / Map. (mIoU) | Avg |
|---|---:|---:|---:|---:|
| DINOv2-G | 56.9 / 57.8 | 44.0 / 39.9 | 67.8 / 61.2 / 70.0 | 66.3 |
| EVA-02-L | 57.5 / 58.5 | 48.3 / 42.7 | 65.2 / 59.6 / 67.9 | 64.2 |
| CLIP-G | 53.1 / 54.4 | 35.7 / 33.6 | 55.1 / 51.7 / 60.9 | 55.9 |

**Multimodal vision towers** (single run each; only the vision tower is adapted, the LLM is frozen)

| Model | POPE (rand / pop / adv) | TextVQA | DocVQA | MMStar | OCRBench |
|---|---:|---:|---:|---:|---:|
| Qwen3-VL-8B | 90.4 / 89.1 / 87.4 | 84.3 | 95.2 | 66.6 | 835 |
| InternVL3.5-8B | 91.6 / 90.8 / 87.7 | 78.1 | 91.0 | 65.8 | 794 |

## Train your own

Every trainer is a module; `--help` lists all options and each run writes `result.json` (arguments, log, metrics, parameter counts) into `--out`.

```bash
# VTAB-1k style classification from cached arrays
python -m urt.train --cache $URT_ROOT/cache --task caltech101 --train-split train800 --eval-splits val \
    --backbone vit_base_patch16_224.orig_in21k --rank 16 --lr 1e-3 --wd 0 --out runs/caltech101

# ADE20K segmentation, 500 training images kept aside for model selection
python -m urt.train_seg --out runs/ade --rank 16 --lr 1e-3 --holdout 500 --eval holdout

# multimodal vision tower, one process per GPU
python -m torch.distributed.run --nproc_per_node=8 -m urt.mllm --model qwen3 --out runs/qwen3 --rank 2 --lr 1e-3 --eval held
```

Useful switches shared by the trainers:

| Option | Meaning |
|---|---|
| `--rank` | rank `r` of the basis |
| `--lam-orth`, `--lam-depth` | weights of the orthonormality and depth-gate penalties (defaults `1e-2`, `1e-3`) |
| `--variant` | ablations, comma separated: `nogamma`, `nogate`, `nolocal`, `nostiefel`, `cls`, `gammanormal`, `cayley` |
| `--save` / `--load` | write / evaluate the trained parameters (`last.pt`) |

### The protocol behind the numbers

Hyper-parameters (rank, learning rate, weight decay) are chosen **per dataset, only on data held out from the training set**; the test split is evaluated once with the chosen configuration.

```bash
# 1. search: run a grid on the held-out split (train800 -> val for VTAB-1k, --holdout elsewhere)
# 2. select: best held-out score; ties go to the smaller rank, then smaller lr, then smaller weight decay
python tools/select_config.py runs/search --metric val --out selected.json
# 3. final: print the commands that retrain the selected configurations on the full training set
python tools/final_commands.py selected.json --module urt.train --out-dir runs/final --seeds 0 1 2 -- \
    --cache $URT_ROOT/cache --train-split train1000 --eval-splits test > final.sh
# 4. report: tables from the finished runs
python tools/tabulate.py vtab runs/final
```

## Data

Run the script in `data/download/` and then the matching one in `data/prepare/`; they write under `$URT_ROOT`.

| Benchmarks | Download | Prepare |
|---|---|---|
| VTAB-1k, FGVC | manifests + images under `$FGVC_ROOT` | `prep_cache.py`, `prep_fgvc.sh` |
| Few-shot, ImageNet shifts | `dl_fewshot_ood.sh` | `prep_fs.sh`, `make_fewshot_manifests.py`, `prep_ood.sh` |
| CIFAR-100, Food-101, ImageNet-R, DomainNet, UCF101, Waterbirds | `dl_cifar_food.sh`, `dl_domainnet_inc.sh` | `prep_misc.py`, `prep_food.py`, `prep_new.sh` |
| PathMNIST, OCTMNIST, EuroSAT | `dl_sci.sh` | `prep_sci.py`, `prep_ms.py` |
| ADE20K, COCO | `dl_ade.sh`, `dl_coco.sh` | `prep_coco.sh` |
| GTAV, Cityscapes, BDD100K, Mapillary | `dl_dgss.sh` | — |
| Multimodal models and benchmarks | `dl_mllm.py`, `dl_mllm2.py`, `dl_mllm3.py` | `prep_mllm.py`, `prep_mllm2.py` |
| Backbones | `download_backbones.py` | — |

- ImageNet-1K is read from `$IMAGENET_ROOT`. Cityscapes and Mapillary Vistas need an account with their providers.
- The MoCo v3 ViT-B/16 backbone uses the official `linear-vit-b-300ep.pth.tar`, expected in `$URT_ROOT/weights/`.
- Datasets and backbone weights are not redistributed here.

## Repository layout

```
urt/
  model.py        adapter, wrapper for timm backbones, regularisers, ablation switches
  train.py        classification from cached arrays (VTAB-1k style) + representation diagnostics
  train_aug.py    classification from image files with augmentation (FGVC, few-shot, full data)
  train_seq.py    full-data and rehearsal-free class-incremental training
  train_ms.py     multispectral classification (EuroSAT, 13 bands)
  train_seg.py    semantic segmentation (ADE20K)
  train_dg.py     domain-generalised segmentation
  train_det.py    COCO detection / instance segmentation
  mllm.py         vision-tower adaptation of frozen multimodal LLMs
reproduce.py      evaluate the released checkpoints
checkpoints/      manifest of the released checkpoints
tools/            selection, tabulation, sanity check, efficiency profiling, ImageNet-C
data/             download and preparation scripts
```

## Citation

If this code or the checkpoints are useful for your work, please cite:

```bibtex
@article{xiao2026urt,
  title   = {Rethinking Vision Foundation Model Adaptation: A Unified Representation Transport Framework},
  author  = {Xiao, Xi and Li, Yuqi and Xu, Hao and Wang, Tianyang and Tian, Yingli and Ling, Haibin},
  journal = {Under review},
  year    = {2026}
}
```

## Acknowledgements

The backbones are loaded through [timm](https://github.com/huggingface/pytorch-image-models) and [Transformers](https://github.com/huggingface/transformers). We thank the authors of the datasets and pre-trained models used in this work.

## License

Released under the [MIT License](LICENSE). Datasets and pre-trained backbones keep their own licenses.
