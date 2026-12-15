<div align="center">

# Surg-Pico

### Disentangling Granular Surgical Skills from Video-Level Labels

**Julien Quarez · Marc Modat · Sebastien Ourselin · Jonathan Shapey · Alejandro Granados**

School of Biomedical Engineering and Imaging Sciences, King's College London

[![arXiv](https://img.shields.io/badge/arXiv-2611.38649-b31b1b.svg)](https://arxiv.org/abs/2611.38649)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[**Paper**](https://arxiv.org/abs/2611.38649) · [**PDF**](https://arxiv.org/pdf/2611.38649) · [**Setup**](#setup) · [**Reproducing the experiments**](#reproducing-the-experiments) · [**Citation**](#citation)

</div>

---

Official PyTorch implementation of **Surg-Pico**, a **multiple-instance partial-label learning** framework for **automated surgical skill assessment** from video. A surgical trial receives a single, often disputed **OSATS** score; Surg-Pico treats the video as a bag of clips and the raters' disagreement as a candidate set, and recovers a **skill level for every clip** from **video-level labels** alone.

<p align="center">
  <img src="assets/concept.png" width="90%" alt="Surg-Pico: per-clip skill levels from a coarse, uncertain video-level OSATS label">
</p>

## Highlights

- **Weakly supervised, clip-level skill assessment.** Building on [PiCO+](https://arxiv.org/abs/2201.08984), each clip gets a pseudo-label that may only move within the range spanned by the raters' scores.
- **Robust to label noise and inter-rater disagreement.** A per-video clean/noisy split lets clips that do not reflect the video label depart from it.
- **Prototype-based video read-out.** A video's score is decoded from the centroid of its clip embeddings against learned skill-level prototypes.
- **State of the art on JIGSAWS.** Mean Spearman ρ of **0.69** across OSATS criteria under LOSO, **+0.07** over the best previous method.
- **Close to the inter-rater ceiling on AIxSuture.** **83%** of the bound set by inter-rater reliability on the global rating score (GRS).
- **Interpretable temporal skill profiles.** Clip selection concentrates on the critical surgical gestures of each task.

## Method

<p align="center">
  <img src="assets/architecture.png" width="90%" alt="Surg-Pico architecture: Video Swin backbone with LoRA, instance classifier, projector, prototypes, momentum encoder and FIFO queue">
</p>

Clips are encoded by a Kinetics-400 pretrained **Video Swin Transformer** (Swin-T) adapted with **LoRA**. For each OSATS criterion, an instance classifier and a contrastive projector feed a self-reinforcing loop between **prototypes**, **pseudo-labels** and the classifier, with a **momentum (EMA) key encoder** and a **MoCo/SupCon**-style FIFO queue. The video prediction is read out from the normalised centroid of its clip projections. In all experiments, an **InfoNCE** regularisation term on the shared trunk latent contrasts each clip with every clip of the other trials in the training fold.

## Results

**JIGSAWS**, mean Spearman ρ over the six OSATS criteria (LOSO):

| Method | Input | Knot tying | Needle passing | Suturing | All tasks |
|---|:-:|:-:|:-:|:-:|:-:|
| APEN | kinematics | 0.66 | 0.45 | 0.59 | 0.57 |
| FCN | kinematics | 0.65 | **0.57** | 0.60 | 0.61 |
| ReCAP | kinematics | 0.70 | 0.46 | 0.62 | 0.62 |
| **Surg-Pico** | **video** | **0.75** | 0.53 | **0.68** | **0.69** |

**AIxSuture**, eight OSATS criteria:

| Metric | Official test split (labels capped at 4) | 4-fold CV |
|---|:-:|:-:|
| ρ<sub>OSATS</sub> | 0.71 | 0.77 |
| GRS ρ | 0.74 | 0.80 (83% of the √ICC bound) |
| Macro-F1 | 0.44 | 0.43 |
| Expected cost ↓ | 0.18 | 0.13 |

All numbers are means over three seeds; see the paper for standard deviations, per-criterion results and ablations.

<p align="center">
  <img src="assets/gesture_retention.png" width="90%" alt="Fraction of clips retained as clean per JIGSAWS gesture">
</p>

## Repository structure

| File | Contents |
|---|---|
| [`prepare.py`](prepare.py) | decodes videos into 10-frame clips at 2 fps, 224×224 |
| [`data.py`](data.py) | labels, candidate sets, initial pseudo-labels, cross-validation folds |
| [`splits.py`](splits.py) | official AIxSuture train/val/test split |
| [`augment.py`](augment.py) | query and key augmentations |
| [`model.py`](model.py) | Video Swin-T + LoRA, trunk, instance classifiers, projector |
| [`pico.py`](pico.py) | prototypes, FIFO queue, contrastive losses, clean/noisy split, pseudo-label updates |
| [`nce.py`](nce.py) | InfoNCE regularisation on the trunk latent, with its gradient-parity weight |
| [`train.py`](train.py) | objective, training loop, evaluation and metrics |

## Setup

```bash
git clone https://github.com/JK-rez/Surg-Pico.git
cd Surg-Pico
pip install -r requirements.txt
```

`ffmpeg` is needed for `prepare.py`. The Kinetics-400 Swin-T weights are downloaded by torchvision. Training uses one GPU.

## Data

- **[JIGSAWS](https://cirl.lcsr.jhu.edu/research/hmm/datasets/jigsaws_release/)**: the `capture1` videos, plus `JigsawOSATS.txt`, the three `meta_file_*.txt` of the release concatenated (one line per trial: `trial  skill  GRS  RT SNH TM FO OP QFP`).
- **AIxSuture** (Hoffmann et al., 2024): the videos and `OSATS.xlsx` from the dataset release.

```bash
python prepare.py --src /path/to/JIGSAWS --out clips/jigsaws
python prepare.py --src /path/to/AIxSuture --out clips/aixsuture
```

## Reproducing the experiments

Run each command with `--seed 0`, `1` and `2`. Metrics are computed on each held-out fold, averaged over the last 5 epochs (or taken at the epoch with the lowest validation expected cost on the official split), then averaged across folds. Results are written to `results/*.json`.

**JIGSAWS (LOSO / LOUO)**

```bash
python train.py --dataset jigsaws --labels JigsawOSATS.txt --clips clips/jigsaws \
  --protocol loso --candidates collapsed --delta 0.5
python train.py --dataset jigsaws --labels JigsawOSATS.txt --clips clips/jigsaws \
  --protocol louo --candidates collapsed --delta 0.5
```

**AIxSuture (official split with labels capped at 4 / 4-fold leave-multiple-users-out)**

```bash
python train.py --dataset aixsuture --labels OSATS.xlsx --clips clips/aixsuture \
  --protocol official --level_cap 4
python train.py --dataset aixsuture --labels OSATS.xlsx --clips clips/aixsuture \
  --protocol lmuo
```

**Ablation**: add these options to the JIGSAWS LOSO or AIxSuture LMUO command.

| Candidate set | Read-out | PLL module | Options |
|---|---|---|---|
| Collapsed | ReCAP | None | `--candidates collapsed --readout recap --pll none` |
| Collapsed | ReCAP | PiCO | `--candidates collapsed --readout recap --pll pico` |
| Collapsed | ReCAP | PiCO+ | `--candidates collapsed --readout recap --pll picoplus` |
| Collapsed | Centroid | PiCO+ | `--candidates collapsed --readout centroid --pll picoplus` |
| Rater hull | Centroid | PiCO | `--candidates hull --readout centroid --pll pico` |
| Rater hull | Centroid | PiCO+ | `--candidates hull --readout centroid --pll picoplus` |

## Citation

If you find this work useful, please cite:

```bibtex
@article{quarez2026surgpico,
  title   = {Surg-Pico: Disentangling Granular Surgical Skills from Video-Level Labels},
  author  = {Quarez, Julien and Modat, Marc and Ourselin, Sebastien and Shapey, Jonathan and Granados, Alejandro},
  journal = {arXiv preprint arXiv:2611.38649},
  year    = {2026}
}
```

## Acknowledgements

This work builds on [PiCO / PiCO+](https://arxiv.org/abs/2201.08984) and [ReCAP](https://arxiv.org/abs/2407.05180), and uses the torchvision implementation of [Video Swin Transformer](https://arxiv.org/abs/2106.13230).

<sub>**Keywords:** surgical skill assessment · surgical video analysis · OSATS · global rating score (GRS) · JIGSAWS · AIxSuture · open suturing skills · robot-assisted surgery · surgical data science · computer-assisted surgery · medical video understanding · multiple-instance learning (MIL) · partial-label learning (PLL) · weakly supervised learning · noisy labels · inter-rater variability · contrastive learning · prototype learning · PiCO · Video Swin Transformer · LoRA · interpretable AI</sub>
