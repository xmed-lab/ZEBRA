# [NeurIPS 2025] ZEBRA

**Towards Zero-Shot Cross-Subject Generalization for Universal Brain Visual Decoding**

[![arXiv](https://img.shields.io/badge/arXiv-2510.27128-b31b1b.svg)](https://arxiv.org/abs/2510.27128)
[![Hugging Face Checkpoints](https://img.shields.io/badge/Hugging%20Face-Checkpoints-yellow.svg)](https://huggingface.co/McGregorW/ZEBRA)
[![Hugging Face Dataset](https://img.shields.io/badge/Hugging%20Face-Dataset-blue.svg)](https://huggingface.co/datasets/McGregorW/NSD_fsLR)

ZEBRA decodes visual experiences from fMRI across unseen subjects without subject-specific fine-tuning by disentangling subject-related and semantic representations.

![ZEBRA architecture](assets/framework.png)

## Installation

Requires Linux, Python 3.10, PyTorch 2.1.0, and a CUDA GPU with BF16 support.

```bash
conda create -n zebra python=3.10
conda activate zebra
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

## Data and Pretrained Weights

**1. Preprocessed NSD dataset**

```bash
python download_dataset.py
python -m zipfile -e NSD_fsLR/fmri_npy.zip NSD_fsLR
python -m zipfile -e NSD_fsLR/nsddata_stimuli.zip NSD_fsLR
```

**2. Pretrained fMRI encoder**

Download `checkpoint_120000.pth` and `fMRI_AutoEncoder.yaml` from [Neuropictor](https://huggingface.co/Fudan-fMRI/neuropictor/tree/main/ckpt/fMRI2fMRI_UKB) into `pretrained_weights/fMRI2fMRI_UKB/`.

**3. Reconstruction weights** (`coco_tokens_avg_proj.pth` is already included)

```bash
mkdir -p pretrained_weights && cd pretrained_weights
wget -c -O unclip6_epoch0_step110000.ckpt 'https://huggingface.co/datasets/pscotti/mindeyev2/resolve/main/unclip6_epoch0_step110000.ckpt?download=true'
wget -c -O convnext_xlarge_alpha0.75_fullckpt.pth 'https://huggingface.co/datasets/pscotti/mindeyev2/resolve/main/convnext_xlarge_alpha0.75_fullckpt.pth?download=true'
wget -c -O sd_image_var_autoenc.pth 'https://huggingface.co/datasets/pscotti/mindeyev2/resolve/main/sd_image_var_autoenc.pth?download=true'
wget -c -O zavychromaxl_v30.safetensors 'https://huggingface.co/datasets/pscotti/mindeyev2/resolve/main/zavychromaxl_v30.safetensors?download=true' # Stage 6 only
cd ..
```

## Quick Start

Run training, reconstruction, and evaluation from the repository root with `run.sh`:

```bash
bash run.sh GPU EXP STAGES SUBJECT CKPT

# Single GPU, full pipeline (subject 1 held out)
bash run.sh 0 zebra 1234567 1 last

# Multi-GPU, training only
bash run.sh 0,1 zebra 12 1 last

# Or download our pretrained Subject 1 checkpoints from Hugging Face and run inference/eval
huggingface-cli download McGregorW/ZEBRA --local-dir ./EXP
bash run.sh 0 zebra 34 1 last
```

- `GPU`: CUDA device IDs (e.g., `0` or `0,1`)
- `EXP`: Experiment name (outputs saved under `EXP/exp_<EXP>/`)
- `STAGES`: Digits `1`–`7` to run in sequence:
  - `1` Train fMRI backbone · `2` Train diffusion prior · `3` Reconstruct images · `4` Evaluate
  - `5` Caption reconstructions (BLIP-2) · `6` Enhance reconstructions · `7` Evaluate enhanced
- `SUBJECT`: Held-out test subject (`1`, `2`, `5`, or `7`)
- `CKPT`: Stage 2 checkpoint selector (`last` or `prior`)

**Additional options & documentation**
- Custom paths / resume: `DATA_DIR=...`, `FMRI_CKPT_DIR=...`, `RESUME_FROM_CKPT=...` (see `bash run.sh --help`)
- Slurm cluster template: `sbatch --account=... --partition=... run_slurm.sh`
- Evaluation without blurry blending: `python eval/run_metrics.py --root_dir EXP --exp zebra --subj 1 --ckpt last --no-use_blur`
- Details on checkpoints, environment constraints, release changes, and third-party notices: [REPRODUCIBILITY.md](REPRODUCIBILITY.md), [CHANGELOG.md](CHANGELOG.md), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)

## Citation

```bibtex
@article{wang2025zebra,
  title={ZEBRA: Towards Zero-Shot Cross-Subject Generalization for Universal Brain Visual Decoding},
  author={Wang, Haonan and Lu, Jingyu and Li, Hongrui and Li, Xiaomeng},
  journal={arXiv preprint arXiv:2510.27128},
  year={2025}
}
```
