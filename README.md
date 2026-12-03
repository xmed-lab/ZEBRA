# [NeurIPS 2025] ZEBRA

**Towards Zero-Shot Cross-Subject Generalization for Universal Brain Visual Decoding**

[Paper](https://arxiv.org/abs/2510.27128) · [Project repository](https://github.com/xmed-lab/ZEBRA)

ZEBRA decodes visual information from fMRI across subjects without subject-specific fine-tuning.
It separates subject-related and semantic representations to learn features that generalize to an unseen subject.

![ZEBRA architecture](assets/framework.png)

## This version

This release packages the updated local implementation. It retains Stage1 condition-branch supervision
(default weight `0.5`), the full Stage1 gradient graph, synchronized multi-GPU training, and BF16 execution.
Stage2 uses the same eight-term training objective and frozen modules as the local implementation.

Default evaluation blends `0.7 * reconstruction + 0.3 * blurry reconstruction` when a saved blurry output exists.
This also applies to enhanced reconstructions. Report the blending setting with results: blended metrics use a
different evaluation setting from the original unCLIP-only metrics.

See [CHANGELOG.md](CHANGELOG.md) and [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for version and checkpoint details.

## Installation

The reference installation uses Linux, Python 3.10, PyTorch 2.1.0 and CUDA 11.8.
Training and reconstruction require a CUDA GPU with BF16 support.

```bash
conda create -n zebra python=3.10
conda activate zebra
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt -c constraints.txt
pip check
```

The constraints retain the legacy PyTorch/NumPy stack; they are not an export of the server environment.
The vendored `generative_models/sgm` package is included. Run commands below from the repository root.
Initial model loading and evaluation can download OpenCLIP, BLIP-2, torchvision and SwAV weights.

## Data and pretrained components

```bash
python download_dataset.py
```

The downloader saves to `./NSD_fsLR`; it does not extract archives. If the downloaded snapshot contains the
following archives, extract them into that same directory:

```bash
python -m zipfile -e NSD_fsLR/fmri_npy.zip NSD_fsLR
python -m zipfile -e NSD_fsLR/nsddata_stimuli.zip NSD_fsLR
```

The dataset root must contain `fmri_npy/`, `nsddata_stimuli/`, `COCO_73k_annots_curated.npy`,
`sub1257_shared_triallabel.npy`, and `unique_triallabel.npy`. For another location, run
`python download_dataset.py --local_dir /path/to/NSD_fsLR` and set `DATA_DIR` when launching.

Download `checkpoint_120000.pth` and `fMRI_AutoEncoder.yaml` from
[Neuropictor](https://huggingface.co/Fudan-fMRI/neuropictor/tree/main/ckpt/fMRI2fMRI_UKB)
into `pretrained_weights/fMRI2fMRI_UKB/`, or set `FMRI_CKPT_DIR` to their directory.

Download the remaining pretrained components:

```bash
mkdir -p pretrained_weights
cd pretrained_weights
wget -c -O unclip6_epoch0_step110000.ckpt 'https://huggingface.co/datasets/pscotti/mindeyev2/resolve/main/unclip6_epoch0_step110000.ckpt?download=true'
wget -c -O convnext_xlarge_alpha0.75_fullckpt.pth 'https://huggingface.co/datasets/pscotti/mindeyev2/resolve/main/convnext_xlarge_alpha0.75_fullckpt.pth?download=true'
wget -c -O sd_image_var_autoenc.pth 'https://huggingface.co/datasets/pscotti/mindeyev2/resolve/main/sd_image_var_autoenc.pth?download=true'
# Required only for enhancement (stage 6):
wget -c -O zavychromaxl_v30.safetensors 'https://huggingface.co/datasets/pscotti/mindeyev2/resolve/main/zavychromaxl_v30.safetensors?download=true'
cd ..
```

`pretrained_weights/coco_tokens_avg_proj.pth` is included because Stage1 loads it directly.
Trained ZEBRA checkpoints and experiment outputs are separate artifacts, not included in this source package.

## Train, reconstruct and evaluate

The launcher takes five positional arguments:

```bash
bash run.sh GPU EXP STAGES SUBJECT CKPT
# One GPU, full pipeline, subject 1 held out:
bash run.sh 0 zebra 1234567 1 last
# Two GPUs, training only:
bash run.sh 0,1 zebra 12 1 last
```

| Argument | Meaning |
| --- | --- |
| `GPU` | CUDA device list, such as `0` or `0,1` |
| `EXP` | Experiment name; outputs go to `EXP/exp_<name>/` |
| `STAGES` | Selected stage digits from the table below |
| `SUBJECT` | Held-out subject: `1`, `2`, `5`, or `7` |
| `CKPT` | Stage2 inference checkpoint: `last` or `prior` |

| Stage | Operation |
| --- | --- |
| 1 | Train the fMRI backbone |
| 2 | Train the diffusion prior |
| 3 | Reconstruct images and save blurry reconstructions |
| 4 | Evaluate reconstructions |
| 5 | Generate BLIP-2 captions |
| 6 | Enhance reconstructions |
| 7 | Evaluate enhanced reconstructions |

To reconstruct from an existing checkpoint, put it under `EXP/exp_zebra/subj_1/checkpoints/` and run
`bash run.sh 0 zebra 34 1 last`. `last` loads `brain_model_prior_last.pth`; `prior` loads `brain_model_prior.pth`.
The latter is selected by teacher-forced validation retrieval, not independently sampled reconstruction quality.

### Runtime settings

```bash
DATA_DIR=/path/to/NSD_fsLR FMRI_CKPT_DIR=/path/to/fMRI2fMRI_UKB bash run.sh 0 zebra 1234 1 last
# Resume only the intended training stage:
RESUME_FROM_CKPT=EXP/exp_zebra/subj_1/checkpoints/brain_model_last.pth bash run.sh 0 zebra 1 1 last
# Keep an alternative reconstruction and its downstream outputs together:
OUTPUT_TAG=last_repeat bash run.sh 0 zebra 34567 1 last
```

Stage2 defaults to the best Stage1 checkpoint, `brain_model.pth`. Set `STAGE1_CKPT=brain_model_last` to select
its last epoch. If a compatible Stage1 checkpoint used the **same dataset at a different filesystem location**,
set `ALLOW_DATA_RELOCATION=1` when launching stage 2. Otherwise a recorded/current data-path mismatch remains
an error. This override does not verify data identity or relax model-structure checks.

For Slurm, activate the environment, change to the repository root, and submit:

```bash
sbatch --account=YOUR_ACCOUNT --partition=YOUR_PARTITION run_slurm.sh
```

The template requests one node with eight GPUs. Adapt its resource settings to your cluster. Set `ZEBRA_ROOT`
when submitting from another directory. The local launcher uses learning rate `1e-4`; the Slurm template uses
`5e-5`, preserving their respective local-project defaults.

### Evaluate without blurry blending

```bash
python eval/run_metrics.py --root_dir EXP --exp zebra --subj 1 --ckpt last --no-use_blur
```

Use `--no-blurry_recon` with `eval/recon.py` to skip generating blurry outputs. For direct reconstruction
commands outside the launcher, set `PYTHONPATH=.`. Default metrics fall back to unblended reconstruction if the
blurry file is absent; record the blending flag and whether a blurry tensor was available when comparing runs.

## Validation

The lightweight checks do not require a GPU or model weights:

```bash
python -B -m unittest discover -s tests -p 'test_*.py' -v
bash -n run.sh
bash -n run_slurm.sh
```

These checks cover source contracts, checkpoint metadata handling and launcher command routing. They do not
establish GPU training performance or equivalence to a particular server experiment.

## Citation and third-party code

```bibtex
@article{wang2025zebra,
  title={ZEBRA: Towards Zero-Shot Cross-Subject Generalization for Universal Brain Visual Decoding},
  author={Wang, Haonan and Lu, Jingyu and Li, Hongrui and Li, Xiaomeng},
  journal={arXiv preprint arXiv:2510.27128},
  year={2025}
}
```

Third-party origins and bundled license notices are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
