# Reproducibility notes

## Checkpoint meanings

| File | Meaning |
| --- | --- |
| `brain_model.pth` | Best Stage1 checkpoint by condition-branch retrieval |
| `brain_model_last.pth` | Last Stage1 epoch |
| `brain_model_prior.pth` | Best Stage2 checkpoint by teacher-forced retrieval |
| `brain_model_prior_last.pth` | Last Stage2 epoch; default reconstruction selector `last` |

Stage2 validation passes the image embedding target to the prior. Its checkpoint-selection
metric is therefore not a measure of independently sampled reconstruction quality. The image
reconstruction script uses prior sampling. Use reconstruction metrics to report inference results.

New Stage1 checkpoints carry condition-supervision metadata. Untagged legacy checkpoints require
the explicit `--allow_untagged_stage1` option when invoking `train_zebra.py` directly, after compatibility
has been established. `--allow_data_relocation` independently permits the same dataset at a different
path. Neither option establishes dataset identity; the latter does not relax architecture checks.

## Launcher defaults

| Setting | `run.sh` | `run_slurm.sh` |
| --- | --- | --- |
| Epochs per training stage | 50 | 50 |
| Batch size per process | 16 | 16 |
| Learning rate | `1e-4` | `5e-5` |
| Training precision | BF16 | BF16 |
| Stage2 starting checkpoint | Best Stage1 | Best Stage1 |
| Reconstruction checkpoint | Positional `last` / `prior` | `CKPT`, default `last` |
| Reconstruction seed | 42 | 42 |
| DDIM prior sampling | 20 steps, condition scale 1 | 20 steps, condition scale 1 |

These are source defaults, not a recovered record of a server run. GPU count changes effective
batch size. Record the actual launcher command, GPU count, environment and checkpoint metadata
when reproducing or publishing an experiment.

## Evaluation modes

- With a saved blurry tensor: default metrics use 70% reconstruction plus 30% blurry reconstruction.
- With `--no-use_blur`: metrics use the original reconstruction tensor only.
- Without a blurry tensor: metrics print that blending is unavailable and use original reconstructions.
- With `--mode enhance`: the same blending rule applies to enhanced reconstructions.

State the subject, checkpoint selector, reconstruction seed, output tag, enhancement mode and
blending mode for each reported result. The flags use underscores: `--no-use_blur`, `--no-blurry_recon`.

## Environment scope

`constraints.txt` protects the documented Python 3.10 / PyTorch 2.1 installation from dependency drift.
It is not a complete lockfile and is not an export of the original experiment environment.
The bounds follow [PyTorch's NumPy compatibility guidance](https://github.com/pytorch/pytorch/issues/107302),
[OpenCV's release notes](https://github.com/opencv/opencv-python/releases), and the
[Accelerate 0.24.1 package requirements](https://pypi.org/project/accelerate/0.24.1/).

TorchData is not needed by the active ZEBRA pipeline. Vendored SGM dataset scaffolding is retained
for source continuity, but its separate training-data tools and dependencies are not supported by
this installation. Xformers is optional in the active attention path; no platform-specific wheel is forced.

## Validation and artifacts

The source package includes lightweight regression checks, executable launcher tests with mocked
training commands, and checkpoint metadata tests. These can run without installing model dependencies.
They do not train a model, load the large checkpoints, or establish CUDA numerical equivalence.

This release preparation does not include a fresh dependency installation, server experiment inspection,
or GPU training/reconstruction run. The trained ZEBRA weights and measured results must be matched to
the source before being published as an accompanying checkpoint release.

For an accompanying weight release, record the source revision, held-out subject, training arguments,
checkpoint filename/hash, package environment and result-file provenance. Include the selected Stage2
checkpoint for inference; include Stage1 separately if users should retrain Stage2. External foundation
model weights remain separate downloads under their respective distribution terms.
