# Changelog

## Local implementation release preparation — 2026-12-03

This source package follows the current local ZEBRA implementation. It does not
claim a match to an uninspected server checkpoint or reproduce published metrics.

### Local implementation changes relative to the original GitHub code

- Add Stage1 CLIP supervision for the condition/invariant branch (default weight 0.5).
- Select the best Stage1 checkpoint using condition-branch retrieval; initialize Stage2
  from `brain_model.pth` by default.
- Keep the Accelerate/DDP wrapper around training calls to the outer model.
- Use BF16 for training and reconstruction, with finite-value and gradient diagnostics.
- Save auxiliary blurry reconstructions and blend them at metric time by default.
- Record checkpoint training arguments and compatibility metadata; support resume.

The Stage2 loss formula, frozen module set, model parameter layout and DDIM sampling
remain those of the current local implementation.

### Packaging and portability changes

- Use repository-relative dataset and encoder defaults, with explicit path overrides.
- Repair single-GPU launches and Slurm execution from a scheduler spool directory.
- Route the reconstruction output tag through downstream metrics, captions and enhancement.
- Reject invalid launcher arguments and incompatible two-stage resume requests early.
- Allow explicit Stage1 dataset relocation without relaxing model-structure checks.
- Join cache paths correctly when a user-supplied directory has no trailing slash.
- Correct CLI examples and describe archive extraction, checkpoint selection and evaluation modes.
- Bound dependencies for the reference legacy PyTorch environment.
- Exclude development logs, caches, editor state, experiments and large external weights.

The local and Slurm learning-rate defaults remain distinct (`1e-4` and `5e-5`).
