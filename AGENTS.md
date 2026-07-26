# Notes from building this project

I built this as a small motion-forecasting research project on a fanless M2
MacBook Air with 8 GB of unified memory. These notes record the constraints and
checks that kept the experiments repeatable on that machine. They are here for
future contributors (and automated coding tools), not as an attempt to make the
project look more complicated than it is.

## Constraints I kept deliberately

- No CUDA. This is an Apple-Silicon project: no `.cuda()`, `device='cuda'`,
  `torch.cuda.*`, or `amp.GradScaler`.
- No PyTorch Geometric. Its compiled extension stack is not a useful fit for MPS,
  so the model uses ordinary padded PyTorch tensors instead.
- No `av2` devkit. Parquet is read with `pyarrow` and map JSON with `json`; this
  keeps the preprocessing dependency surface small.
- No `torch.compile`, autocast, or fp16 training. The model is deliberately
  small, and fp32 eager execution is the reliable choice on this laptop.
- No `num_workers > 0`. macOS spawn overhead and memmaps are a poor combination
  for this dataset size.
- Never set `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0`; it can push an 8 GB machine
  into swap.
- Keep tensors fixed-size with boolean masks rather than ragged batches.

## Conventions that matter to the model

- Device selection goes through one helper and every runnable script accepts a
  `--device` override for debugging:

  ```python
  def get_device():
      return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
  ```

- Attention uses `batch_first=True` and `key_padding_mask`. Pooling uses masked
  max pooling: invalid entries receive a large negative value before `.max()`.
  Leaving padded entries as zeros changes the model silently.
- Run scripts set `PYTORCH_ENABLE_MPS_FALLBACK=1`, so an unavailable MPS kernel
  falls back to CPU rather than stopping an experiment.
- The working memory target is below roughly 3.5 GB RSS. If it is exceeded,
  reduce `MAX_AGENTS` before increasing batch size; batch size stays at or below
  16 unless it has been measured again.

## How I approached the work

- I implemented one stage at a time and added an acceptance test before moving
  on. A stage is not considered done until its CPU tests pass.
- The data schema was inspected before coding against it. If the live parquet or
  map fields disagree with the written spec, the data is the source of truth.
- The implementation favours plain NumPy and PyTorch over clever abstractions:
  I want a reviewer to be able to understand the project in a short read.

## Note for automated environments

The Codex sandbox can report `torch.backends.mps.is_available() == False` on
this machine even though MPS works in a normal terminal (verified with PyTorch
2.13.0). That is a sandbox artifact, not evidence that the laptop lacks a GPU.

- Do not remove the MPS branch from `get_device()` or hardcode CPU.
- CPU tests must pass in the sandbox.
- Training, full evaluation, and parity checks are run in a normal terminal with
  MPS available; automated tools should report their commands rather than
  treating the sandbox result as a hardware diagnosis.
