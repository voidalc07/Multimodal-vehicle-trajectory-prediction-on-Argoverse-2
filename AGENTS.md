# AGENTS.md — read before writing any code

Target machine: **MacBook Air M2, 8 GB unified memory, fanless.** All code must run here.

## Hard bans

- **No CUDA.** No `.cuda()`, no `device='cuda'`, no `torch.cuda.*`, no `amp.GradScaler`.
- **No PyTorch Geometric.** No `torch_geometric`, `torch_scatter`, `torch_sparse`, `torch_cluster`.
  These are compiled CUDA extensions with no MPS kernels. Reference implementations of
  VectorNet/HiVT all use them — do not copy that pattern.
- **No `av2` devkit.** Read the parquet with `pyarrow` and the map with `json` directly.
- **No `torch.compile`.** Slower and buggier than eager on MPS.
- **No autocast / fp16 training.** Model is small; fp32 is fine. Mixed precision on MPS is flaky.
- **No `num_workers > 0`** in DataLoader. macOS uses spawn; with a memmap dataset it buys nothing.
- **Never set `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0`.** On 8 GB it swaps the machine to death.
- **No ragged/variable-length tensors.** Everything is padded to fixed shape + a boolean mask.

## Required patterns

- Device resolution goes through one helper, used everywhere:
  ```python
  def get_device():
      return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
  ```
  Every script must accept `--device` to override to `cpu` for debugging.
- Attention: `torch.nn.MultiheadAttention` / `TransformerEncoderLayer` with
  `batch_first=True` and `key_padding_mask`. Pass `need_weights=False`.
- Pooling over padded dims: masked max-pool. Fill invalid positions with a large
  negative number **before** `.max()`, never rely on zeros.
- Set `PYTORCH_ENABLE_MPS_FALLBACK=1` in the run scripts so an unimplemented op
  falls back to CPU instead of crashing.

## Memory budget (8 GB, shared with the OS)

Keep peak process RSS under ~3.5 GB. If you need more, reduce `MAX_AGENTS` before
anything else. Do not raise batch size above 16 without measuring.

## Working style

- One stage at a time. Do not scaffold future stages ahead of time.
- Every stage has an acceptance test in `tests/`. The stage is not done until it passes.
- **Verify field names against real data before trusting SPEC.md.** The spec was written
  from memory. Stage 1 starts by printing the actual parquet schema and map JSON keys.
  If they differ from the spec, follow the data and say so.
- Prefer plain numpy/torch over clever abstractions. This is a portfolio repo; it should
  be readable by a hiring manager in ten minutes.

## Sandbox note — MPS is invisible to you

The Codex sandbox reports `torch.backends.mps.is_available() == False` on this
machine. This is a sandbox artifact. The hardware has a working MPS backend,
verified outside the sandbox on torch 2.13.0.

- Do NOT conclude MPS is unavailable. Do NOT hardcode `device='cpu'`.
- Do NOT "fix" the device helper to remove the mps branch.
- Keep `get_device()` exactly as specified in this file.
- All tests must run on CPU and must pass in the sandbox.
- Training, eval, and the parity check are launched by the human in a normal
  terminal. Do not attempt to run them yourself — report the command instead.
