# SPEC.md — Multimodal trajectory prediction on Argoverse 2

Predict 6 s of future motion for the focal agent, given 5 s of history for all nearby
agents plus HD map lane centrelines. Output 6 modes with probabilities.

## Task definition (AV2 Motion Forecasting, single-agent)

- Each scenario is 11 s at 10 Hz = **110 timesteps**, indices 0–109.
- **Observed window**: timesteps 0–49 (5 s).
- **Prediction window**: timesteps 50–109 (60 steps, 6 s).
- Exactly one track per scenario is the **focal track** — the only one scored.

## Config (tuned for 8 GB M2 Air)

```python
T_HIST      = 50
T_FUT       = 60
MAX_AGENTS  = 32      # focal agent is always index 0
MAX_POLY    = 64      # map polylines
POLY_LEN    = 20      # points per polyline after resampling
RADIUS      = 50.0    # metres, around focal agent at t=49
N_MODES     = 6
D_MODEL     = 64
N_LAYERS    = 3
N_HEADS     = 4
BATCH       = 16
LR          = 3e-4
EPOCHS      = 40
OBJECT_TYPES = ["vehicle", "pedestrian", "motorcyclist", "cyclist", "bus",
                "static", "background", "construction", "riderless_bicycle", "unknown"]
# Fixed vocabulary. Never derive from the data. Unseen type -> index of "unknown".
```

## Stage 1 — Preprocessing to a memmap

Input: `data/raw/{train,val}/<scenario_id>/` containing
`scenario_<id>.parquet` and `log_map_archive_<id>.json`.

### Expected parquet columns (VERIFY FIRST)

`observed, track_id, object_type, object_category, timestep, position_x, position_y,
heading, velocity_x, velocity_y, scenario_id, focal_track_id, city`

`object_category`: 3 = FOCAL_TRACK, 2 = SCORED_TRACK, 1 = UNSCORED, 0 = FRAGMENT.
`object_type`: string, one of `vehicle, pedestrian, motorcyclist, cyclist, bus, static,
background, construction, riderless_bicycle, unknown`.

### Expected map JSON (VERIFY FIRST)

Top-level keys include `lane_segments`, `pedestrian_crossings`, `drivable_areas`.
Each lane segment has a precomputed `centerline` (list of `{x,y,z}`) — use it directly.
Resample to `POLY_LEN` points by arc length. Do NOT derive the centreline from the
left/right boundaries. Drop the z coordinate.

### Agent-centric normalisation

Let `origin = focal position at t=49` and `theta = focal heading at t=49`.
Rotate by `-theta` and translate by `-origin`. Apply to **every** coordinate:
all agent history, the future, and all map points. After this the focal agent sits at
the origin pointing along +x.

Store `origin` (2,) and `theta` (1,) per sample so predictions can be mapped back to
world frame for visualisation.

### Output arrays (fp16 except masks/ints)

| name | shape | dtype | contents |
|---|---|---|---|
| `hist` | `[N, 32, 50, 4]` | f16 | `x, y, dx, dy` — dx,dy = delta from previous step, 0 at t=0 |
| `hist_mask` | `[N, 32, 50]` | bool | True where the track has a real observation |
| `agent_type` | `[N, 32]` | int8 | index into the object_type vocabulary, -1 for padding |
| `mapf` | `[N, 64, 20, 4]` | f16 | `x, y, dx, dy` — dx,dy = vector to next point, 0 at last |
| `map_mask` | `[N, 64, 20]` | bool | True for real points |
| `fut` | `[N, 60, 2]` | f16 | focal agent future, normalised frame |
| `fut_mask` | `[N, 60]` | bool | True where future is observed |
| `origin` | `[N, 2]` | f32 | world-frame origin |
| `theta` | `[N]` | f32 | world-frame rotation |
| `focal_in_intersection` | `[N]` | bool | is_intersection of the lane segment nearest the focal agent at t=49 |

Selection rules:
- Agents: keep the focal track at index 0. Then all other tracks with a valid
  observation at t=49, sorted by distance to focal at t=49, take up to 31.
- Polylines: lane centrelines whose closest point is within `RADIUS`, sorted by that
  distance, take up to 64. Ignore pedestrian crossings and drivable areas for v1.
- **Drop any scenario where the focal future is not fully observed** (all 60 steps).

Write with `np.lib.format.open_memmap` into `data/proc/{split}/`, one file per array,
plus a `meta.json` with `N` and the config used.

Preprocessing must be resumable: skip scenarios already written, log failures to
`failed.txt` and continue rather than aborting the run.

## Stage 2 — Model

```
AgentEncoder:  hist[B,32,50,4] + type embedding
               -> MLP(4 -> 64 -> 64) per timestep
               -> masked max-pool over T  -> [B,32,64]
MapEncoder:    mapf[B,64,20,4]
               -> MLP(4 -> 64 -> 64) per point
               -> masked max-pool over POLY_LEN -> [B,64,64]
Fusion:        concat -> [B,96,64], token_padding_mask [B,96]
               + learned type-of-token embedding (agent vs map)
               -> 3x TransformerEncoderLayer(d=64, heads=4, ff=256, batch_first=True,
                                             norm_first=True)
Head:          take token 0 (focal agent)  -> [B,64]
               traj = MLP(64 -> 256 -> 6*60*2) -> [B,6,60,2]
               logits = MLP(64 -> 64 -> 6)     -> [B,6]
```

Predict trajectories as **cumulative offsets**: the head outputs per-step deltas,
then `torch.cumsum` over the time axis. This makes short-horizon accuracy easy and
stops the model emitting discontinuous jumps.

Total params should land around 300–500k. Print the count at init.

## Stage 3 — Loss (winner-takes-all)

```python
# pred [B,6,60,2], gt [B,60,2], mask [B,60]
err  = (pred - gt.unsqueeze(1)).norm(dim=-1)          # [B,6,60]
ade  = (err * mask.unsqueeze(1)).sum(-1) / mask.sum(-1, keepdim=True)
best = ade.argmin(dim=1).detach()                      # [B]  <-- MUST be detached
reg  = smooth_l1(pred[arange(B), best], gt, reduction='none')
reg  = (reg.sum(-1) * mask).sum() / mask.sum()
cls  = cross_entropy(logits, best)
loss = reg + 1.0 * cls
```

The `.detach()` on `best` is the single most important line in the repo. Without it,
gradients flow through mode selection and all 6 modes collapse onto the same trajectory.

## Stage 4 — Metrics (K = 6, on val)

- `minADE_6` — mean L2 over the 60 steps for the best-ADE mode
- `minFDE_6` — L2 at t=109 for the best-FDE mode
- `MR_6` — fraction of scenarios where best-FDE > 2.0 m
- `brier-minFDE_6` — `minFDE_6 + (1 - p_best)^2`, where `p_best` is the softmax
  probability of the mode that achieved minFDE

Baselines to report alongside:
1. **Constant velocity** — extrapolate the focal agent's velocity over the last 10
   observed steps. Single mode, so `p = 1.0`.
2. **Constant yaw-rate** — extrapolate speed and turn rate from the last 10 steps.

## Stage 5 — Visualisation

Render 5 GIFs to `assets/`: history in one colour, ground-truth future in another,
all 6 predicted modes with opacity proportional to probability, lane centrelines in
light grey. Draw in **world frame** (un-normalise with `origin`/`theta`).

Pick scenes deliberately: an unprotected left turn, a roundabout or curved
intersection, a lane change, a stationary/creeping agent, and one clear failure case.

## Reporting rules (non-negotiable for credibility)

- Report on the **val** split. AV2's test split withholds futures.
- State plainly in the README: number of training scenarios used, number of val
  scenarios evaluated, hardware, and training time.
- Never imply leaderboard parity. Published numbers use ~200k training scenarios.
- Build a separate **hard slice** for failure analysis: focal agents whose heading
  changes by more than 30° across the prediction window. Report metrics on it
  separately — do not fold it into the headline number, and do not train on a
  turn-stratified subset.
