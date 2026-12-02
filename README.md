# CausalVideoDiT

CausalVideoDiT trains an action-conditioned video Diffusion Transformer in latent space. It combines frame-wise noise levels from Diffusion Forcing with a rectified flow objective, so the model can learn from clips whose frames have different amounts of noise. The same training entry point supports Apple Silicon with MPS and NVIDIA GPUs with CUDA, including DDP and FSDP.

The repository covers offline latent encoding, training, optional teacher-student distillation, validation, replayable forecast and rollout benchmarks, checkpointing, and metrics.

## Quickstart on Apple Silicon

Clone the repository and set up a virtual environment. Python 3.11 or 3.12 is recommended. Use a PyTorch build with MPS support and bfloat16 autocast on your macOS version. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

```bash
git clone https://github.com/rookiechaos/video-dit-train.git
cd video-dit-train
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Check that PyTorch can access MPS and start the local training configuration.

```bash
python -c "import torch; print('MPS available:', torch.backends.mps.is_available())"
python train.py --config configs/mps_local.yaml
```

The startup line should show `device=mps` and `dtype=torch.bfloat16` on a supported Mac. The trainer selects CUDA first, then MPS, then CPU. A run that prints `device=cpu` uses the CPU fallback.

The local configuration has an empty `data.data_dir`, so it generates deterministic, action-driven moving blobs. After dependencies are installed, this run needs no dataset or pretrained model downloads. It uses a two-block model, trains for 200 steps, and writes to `runs/mps_local/`. For a shorter check, copy the YAML and lower `train.max_steps`. The trainer validates and saves at the final step regardless of the configured intervals. [Local configuration](configs/mps_local.yaml)

A short run on an Apple M3 Pro covered MPS bfloat16 training, validation, and checkpoint resume with `PYTORCH_ENABLE_MPS_FALLBACK=0`.

## Training on cached video latents

### Encode a PushT dataset

Install the optional preprocessing dependencies. Use a `torchvision` build compatible with the installed PyTorch.

```bash
python -m pip install datasets diffusers torchvision pillow
```

The example downloads PushT and a frozen 2D VAE. It resizes RGB frames to 128 × 128, encodes each frame using the scaled VAE posterior mean, and writes 16-frame windows with a stride of four. [PushT dataset](https://huggingface.co/datasets/lerobot/pusht_image) · [VAE model card](https://huggingface.co/stabilityai/sd-vae-ft-mse) · [Preprocessing script](scripts/preprocess.py)

```bash
python scripts/preprocess.py \
  --repo_id lerobot/pusht_image \
  --output_dir data/pusht_latents \
  --image_size 128 \
  --window_len 16 \
  --stride 4 \
  --max_episodes 200
```

The script sorts usable episodes by ID and assigns held-out episodes before creating overlapping windows. It requires at least two episodes long enough to form a window. It fits per-action min and max values on training episodes and applies the resulting transform to both splits. Choose a new or empty output directory for each preprocessing run. The script rejects a nonempty directory so clips from an earlier split cannot carry over.

Copy `configs/mps_local.yaml` to `configs/pusht_local.yaml`. In the copy, set `data.data_dir` to `data/pusht_latents` and `train.output_dir` to `runs/pusht_local`.

```bash
python train.py --config configs/pusht_local.yaml
```

### Cache format

The trainer accepts custom datasets with the same directory and tensor layout.

```text
data/my_latents/
├── action_stats.pt          # Optional for training, written by the preprocessor
├── train/
│   └── clip_000000.pt
└── val/
    └── clip_000000.pt
```

| Key in each clip | Shape | Description |
| --- | --- | --- |
| `latent` | `[C, T, H, W]` | VAE latent or an equivalent floating-point representation |
| `action` | `[T, A]` | One action vector per latent frame, using a consistent normalization |
| `episode_index` | Scalar | Episode identifier written by the preprocessor. The trainer ignores this field |

Create separate `train/` and `val/` subdirectories with clips from disjoint episodes. Both splits must contain valid clips. The trainer slices longer clips to the first `model.num_frames`. Set `model.in_channels`, `model.spatial_size`, and `model.action_dim` to match your tensors. The latent is square for the provided configs, and the spatial size must be divisible by `model.patch_size`. The training loader drops incomplete batches and raises an error at startup if each rank's training shard cannot provide a full batch. [Dataset loader](src/data.py) · [Model configuration](src/model.py)

The preprocessing script expects a Hugging Face dataset with a `train` split, `episode_index`, `frame_index`, `action`, and an image column whose name contains `image`. A dataset stored as encoded video or using a different schema needs an adapter that emits the cache above.

## Training on NVIDIA V100

Install a CUDA-enabled PyTorch build that supports the V100 (`sm_70`) and, for distributed training, NCCL. The cluster config requests FP16 with dynamic loss scaling, uses block activation checkpointing, and selects FSDP under `torchrun`. It expects a local `data/bridge_latents/` cache with four latent channels, at least 32 frames, a 32 × 32 latent grid, and seven action values per frame. The PushT example produces clips for the local config. [Cluster configuration](configs/v100_cluster.yaml)

```bash
# Single GPU
python train.py --config configs/v100_cluster.yaml

# Four GPUs on one node
torchrun --standalone --nnodes=1 --nproc_per_node=4 \
  train.py --config configs/v100_cluster.yaml
```

Multi-process `torchrun` requires CUDA and a distributed strategy. Set `train.dist_strategy` to `ddp` for DDP or `fsdp` for FSDP. The FSDP path wraps each `CausalVideoDiTBlock`, uses a sharded gradient scaler, and reduces gradients in FP32. The CUDA attention context allows the memory-efficient and math SDPA backends.

The included Slurm script submits a single-node job. Adjust its GPU, partition, and environment settings for your cluster and create the log directory before submission.

```bash
mkdir -p logs
sbatch scripts/slurm_v100.sh
```

| Default setting | MPS local | V100 cluster |
| --- | ---: | ---: |
| Latent shape per clip | `[4, 16, 16, 16]` | `[4, 32, 32, 32]` |
| Action dimension | 2 | 7 |
| DiT blocks / width / attention heads | 2 / 192 / 4 | 16 / 768 / 12 |
| Per-rank microbatch | 4 | 8 |
| Gradient accumulation | 2 | 2 |
| Training steps | 200 | 20,000 |

The effective batch size is `train.batch_size × train.grad_accum × world_size`. Use separate output directories for experiments you plan to compare.

## Model and objective

1. **Frame tokenization.** A 2D convolution divides each latent frame into patches. Learned spatial and temporal position embeddings identify each patch's location and frame.
2. **Factorized attention.** Each block applies full spatial attention within a frame, then temporal attention at each spatial patch location. The temporal mask lets a frame attend to itself and earlier frames.
3. **Action conditioning.** A per-frame action embedding is added to the noise-time embedding. AdaLN-Zero projections use this sum to modulate and gate the attention and MLP residual paths. During training, action dropout can replace a clip's complete action sequence with a learned null action.
4. **Velocity prediction.** A linear head restores the latent grid and produces one velocity tensor with the same shape as the model input. [Model source](src/model.py)

For a clean latent clip $x_0$ and Gaussian noise $\varepsilon$, the trainer samples a noise level $t$ independently per frame from a sigmoid-transformed standard normal. With probability `train.df_ctx_aug_prob` per clip, it replaces the noise levels of a random nonempty prefix with samples uniform up to `train.df_max_ctx_noise`.

```math
\begin{aligned}
x_t &= (1-t)x_0 + t\varepsilon, \\
v_{\mathrm{target}} &= \varepsilon - x_0, \\
\mathcal{L} &= \operatorname{MSE}(v_\theta(x_t,t,a), v_{\mathrm{target}}).
\end{aligned}
```

The trainer evaluates the MSE in FP32 and uses AdamW with gradient clipping, linear warmup, and cosine learning-rate decay. It maintains an exponential moving average (EMA) of model weights. A nonfinite gradient norm skips the optimizer step and the corresponding learning-rate and EMA updates. [Training source](train.py)

### Sampler-aligned noise training

Set `train.df_sampler_match_prob` to `0.2` to try sampler-aligned noise on about 20% of training clips. The default is `0.0`. The trainer selects clips independently and keeps their input length fixed. For each selected clip, it sets the history frames to `t=0` and gives the forecast block one shared `t` drawn uniformly from the reverse Euler grid. With eight Euler steps, that grid is `1`, `7/8`, through `1/8`. Only the forecast block contributes to that clip's loss. The other clips use the original Diffusion Forcing schedule and contribute loss across the full clip.

The window and grid use `benchmark.context_frames`, `benchmark.prediction_frames`, and `benchmark.sampling_steps`. An active frozen benchmark protocol supplies those settings when resuming with benchmarking enabled. The history and forecast lengths must fit within `model.num_frames`. The training option works with Flow Matching, velocity distillation, and CFG distillation. Validation uses the standard Flow Matching evaluation. When enabled, training logs include `sampler_aligned_clip_fraction`, the fraction selected on rank 0 across the step's microbatches.

For an ablation, run `0.0` and `0.2` in separate output directories with the same model, data, seed, training budget, and benchmark protocol. Compare checkpoints at the same training step. Use `benchmark_latent_mse` for the first block, generated-history rollout MSE at horizons such as 16 and 32, and `benchmark_action_gap` for action sensitivity. [Benchmark setup](#optional-latent-forecast-benchmark)

## Optional velocity distillation

Distillation trains a student to match the velocity predictions of a frozen teacher from a checkpoint. An empty or omitted `distillation.teacher_checkpoint` disables distillation in either training configuration.

Use the checkpoint from the [local quickstart](#quickstart-on-apple-silicon) as a teacher, or create it with the baseline command below. The default baseline saves `runs/mps_local/ckpt_000200.pt`.

```bash
python train.py --config configs/mps_local.yaml
cp configs/mps_local.yaml configs/mps_distill.yaml
```

In `configs/mps_distill.yaml`, set `model.hidden_dim` to `128`, `model.depth` to `1`, and `train.output_dir` to `runs/mps_distill`. Replace the `distillation` block with the following settings.

```yaml
distillation:
  teacher_checkpoint: runs/mps_local/ckpt_000200.pt
  teacher_weights: ema
  weight: 0.5
```

```bash
python train.py --config configs/mps_distill.yaml
```

Use a checkpoint written by this repository. The loader reads the teacher architecture from the checkpoint independently of the student's `model` settings. Teacher and student must use the same latent channels, spatial size, and action dimension, with compatible latent scaling and action normalization. The teacher must support at least as many frames as the student. The student may use a different depth, width, attention head count, or patch size.

`teacher_weights` defaults to `ema`. Set it to `model` to use the teacher's regular weights. Set the student's `train.output_dir` to a directory separate from the one containing the teacher checkpoint. Each training rank loads a full frozen teacher on its device, including with FSDP. Keep the configured teacher checkpoint accessible on every rank when training or resuming a student. To resume, pass the student's own checkpoint to `--resume` and keep the teacher path in the YAML.

The default `velocity` mode gives both models the same noisy latents, noise levels, and actions. They share the student's per-clip action dropout decisions and use their own learned null actions on dropped clips. With `weight` $w$, the logged training loss is $(1-w)$ times the original flow-matching MSE plus $w$ times the teacher-student velocity MSE, both evaluated in FP32. Use a weight between `0` and `1`. A weight of `0` skips loading the teacher, and a weight of `1` uses the teacher target alone. Validation reports the original flow-matching loss.

### Distill fixed-scale classifier-free guidance

Use `distillation.mode: cfg` to train a student that emits the guided velocity in one forward per Euler step. Choose an ordinary teacher trained with `model.action_dropout` strictly between `0` and `1` so it learns both action pathways. In this example, the teacher is the checkpoint from the default local training config. Copy `configs/mps_local.yaml` to `configs/mps_cfg_distill.yaml`, set `train.output_dir` to `runs/mps_cfg_distill`, and replace the distillation block.

```yaml
distillation:
  mode: cfg
  teacher_checkpoint: runs/mps_local/ckpt_000200.pt
  teacher_weights: ema
  guidance_scale: 3.0
  weight: 1.0
```

```bash
python train.py --config configs/mps_cfg_distill.yaml
```

The frozen teacher predicts `v_cond` with recorded actions and `v_uncond` with its learned null action, using identical latents and timesteps for both. The student receives recorded actions and learns the FP32 target `v_uncond + guidance_scale * (v_cond - v_uncond)`. A scale of `0` selects the unconditional velocity and a scale of `1` selects the conditional velocity. CFG mode defaults to scale `3.0` and `weight: 1.0`, which trains solely against the guided target. The student uses its trained scale for all forecasts.

### Distill eight Euler steps into four

Use the single-pass CFG checkpoint from the previous section as the eight-step teacher. An ordinary conditional checkpoint also works. Copy the teacher's training config to `configs/mps_euler_distill.yaml`, set `train.output_dir` to `runs/mps_euler_distill`, and use this distillation block.

```yaml
distillation:
  mode: euler
  teacher_checkpoint: runs/mps_cfg_distill/ckpt_000200.pt
  teacher_weights: ema
  teacher_sampling_steps: 8
  init_from_teacher: true
  weight: 1.0
```

```bash
python train.py --config configs/mps_euler_distill.yaml
```

The teacher uses two Euler updates with step size $\delta=1/8$. The student uses the endpoint to learn the FP32 effective velocity $(z_{\mathrm{start}}-z_{\mathrm{end}})/(2\delta)$ for one update. All training clips use clean history and a timestep from the coarse Euler grid `1`, `3/4`, `1/2`, `1/4`. The benchmark config selects the context and prediction lengths. The student loss covers the prediction frames. If the teacher has a distilled CFG scale, the student inherits it.

Euler mode defaults to eight teacher steps, teacher initialization, and `weight: 1.0`. Choose an even teacher step count to train a student at half that count. To start a differently sized student from its own initialization, set `init_from_teacher: false`. Training benchmarks use the student's step count automatically. The evaluator reads the saved count for offline comparisons.

## Optional latent forecast benchmark

Set `benchmark.enabled` to `true` to evaluate the trainable model weights every `benchmark.every` training steps and at the final step. For a local experiment, copy `configs/mps_local.yaml` to `configs/mps_benchmark.yaml`, enable the benchmark in the copy, and set `train.output_dir` to `runs/mps_benchmark`.

```bash
python train.py --config configs/mps_benchmark.yaml
```

The benchmark seed fixes the development subset, action pairings, and per-case noise. Each forecast holds `context_frames` of clean latents fixed at `t=0` and generates a block of `prediction_frames` from Gaussian noise. The model integrates its predicted velocity from `t=1` to `t=0` in `sampling_steps` Euler steps. A second forecast uses the same context, context actions, and initial noise, with future actions taken from another selected case. The benchmark scores the resulting latent blocks against the original held-out future frames.

The benchmark takes up to `num_samples` held-out cases and requires at least two. Set `context_frames + prediction_frames` to at most `model.num_frames`. Use `benchmark.batch_size` to control forecast memory use. It defaults to the smaller of `train.batch_size` and `2`.

Compare runs with the same validation cache, latent scaling, action normalization, input shape, seed, and forecast settings. On the synthetic dataset, frame `t` is rendered before action `t` is applied, so use a multi-frame forecast to see action effects after the first predicted frame.

| Key in `metrics.jsonl` | Measurement |
| --- | --- |
| `benchmark_samples` | Number of held-out cases evaluated |
| `benchmark_latent_mse` | Forecast MSE with recorded actions |
| `benchmark_mismatched_action_mse` | Forecast MSE with mismatched future actions |
| `benchmark_action_gap` | Mismatched-action MSE minus recorded-action MSE. A positive gap means recorded actions yielded closer forecasts of the held-out targets |
| `benchmark_changed_action_pairs` | Number of forecasts whose paired future action sequence differs from the recorded sequence |
| `benchmark_latent_mse_h{n}` | Recorded-action MSE for frame `n` of the forecast, starting at `1` |

### Replay a checkpoint benchmark

Each benchmark step saves its checkpoint and a report beside it, such as `ckpt_000100.benchmark.json`, even when that step falls outside `train.save_every`. The checkpoint carries the replay protocol, and the report contains the aggregate metrics and individual case results. To rerun the same protocol and verify both levels of results, run the evaluator from the repository root.

```bash
python scripts/eval_benchmark.py \
  --checkpoint runs/mps_benchmark/ckpt_000100.pt \
  --check \
  --output runs/mps_benchmark/replay_000100.json
```

Without `--output`, the evaluator prints JSON to standard output. Use `--data-dir` if the cache has moved. Keep the cache contents and the execution backend consistent when checking replay. For a distributed run, launch the evaluator with `torchrun` and the original rank count to use the checkpoint's distributed strategy. `--atol` and `--rtol` control numerical comparison. Without `--check`, `--weights ema` evaluates the checkpoint's EMA weights separately. When resuming training with the benchmark enabled, the checkpoint's protocol stays fixed and `benchmark.every` controls the new cadence.

### Compare teacher CFG and the distilled student

Use the same cache, benchmark seed, forecast settings, model size, and execution backend across runs. The following commands compare ordinary teacher conditioning, teacher CFG, and single-pass student inference. They assume both runs finished at step 200. Use the teacher weight type that you configured for distillation.

```bash
python scripts/eval_benchmark.py --checkpoint runs/mps_local/ckpt_000200.pt \
  --weights ema --guidance-mode conditional --timing --output runs/mps_local/conditional.json
python scripts/eval_benchmark.py --checkpoint runs/mps_local/ckpt_000200.pt \
  --weights ema --guidance-mode cfg --guidance-scale 3.0 --timing --output runs/mps_local/cfg.json
python scripts/eval_benchmark.py --checkpoint runs/mps_cfg_distill/ckpt_000200.pt \
  --weights ema --timing --output runs/mps_cfg_distill/distilled.json
```

The evaluator reads the student's distilled scale from its checkpoint. For a teacher, `--guidance-scale` by itself selects CFG mode. Configure `benchmark.guidance_mode: cfg` and `benchmark.guidance_scale` to evaluate a teacher with CFG during training. New protocols record guidance mode and scale. Existing version 1 protocols replay with ordinary conditional sampling. Offline guidance overrides retain the validation case IDs and noise seeds from a saved protocol. Use `--check` with the saved settings to verify replay.

When resuming with a different CFG distillation scale, the trainer keeps the saved cases and noise seeds and starts a new best-checkpoint comparison at the new scale.

Compare latent and generated-history rollout errors alongside the action gap. `--timing` first warms up on the same cases, then reports synchronized rank 0 forecast latency per batch and model forward counts. The timing window covers Euler integration and model forwards. At scale `3.0`, teacher CFG uses two forwards per Euler step and the student uses one. The report keeps timing separate from the replay metrics.

### Compare eight-step and four-step forecasts

Keep the same data, input clip shape, and execution backend for the teacher and student. To score a 32-frame forecast, set `benchmark.rollout_horizon: 32` in the student config. Evaluate the distilled student at four steps, then reuse its report to evaluate the same teacher weights at eight and four steps.

```bash
python scripts/eval_benchmark.py --checkpoint runs/mps_euler_distill/ckpt_000200.pt \
  --weights ema --sampling-steps 4 --timing --output runs/mps_euler_distill/euler4_distilled.json
python scripts/eval_benchmark.py --checkpoint runs/mps_cfg_distill/ckpt_000200.pt \
  --weights ema --protocol-from runs/mps_euler_distill/euler4_distilled.json \
  --sampling-steps 8 --timing --output runs/mps_cfg_distill/euler8.json
python scripts/eval_benchmark.py --checkpoint runs/mps_cfg_distill/ckpt_000200.pt \
  --weights ema --protocol-from runs/mps_euler_distill/euler4_distilled.json \
  --sampling-steps 4 --timing --output runs/mps_cfg_distill/euler4_direct.json
```

`--protocol-from` reuses the source report's case IDs, noise seeds, forecast windows, batch size, and rollout horizon on the same split. Each checkpoint supplies its own guidance settings and default step count. `--sampling-steps` overrides that count. Use `--check` with the original saved report and its step count to verify replay. Use `timing.mean_forecast_batch_ms` and `timing.model_forwards` for latency and compute, along with `benchmark_rollout_generated_mse` and `benchmark_action_gap` for forecast quality.

### Evaluate beyond one model window

Set `benchmark.rollout_horizon` to the number of future frames in the rollout. A zero value uses the single-block benchmark. A positive horizon must be at least `prediction_frames` and can be longer than `model.num_frames`. The model sees `context_frames` of history and generates up to `prediction_frames` new frames at each step. The benchmark pairs a rollout that feeds generated frames back as context with a control that refreshes context from the recorded trajectory. Both use the recorded action sequence and paired noise.

For a synthetic experiment, keep `data.data_dir` empty and set `rollout_horizon: 32`. The synthetic benchmark provides the longer trajectories automatically. For a PushT rollout, preprocess a new cache with full held-out episodes and a separate test split.

```bash
python scripts/preprocess.py \
  --repo_id lerobot/pusht_image \
  --output_dir data/pusht_rollout \
  --save_episodes \
  --val_ratio 0.15 \
  --test_ratio 0.15
```

Set `data.data_dir` to `data/pusht_rollout` in the training config. The cache stores full trajectories under `episodes/val/` and `episodes/test/` alongside the usual clip folders. Each evaluated split needs at least two episodes with `context_frames + rollout_horizon` frames. The reports include `benchmark_rollout_generated_mse`, `benchmark_rollout_real_mse`, and the corresponding per-frame errors.

### Select a checkpoint on the development split

`best_benchmark.json` points to the checkpoint with the lowest development MSE. Selection uses `benchmark_rollout_generated_mse` when rollout is enabled and `benchmark_latent_mse` for single-block evaluation. For a final comparison, pass the selected checkpoint to the evaluator with `--split test` and save a separate report.

```bash
python scripts/eval_benchmark.py \
  --checkpoint runs/mps_benchmark/ckpt_000100.pt \
  --split test \
  --output runs/mps_benchmark/test.json
```

Substitute the checkpoint named in `best_benchmark.json`. The test split uses independently held-out episodes and stays outside checkpoint selection. Compare the development and test rollout curves across runs before using benchmark results to design a curriculum experiment.

## Validation, checkpoints, and metrics

Validation uses fixed noise seeds per rank and averages the flow-matching loss over evaluated clips. Set `train.val_batches` to a positive limit on the number of batches each rank evaluates. Distributed validation combines the loss totals and valid clip counts across ranks, excluding samples added by sampler padding. Single-device and DDP runs evaluate the trainable and EMA weights on the same noise draws. FSDP stores EMA weights on rank 0's CPU and evaluates the trainable weights. The trainer writes `val_ema_loss` when it evaluates the EMA weights. With distributed training, `train_loss` is rank 0's training loss.

The trainer saves `ckpt_<step>.pt` under `train.output_dir` at `train.save_every`, benchmark steps, and the final step. Checkpoints include model and EMA weights, optimizer and learning-rate scheduler states, the scaler state, the step, and the run configuration. Benchmark-enabled runs also save the evaluation protocol and checkpoint-selection state.

```bash
python train.py --config configs/mps_local.yaml \
  --resume runs/mps_local/ckpt_000100.pt
```

The resume command uses the YAML supplied with `--config`. Keep the model and optimizer settings compatible with the checkpoint and set `train.max_steps` to a value above the saved step. When the checkpoint has an empty scaler state, the target run uses its default scaling settings. The trainer restarts its data iterator and random streams on resume, so the continuation need not match an uninterrupted run bit for bit. [Checkpoint implementation](src/checkpoint.py)

Rank 0 appends loss, gradient norm, learning rate, step time, and tokens per second to `metrics.jsonl` at their configured intervals. The memory metrics measure allocated tensor memory in MiB.

| Key | Backend | Measurement |
| --- | --- | --- |
| `peak_mem_mb` | CUDA | Peak allocated tensor memory on the logging rank |
| `current_mem_mb` | MPS | Current allocated tensor memory at the logging step |

The dashboard summarizes MPS memory as the largest logged sample. Older MPS logs stored samples under `peak_mem_mb` without device metadata. Those values appear under **Reported Peak Memory** when a legacy file is plotted.

```bash
python -m pip install matplotlib
python scripts/plot_metrics.py \
  --runs "Apple Silicon=runs/mps_local" \
  --output_dir runs/plots
```

The plotter writes `convergence_and_vspeed.png` and `summary.md`. It shows the logged training objective and reports best validation loss for model and EMA weights, with `N/A` for missing metrics. Older FSDP logs may contain the ordinary model loss under `val_ema_loss`. Those logs lack the metadata needed to identify these copies automatically. Pass multiple `label=path` arguments to compare runs. [Plotting script](scripts/plot_metrics.py)

## Repository layout

| Path | Responsibility |
| --- | --- |
| [`train.py`](train.py) | Training entry point, flow matching objective, optimizer loop, and validation |
| [`configs/`](configs/) | Local MPS and CUDA cluster examples |
| [`src/model.py`](src/model.py) | Causal video DiT and its conditioning layers |
| [`src/data.py`](src/data.py) | Cached or synthetic clips and data loaders |
| [`src/benchmark.py`](src/benchmark.py) | Replayable latent forecasts, paired action comparisons, and sliding-window rollouts |
| [`src/runtime.py`](src/runtime.py) | Device selection, autocast precision, and distributed wrappers |
| [`src/checkpoint.py`](src/checkpoint.py), [`src/ema.py`](src/ema.py), [`src/logger.py`](src/logger.py) | Checkpoint state, EMA weights, and JSONL metrics |
| [`scripts/`](scripts/) | Offline preprocessing, checkpoint evaluation, metric plots, and a Slurm launch template |

## References

- William Peebles and Saining Xie, [Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748)
- Boyuan Chen et al., [Diffusion Forcing](https://arxiv.org/abs/2407.01392)
- Xingchao Liu, Chengyue Gong, and Qiang Liu, [Flow Straight and Fast](https://arxiv.org/abs/2209.03003)
