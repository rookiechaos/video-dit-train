# CausalVideoDiT

Train and evaluate an action-conditioned video Diffusion Transformer in latent space. CausalVideoDiT combines rectified flow with per-frame noise levels from Diffusion Forcing. It supports velocity distillation, single-forward classifier-free guidance (CFG), and few-step Euler distillation through the same training entry point.

The evaluation tools forecast held-out latent frames, test action conditioning, and measure drift across rollout windows. A saved benchmark protocol lets you replay a checkpoint or compare different samplers on the same cases and noise.

[Apple Silicon quickstart](#quickstart-on-apple-silicon) · [Single-GPU PushT baseline](#single-gpu-pusht-baseline) · [PushT and custom data](#prepare-video-latents) · [Model scaling](#scale-the-model) · [Quantization](#quantization-aware-fine-tuning) · [Distillation](#distillation-modes) · [Benchmarks](#optional-latent-forecast-benchmark) · [Measured 8-to-4 comparison](#measured-8-to-4-comparison) · [V100 and distributed training](#nvidia-v100-and-distributed-training) · [Sequence parallelism](#sequence-parallel-temporal-attention) · [Cloud TPU](#cloud-tpu-with-pytorchxla)

## Quickstart on Apple Silicon

Use Python 3.11 or 3.12, macOS 14 or newer, and a compatible PyTorch 2.6 or newer build. The runtime verifies MPS bfloat16 autocast with a device operation at startup. Run the commands from the repository root after cloning. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

```bash
git clone https://github.com/rookiechaos/video-dit-train.git
cd video-dit-train
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -c "from src.runtime import setup_runtime; runtime = setup_runtime(); print(runtime.device, runtime.dtype)"
python train.py --config configs/mps_local.yaml
```

The trainer selects CUDA, MPS, or CPU in that order. On MPS, the startup line shows `device=mps` and `dtype=torch.bfloat16`. The local config generates deterministic moving-blob trajectories, so this run needs no dataset or pretrained weights. It trains for 200 steps and saves the final checkpoint at `runs/mps_local/ckpt_000200.pt`. For a shorter smoke test, copy the YAML, use a separate `train.output_dir`, and reduce `train.max_steps`. Validation and checkpoint saving run at the final step. [Local configuration](configs/mps_local.yaml)

## Single-GPU PushT baseline

The PushT preset uses dense FP16 flow matching with a 16-frame clip, 16 × 16 latents, two-dimensional actions, and an effective batch of eight. It runs for 2,000 steps and benchmarks a 64-frame rollout on fixed validation episodes. Use a Python 3.11 environment on the CUDA node. The following CUDA 12.6 wheels include Volta support for V100. [PushT configuration](configs/pusht_cuda.yaml) · [PyTorch wheel support](https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-pusht.txt
python -m pip check
```

Run the following stages from the repository root. Preparation downloads the pinned PushT and VAE revisions, splits 206 episodes by ID before creating overlapping clips, and keeps full validation and test episodes. The cache checker verifies the split membership, frame indices, shapes, tensor values, and long-rollout coverage. Training repeats the check, probes CUDA attention and its gradients, and records the package versions, repository revision, YAML, and cache fingerprint in `runs/pusht_cuda/run_manifest.json`. [Pinned dataset](https://huggingface.co/datasets/lerobot/pusht_image/tree/1b84c4882e2ab57ccfa3135e4becec6448a32f22) · [Pinned VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse/tree/31f26fdeee1355a5c34592e401dd41e45d25a493) · [Baseline launcher](scripts/pusht_baseline.py)

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/pusht_baseline.py prepare
python scripts/pusht_baseline.py check
CUDA_VISIBLE_DEVICES=0 python scripts/pusht_baseline.py train
```

For a short first run, copy the preset and set a fresh `train.output_dir`, a smaller `train.max_steps` and `train.warmup_steps`, and shorter save and evaluation intervals. Pass the copied YAML with `--config`. To continue, pass `--resume <checkpoint>` to the launcher’s `train` stage and set `train.max_steps` above the saved step. The cache fingerprint must match. By default, resuming restores the model and optimizer and restarts the data iterator and random streams. Set `train.resume_mode: exact` at the start of a run to preserve those streams across restarts.

Use the benchmark's training report for checkpoint replay, then select among saved candidates on validation and evaluate the selected checkpoint on the test split.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/eval_benchmark.py \
  --checkpoint runs/pusht_cuda/ckpt_002000.pt --check

CUDA_VISIBLE_DEVICES=0 python scripts/eval_pusht.py \
  --checkpoint runs/pusht_cuda/ckpt_*.pt \
  --data-dir data/pusht_baseline --output-dir runs/pusht_cuda_eval
```

The evaluator checks that the train, validation, and test episode IDs in the manifest are disjoint and that the held-out episode files match their declared split and frame ranges. The evaluation directory contains paired validation reports, `selection.json`, and `test.json` with the selected model's rollout MSE and a last-observed-frame persistence baseline. The held-out test uses the validation sampler settings, draws its own test cases and noise, and accepts an explicit sliding rollout horizon override. The default export decodes three test episodes with the pinned VAE. MP4 panels show the recorded trajectory, the generated-history forecast, and the persistence forecast from left to right. By default the evaluator uses the training checkpoint's resolved weight source and selection metric. Use `--weights` or `--selection-metric` to override a policy for all candidates. [PushT evaluator](scripts/eval_pusht.py)

The baseline checker requires each episode's sliding windows to cover the configured stride exactly once. For caches with a PushT manifest, training records the manifest SHA-256 and the episode IDs found in the training clips. This record includes the sources of resumed weights, warm starts, and distillation teachers. Before scoring any candidate, `eval_pusht.py` checks every candidate against the evaluation manifest and held-out episodes. Moving an unchanged cache preserves its identity.

Keep the original `run_manifest.json` alongside legacy baseline checkpoints. If training evidence is unavailable, `--allow-unverified-splits` permits exploratory scoring. Inspect `training_split_verified` in each report and `all_training_splits_verified` in `selection.json` before comparing runs. A conflicting manifest or known overlap always stops evaluation.

The same checks apply to `scripts/eval_benchmark.py` and `scripts/compare_self_rollout.py`. Pairing a protocol or reusing validation settings for test still checks each checkpoint's training sources and the reference cache digest when recorded. A new checkpoint without training evidence cannot borrow a legacy manifest from its directory. Historical reports without split evidence remain replayable with `--check`. Custom caches without split manifests produce unverified scores. Training with a PushT benchmark also rejects known conflicts in the parent checkpoints before selecting a validation best.

The trainer reads split evidence from the checkpoint state that supplied the weights. It checks the current training clips against validation and test data even with periodic benchmarks disabled. Keep episode IDs consistent across splits. When the cache declares action normalization, its `fit_split` must be `train`.

Version 3 of `cache_provenance` records SHA-256 digests for the available clip and episode collections and ordered frame hashes for the effective training windows, including those of parent models and teachers. A complete training window of at least two frames that occurs anywhere in a held-out trajectory stops the run, even after a filename or episode ID change. The comparison uses the actual training prefix, including shorter Euler and rollout windows. It matches exact float32 latent and action values. Re-encoding a trajectory or changing its values can defeat this check if the original ID is also lost.

The evaluator compares the history and target of each real-history forecast against every offset in the training windows. This includes later sliding windows and the shorter final block of a rollout. Validation and test must also have disjoint scored windows. For version 2 checkpoints, keep the original training clips available when evaluating shorter forecasts so the evaluator can reconstruct the frame hashes.

If you stage test files after training, include the validation data used for selection. Rollout evaluation needs the validation episodes. When adding a new representation of a split, keep a copy that the checkpoint already identifies. For example, include the original validation clips alongside newly staged validation episodes. Where episode and frame indices are available, all copies of the same held-out frame must agree on both latent and action values. Custom caches without these indices have sequence checks only.

Resuming with a held-out collection temporarily unmounted preserves its digest in `inherited_split_sha256s` for the same manifest. Remounting changed files fails verification. If evidence is missing, exploratory evaluation requires `--allow-unverified-splits` and records an unverified result. This flag cannot override a known conflict.

The initial scan reads cached tensors and increases startup time. Keep the files fixed during the run. Loaders check file versions as they read clips, and the benchmark checks the selected cases around each evaluation. For a manifest-backed benchmark with missing parent evidence, `train.py --allow-unverified-splits` permits an exploratory run and marks the score unverified. Known conflicts still stop selection. The TPU launcher and self-rollout comparison forward the same option.

PushT evaluation uses one temporary snapshot per candidate. It retains the current winner while evaluating the next candidate, then uses the winning snapshot for test scores and video export. Reports include `checkpoint_sha256`. Allow space beside the output directory for up to two checkpoint copies. The three-arm self-rollout comparison takes one temporary snapshot of the initial checkpoint and records its digest in `summary.json`.

The launcher, direct training, and PushT evaluator share the same split and window checks. They use the original preprocessing window length, even when a smaller model crops each clip. For version 3 checkpoints that recorded full validation and test episodes, an evaluation-only copy can omit sliding clips when scoring episode rollouts.

## Prepare video latents

### Encode PushT

Install the optional data and VAE dependencies. Use a `torchvision` build compatible with your PyTorch installation.

```bash
python -m pip install datasets diffusers torchvision pillow
python scripts/preprocess.py \
  --repo_id lerobot/pusht_image \
  --output_dir data/pusht_rollout \
  --image_size 128 \
  --window_len 16 \
  --stride 4 \
  --max_episodes 200 \
  --val_ratio 0.15 \
  --test_ratio 0.15 \
  --save_episodes
```

The preprocessor resizes RGB frames to 128 × 128 and encodes the scaled posterior mean with a frozen 2D VAE. It splits complete episodes before creating overlapping clips and fits the action min-max transform on training episodes. `--test_ratio` reserves an independent test split. `--save_episodes` also writes complete validation and test trajectories for long rollouts. Use a new or empty output directory for each preprocessing run. [PushT dataset](https://huggingface.co/datasets/lerobot/pusht_image) · [VAE model card](https://huggingface.co/stabilityai/sd-vae-ft-mse) · [Preprocessor](scripts/preprocess.py)

Copy `configs/mps_local.yaml` to `configs/pusht_local.yaml`. In the copy, set `data.data_dir: data/pusht_rollout` and `train.output_dir: runs/pusht_local`, then run the following command.

```bash
python train.py --config configs/pusht_local.yaml
```

### Custom caches

```text
data/my_latents/
├── action_stats.pt
├── train/clip_000000.pt
├── val/clip_000000.pt
├── test/clip_000000.pt
└── episodes/
    ├── val/episode_000001.pt
    └── test/episode_000002.pt
```

Each clip stores `latent` with shape `[C, T, H, W]` and `action` with shape `[T, A]`. The preprocessor also writes `episode_index`, and complete episodes include `frame_index`. Training requires separate nonempty `train/` and `val/` clip folders. The `test/` folder, full-episode directories, and `action_stats.pt` are optional for training. Group custom splits by episode and use compatible latent scaling and action normalization across them.

Model settings specify the input channels, square latent grid, patch size, frame count, and action dimension. The spatial size must be divisible by the patch size. The loader uses the first `model.num_frames` frames of each clip. Each rank needs enough training samples for one full microbatch. The PushT preprocessor expects an image-based Hugging Face dataset with `episode_index`, `frame_index`, and `action` columns. Encoded video datasets or other schemas can be converted to the same cache layout. [Data loader](src/data.py) · [Model configuration](src/model.py)

## Train and distill

### Model and objective

A 2D patch projection tokenizes each latent frame. Each DiT block applies frame-local spatial attention, causal temporal attention at each patch position, and an MLP. Per-frame time and action embeddings condition the blocks through AdaLN-Zero, and a linear head predicts a velocity with the same shape as the input. Action dropout can replace an entire action sequence with a learned null action. [Model](src/model.py)

The base objective regresses the rectified flow velocity in FP32.

```math
\begin{aligned}
x_t &= (1-t)x_0 + t\varepsilon, \\
v_{\mathrm{target}} &= \varepsilon - x_0, \\
\mathcal{L} &= \operatorname{MSE}(v_\theta(x_t,t,a), v_{\mathrm{target}}).
\end{aligned}
```

Diffusion Forcing draws a separate noise level for every frame by applying a sigmoid to a standard normal draw. With probability `train.df_ctx_aug_prob`, the trainer replaces the levels in a random history prefix with uniform samples up to `train.df_max_ctx_noise`. Optimization uses AdamW, gradient clipping, linear warmup, cosine decay, and EMA weights. A nonfinite gradient norm skips the optimizer, scheduler, and EMA updates for that step. [Training loop](train.py)

### Scale the model

Generate a new training YAML from a target parameter count. This example starts with the 2.07M-parameter local preset and generates a 4.65M-parameter model with width 240, three blocks, and five attention heads.

```bash
python scripts/scale_model.py --config configs/mps_local.yaml \
  --target-params 5000000 --output configs/mps_5m.yaml --run-dir runs/mps_5m
python train.py --config configs/mps_5m.yaml
```

The scaler adjusts width in whole attention heads and searches depths from half to twice the depth proportional to that width, rounded to whole blocks. It preserves the per-head dimension and chooses the closest parameter count in this family. Larger targets produce equal or larger models by parameter count. Because the available shapes are discrete, the achieved count can fall above or below the target. The command prints the exact base and scaled counts and preserves the latent geometry, frame capacity, action representation, and benchmark settings for comparisons.

Train a resized model in a fresh run directory. For an active Euler distillation recipe, the generator sets `init_from_teacher: false` when the model shape changes, so training uses the same frozen teacher with a fresh student. In Python, use `scale_model_config(DiTConfig(...), target_params)` and `count_model_parameters(config)`. [Scaling API](src/scaling.py)

### Train with VSA spatial attention

Set `model.spatial_attention: vsa` to enable frame-local trainable sparse attention in every block. The same routing runs during training and sampling. Each head ranks spatial K/V tiles with pooled Q/K scores and computes token-level attention over its selected tiles. A learned zero-initialized gate adds the coarse attention output. Temporal attention retains its causal mask and existing history cache. [VSA paper](https://arxiv.org/abs/2505.13389)

```yaml
model:
  spatial_attention: vsa
  vsa_tile_size: 4
  vsa_top_k: 2
  vsa_backend: gather
```

`vsa_tile_size` is the side of a square in patch tokens and must divide `spatial_size / patch_size`. `vsa_top_k` counts selected K/V tiles per query tile and head. Use `null` to select every tile. A full tile budget with zero-initialized gates matches the dense model. Use `--init-from` to load dense model and EMA weights into a VSA config with a fresh optimizer. To introduce sparsity after warmup, reduce `vsa_top_k` and resume the VSA checkpoint in a fresh output directory. Each checkpoint records its own tile budget. Changing the effective VSA routing budget starts a fresh best-checkpoint comparison.

```bash
python train.py --config configs/vsa_pusht.yaml \
  --init-from runs/pusht_cuda/ckpt_002000.pt
```

The `gather` backend uses standard PyTorch on CPU, MPS, and CUDA. It copies the selected K/V tiles and serves as the numerical reference. On CUDA, `vsa_backend: flex` enables compiled block-sparse FlexAttention for compatible sparse shapes. Use PyTorch 2.13 or newer, an Ampere-or-newer GPU, and a power-of-two tile area of at least 64 patch tokens. The PushT preset uses four 16-token tiles per frame and selects two. Use a larger patch grid to benchmark the compiled backend. Compare complete training steps and hold the checkpoint evaluation protocol fixed when measuring rollout quality. [PushT preset](configs/vsa_pusht.yaml) · [PyTorch FlexAttention](https://docs.pytorch.org/docs/stable/nn.attention.flex_attention.html)

### Quantization-aware fine-tuning

Set `model.quantization: w8a8` to simulate symmetric INT8 weights per output channel and dynamic INT8 activations per token. Set `w4a16` to simulate symmetric INT4 weights per output channel while keeping activations at the runtime's floating-point precision. The default `none` uses regular linear layers. Quantization covers Q/K/V, attention output projections, and feed-forward linear layers in each DiT block. Embeddings, adaptive norms, the final projection, and the K/V cache use the usual floating-point computation and storage.

The forward pass rounds and dequantizes each targeted tensor, and the backward pass uses a straight-through gradient. Training and evaluation apply the same operation to model and EMA weights. Checkpoints keep floating-point master weights and the existing parameter names. These modes measure simulated quantization quality with floating-point kernels. [PyTorch QAT](https://docs.pytorch.org/ao/stable/workflows/qat.html)

The [PushT QAT preset](configs/qat_pusht.yaml) reuses the baseline latent cache. It runs for 500 steps with a fresh optimizer and writes to `runs/qat_pusht`. Warm-start from the baseline checkpoint to load its model and EMA weights. Resume with the QAT recipe to restore the optimizer as well. Changing the quantization mode on resume starts a new best-checkpoint comparison.

```bash
source_ckpt=runs/pusht_cuda/ckpt_002000.pt
qat_dir=runs/qat_pusht
python train.py --config configs/qat_pusht.yaml --init-from "$source_ckpt"
qat_ckpt="$qat_dir/ckpt_000500.pt"

python scripts/eval_benchmark.py --checkpoint "$source_ckpt" --split test --weights ema \
  --quantization none --output "$qat_dir/source_fp_test.json"
python scripts/eval_benchmark.py --checkpoint "$source_ckpt" --split test --weights ema \
  --quantization w8a8 --protocol-from "$qat_dir/source_fp_test.json" \
  --output "$qat_dir/source_w8a8_test.json"
python scripts/eval_benchmark.py --checkpoint "$qat_ckpt" --split test --weights ema \
  --protocol-from "$qat_dir/source_fp_test.json" --output "$qat_dir/qat_w8a8_test.json"
```

On the same backend, compare the first two reports to measure the effect of rounding on identical weights. Compare the last two to measure fine-tuning under the same simulated precision. Use action gap and rollout MSE at h16, h32, and h64. For a training control, fine-tune with `model.quantization: none` using the same seed and schedule, then score its weights with `--quantization w8a8` on the same protocol. The evaluator uses the checkpoint mode by default. `--check` replays that mode, and this mode appears in the report's runtime settings when fake quantization is active.

### Sampler-aligned noise training

Set `train.df_sampler_match_prob: 0.2` to expose roughly 20% of training clips to the reverse Euler sampler's noise pattern. Selected clips keep their input length, use `t=0` for history, and share one Euler-grid time across the prediction block. Only forecast frames contribute to the loss on those clips, with equal weighting across clips. The other clips use the standard Diffusion Forcing schedule. The option defaults to `0.0` and works with flow matching, velocity distillation, and CFG distillation.

The history length, prediction length, and Euler grid come from the benchmark configuration or its frozen protocol on resume. `sampler_aligned_clip_fraction` reports the fraction selected on rank 0. Compare `0.0` and `0.2` with the same model, data, seed, training budget, and evaluation protocol. [Noise scheduling](src/noise.py)

### Train with generated history

Resume from a checkpoint with a trained EMA. Set `train.generated_history_prob` to a fraction of all clips at or below `train.df_sampler_match_prob`. For an Euler-distilled student, the aligned fraction is already `1.0`. Merge these settings into a copy of the training YAML for a first ablation.

```yaml
train:
  df_sampler_match_prob: 0.3
  generated_history_prob: 0.15
benchmark:
  enabled: true
  rollout_horizon: 64
  counterfactual: true
```

The EMA uses the benchmark Euler grid and guidance settings to generate the last part of the clean context from an earlier observed prefix with the recorded actions. The generated frames enter the student at `t=0` without gradients. The future flow targets, teacher inputs, and validation flow loss retain their original inputs. `train.generated_history_frames` defaults to half the context rounded down and capped at the forecast length. It must leave at least one observed context frame. The EMA must be on the training device, which is supported by single-device training and DDP. [Roll-in implementation](src/history_training.py) · [Self Forcing](https://arxiv.org/abs/2506.08009)

Use the same starting checkpoint, sampler alignment, and optimizer budget in separate output directories. Set `generated_history_prob: 0.0` for the control. Resume preserves an existing development protocol's rollout length. To evaluate any pair of checkpoints at 64 frames, create the first report with `--split test --rollout-horizon 64`, then evaluate the other checkpoint with `--split test --protocol-from` that report. Compare `benchmark_rollout_generated_mse_h16`, `_h32`, and `_h64`, their recorded-history counterparts, and the held-out action metrics. `generated_history_clip_fraction` reports the observed fraction on rank 0. `step_time_ms` includes EMA sampling. For a cached dataset, use full held-out episodes and omit the synthetic counterfactual setting.

### Additional training settings

| Setting | Default | Behavior |
| --- | --- | --- |
| `train.temporal_delta_weight` | `0.0` | Add a Smooth L1 loss on adjacent clean-latent differences, using the clean estimate from the flow prediction. Both frames must be supervised. Try `0.05` or `0.1` with flow matching. |
| `data.sampler` | `uniform_clip` | `episode_balanced` samples an episode, then a clip within it, with replacement. Cached training clips need `episode_index` from preprocessing. Each synthetic clip represents its own episode. |
| `train.euler_step_sampling` | `uniform` | `stratified` balances selected clips over the existing Euler grid across the global effective batch. Enable sampler-aligned noise or Euler distillation. Logs include `euler_step_counts` and `euler_step_velocity_mse` in sampler order. |
| `train.counterfactual_pair_prob` | `0.0` | Fraction of training microbatches that add paired synthetic blob supervision. Both branches use the same observed history and initial noise with randomized opposite actions. The ordinary batch still contributes its flow loss. |
| `train.counterfactual_weight` | `0.1` | Weight of the paired velocity-difference loss. The paired forward also contributes a velocity loss against each branch's own synthetic target. |
| `train.self_rollout_blocks` | `2` | Set to `3` with `self_rollout_prob: 1.0` and `df_sampler_match_prob: 1.0` on a four-step student. Denoise two history blocks without gradients, then supervise the third block. |
| `train.qat_start_step` | `1` | Train with floating-point operands before this step, then use `model.quantization`. The model keeps the same parameter layout throughout. |
| `train.vsa_top_k_schedule` | Fixed model budget | Specify step and tile-budget pairs, beginning at step 1 and ending at `model.vsa_top_k`. A null budget selects all tiles. |
| `train.ema_half_life_clips` | Fixed-decay EMA | Set an EMA half-life in global training clips from successful optimizer updates. Count independent data replicas. The checkpoint stores the count pending the next EMA update. |

The paired action objective uses synthetic blob data on CPU, MPS, or CUDA and requires at least two forecast frames. It adds one forward with two branches for each selected microbatch. Use the held-out counterfactual metrics for direction, amplitude, and zero-action drift.

For a 16-frame four-step checkpoint, the following settings supervise frames 13–16 after generating the intervening eight frames from four observed frames. Use `--init-from` with a fresh output directory for a post-training comparison. A configured `train.rollout_context_frames` represents the total observed and generated history, which is 12 in this example.

```yaml
train:
  df_sampler_match_prob: 1.0
  self_rollout_prob: 1.0
  self_rollout_blocks: 3
benchmark:
  enabled: true
  context_frames: 4
  prediction_frames: 4
  sampling_steps: 4
  three_block_rollout: true
  rollout_horizon: 64
```

The three-block benchmark keeps the original frame positions and growing history through all three blocks. It reports per-frame and mean MSE for generated and recorded histories alongside the sliding rollout. The generated-history three-block score is the default selection metric when enabled. For checkpoints that used a different policy during training, use `--split test --three-block-rollout` to create a new three-block test protocol.

Set compression stage boundaries in one-based training steps, including skipped optimizer attempts. Benchmarks and validation run with the final quantization and VSA budget at every checkpoint. Training logs distinguish the active training settings from that evaluation target. For EMA half-life, keep `ema_half_life_clips` and `ema_update_every` consistent on resume. The trainer rejects half-lives whose per-clip contribution is below the smallest normal FP32 value.

```yaml
model:
  spatial_attention: vsa
  vsa_tile_size: 4
  vsa_top_k: 2
  quantization: w8a8
train:
  qat_start_step: 250
  vsa_top_k_schedule:
    - {step: 1, top_k: null}
    - {step: 250, top_k: 3}
    - {step: 500, top_k: 2}
  ema_half_life_clips: 1024
```

Use one setting at a time for the first ablations. Match the source weights, training token budget, and held-out protocol. Compare h16, h32, h64, and action gap for flow matching, together with time to the same development score.

### Rollout quality and reproducible training

| Setting | Default | Behavior |
| --- | --- | --- |
| `benchmark.selection_weights` and `benchmark.selection_metric` | Training model weights and automatic MSE | Set `selection_weights: ema` for single-device training and use a metric present in the validation protocol, such as `benchmark_rollout_generated_mse_h64` with a 64-frame rollout. `auto` retains the protocol's default metric. The checkpoint and report always record the resolved weights and metric. `--check` replays the recorded weights, and changing the selection policy starts a fresh best score. PushT uses model weights for older checkpoints with a result fingerprint and no explicit policy. Legacy checkpoints predating that fingerprint default to EMA when no policy is available. |
| `train.generated_history_prob_schedule` | Fixed `generated_history_prob` | Provide ordered `{step, probability}` points starting at step 1. Probabilities interpolate linearly and hold at the last value. The schedule replaces the fixed probability and must stay at or below the sampler-aligned fraction. Logs include the target probability and the fraction actually used. |
| `data.motion_sample_fraction` | `0.0` | With `data.sampler: episode_balanced`, this fraction of draws within each cached training episode comes from its highest-motion quarter by mean adjacent latent difference, including ties. Other draws use all of the episode's clips. Use cache entries with `episode_index`. |
| `train.temporal_delta_lags` | `[1]` | With positive `temporal_delta_weight`, average the motion loss across supervised frame pairs at the specified distances. Use `[1, 2, 3]` for a four-frame forecast and keep the same total loss weight for comparison. Each clip averages only its available distances and retains equal weight in the batch. |
| `distillation.on_policy_euler_prob` | `0.0` | During single-device Euler distillation with recorded history, a fraction of non-initial Euler samples follow the student's actual inference steps to their training timestep without gradients. The teacher starts its two fine steps from the state the student reached. Selected clips use the teacher target, and other clips retain the configured teacher and flow loss mixture. |
| `distillation.fake_updates_per_student_step` | `1` | In DMD, make extra fake score optimizer attempts on detached student rollouts from the current effective batch. Each extra attempt uses fresh score noise. Logs include the number of successful fake score updates. |
| `train.resume_mode` | `restart_stream` | Start with `exact` to save the data cursor, random streams, and original LR horizon. Resume an exact checkpoint on the same single-device CPU, CUDA, or MPS setup, with matching data, teacher weights, and configuration. You may change `output_dir` or `max_steps` while retaining the original LR decay horizon. |

The following example uses EMA for long-rollout checkpoint selection and ramps generated history with the same sampler-aligned noise schedule.

```yaml
train:
  df_sampler_match_prob: 0.3
  generated_history_prob_schedule:
    - {step: 1, probability: 0.0}
    - {step: 500, probability: 0.15}
  resume_mode: exact
benchmark:
  enabled: true
  rollout_horizon: 64
  selection_weights: ema
  selection_metric: benchmark_rollout_generated_mse_h64
```

Keep these settings and the cache fixed across an interrupted run and its restart. Bitwise comparison also depends on the execution hardware and kernels. For quality ablations, compare the history schedule with a fixed probability at the same average exposure. Compare motion sampling with uniform draws within episodes and use the per-case scores to inspect both low-motion and high-motion validation episodes. For DMD and on-policy Euler, also compare wall-clock time because additional score updates or student rollout steps increase training work.

### Distillation modes

| Mode | Student target | Sampling behavior |
| --- | --- | --- |
| `velocity` | Frozen teacher velocity under the same noisy input and action-dropout decision | Standard Euler sampling |
| `cfg` | FP32 combination of the teacher's action-conditioned and null-action velocities | One forward per step at the trained guidance scale |
| `euler` | Effective velocity from two fine Euler updates | Half the teacher's Euler steps |
| `dmd` | Score difference between a frozen data teacher and a learned score of the student's own rollouts | Keeps the warm-start student's four Euler steps |

Set `distillation.teacher_checkpoint` to a repository checkpoint to enable distillation. An empty path disables it. The trainer defaults to the teacher's `ema` weights, and `teacher_weights: model` selects its regular weights. Set a separate output directory for the student. The teacher must match the student's latent channels, spatial size, and action dimension and support at least as many frames. Each rank loads a full frozen teacher on its device. Resume student training with the student's config and the same teacher file. [Distillation implementation](src/distillation.py)

In velocity, CFG, and Euler modes, `distillation.weight` blends the teacher target with the original flow-matching objective. `0.0` skips the teacher, and `1.0` uses the teacher target alone. The default weight is `0.5` for velocity mode and `1.0` for CFG and Euler modes. In DMD, a positive `weight` scales only the student objective.

Teacher loading checks that the selected weights are finite floating-point tensors, the output projection is nonzero, and any recorded step is positive. New checkpoints record the EMA initialization source and successful update count. An EMA still at random initialization cannot serve as a teacher. Wait for a successful EMA update or use `teacher_weights: model` with a trained model.

Check `action_branch_counts.model` and `action_branch_counts.ema` before distilling a short run. Each records how many primary training clips used recorded actions (`conditional`) or the null action (`null`) in successful updates with a positive learning rate. The trainer counts each sequence-parallel group once. The EMA gets the model's counts only when it updates. A checkpoint with no examples for a required branch cannot teach that branch, even if the recipe specified a nonzero dropout probability.

The trainer records `sampler_evidence` separately for model and EMA weights. CFG and Euler distillation count a successful step only when the gradient norm is finite and positive and the current learning rate remains finite and positive in FP32. A zero-gradient batch can advance the scheduler and synchronize earlier updates into the EMA without adding branch coverage. A skipped step, ordinary fine-tuning or an EMA awaiting its first update cannot qualify a newly configured sampler. Resume the same distillation objective to complete the update before starting DMD or post-training.

EMA history generation, fresh evaluation and best selection check the actual branch counts for the requested guidance scale. When starting from scratch, delay EMA history with `train.generated_history_prob_schedule` until the required branches have reached the EMA. An EMA initialized from a finer Euler teacher also needs a student update. Early training benchmarks may still record a `diagnostic_reason`. These reports support `--check` and cannot become best. Until a score qualifies, `best_benchmark.json` contains `null`.

Fresh evaluation checks every tensor in the selected weights for finite FP32 values, including parameters unused at the requested guidance scale. Tracked samplers also need a nonzero output projection. A healthy model can be evaluated independently of a damaged EMA. Training with `--resume` or `--init-from` checks both weight sets when present.

Compatible warm starts and resumes retain recorded counts. A change to the learned Euler budget or baked guidance starts fresh counts. Legacy exports without counts use the available weight, objective and EMA checks. Further training records coverage from the first tracked update. These checks establish exposure to the required inputs. Use held-out rollout and action metrics to assess the quality of the teacher.

Velocity distillation requires a standard flow teacher trained on the branches sampled by the student. Euler uses the conditional prediction. For CFG, guided DMD, EMA history and evaluation, scale zero uses only the null-action branch, scale one uses only the conditional branch, and other scales require both. For models trained with `action_dropout: 1.0`, set `benchmark.guidance_mode: cfg` and `benchmark.guidance_scale: 0.0` for unconditional evaluation.

New velocity, CFG, and Euler checkpoints bind the teacher file's SHA-256, weight choice, guidance and step budget to the objective. Continuing the same mode with `--resume` rejects a replaced teacher even if the path is unchanged. With `restart_stream`, moving an identical teacher file is safe. Exact resume also checks the saved configuration. DMD retains its own teacher and optimizer state checks. Older checkpoints without a digest cannot establish which teacher bytes were used.

The trainer derives `post_training` from the weights loaded by `--init-from` or `--resume`. A fresh training YAML that sets this reserved field is rejected. The scaling script strips it when writing a new recipe. For self-rollout or DMD, supply a checkpoint that actually carries the four-step sampler.

When a legacy checkpoint contains conflicting sampler settings, active CFG or Euler distillation takes precedence over inherited metadata. Both load paths use this rule. Use `--check` to reproduce a historical report with its original settings.

### Distill velocity into a smaller model

Copy `configs/mps_local.yaml` to `configs/mps_velocity_distill.yaml`. Set `model.hidden_dim: 128`, `model.depth: 1`, and `train.output_dir: runs/mps_velocity_distill`. Replace the distillation block and train after the quickstart checkpoint exists.

```yaml
distillation:
  mode: velocity
  teacher_checkpoint: runs/mps_local/ckpt_000200.pt
  teacher_weights: ema
  weight: 0.5
```

```bash
python train.py --config configs/mps_velocity_distill.yaml
```

### Distill fixed-scale classifier-free guidance

Start from an ordinary checkpoint trained with `0 < model.action_dropout < 1`. The teacher's two forwards use the same latent and timestep inputs. Its null-action branch supplies `v_uncond`, and its recorded-action branch supplies `v_cond`. The student receives the recorded actions and regresses `v_uncond + guidance_scale * (v_cond - v_uncond)`. A scale of zero selects the null-action velocity, and one selects the recorded-action velocity.

New checkpoints store the effective action dropout used by the objective. CFG and Euler distillation both disable student action dropout. A student with baked guidance or a learned Euler step count cannot serve as a two-branch CFG teacher, even when a legacy recipe specifies a positive dropout.

Copy `configs/mps_local.yaml` to `configs/mps_cfg_distill.yaml`, set `train.output_dir: runs/mps_cfg_distill`, and replace the distillation block.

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

### Distill eight Euler steps into four

Use the single-forward CFG checkpoint as a teacher. An ordinary conditional checkpoint also works. Copy the teacher's config to `configs/mps_euler_distill.yaml`, set `train.output_dir: runs/mps_euler_distill`, and replace the distillation block.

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

Every Euler training clip uses the benchmark's clean history and prediction window. For an eight-step teacher, the trainer samples a coarse time from `1`, `3/4`, `1/2`, and `1/4`. Starting from the same noisy prediction block, the teacher takes two updates with `δ = 1/8`. The student learns `(z_start - z_end) / (2δ)` on forecast frames. Its checkpoint carries the four-step sampling budget and inherits the teacher's baked CFG scale when present.

Euler mode defaults to warm-starting the student weights from the teacher. Set `init_from_teacher: false` to initialize a differently sized student from scratch. An even `teacher_sampling_steps` divides the budget in half. Training benchmarks and offline evaluation use the learned step count by default. [Euler target](src/distillation.py)

### Compare two-block self-rollout training

Use a four-step Euler-distilled checkpoint with model and EMA weights and room for at least 12 frames. The comparison warm-starts all three arms from that file with fresh optimizers, a shared data seed and schedule, and the same flow-matching target on the second forecast block. The arms condition on eight recorded frames, four recorded frames followed by four EMA-generated frames, or four recorded frames followed by four current-student frames. The student denoises its first block without gradients, appends its clean keys and values, and supervises the next block with the history cache detached. [Self Forcing](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f4823f831af67a3ef15e41a85434422a-Abstract-Conference.html)

```bash
python scripts/compare_self_rollout.py \
  --checkpoint runs/mps_euler_distill/ckpt_000200.pt \
  --output-dir runs/self_rollout_comparison --steps 100
```

The script writes each arm's config, checkpoints, validation and test reports, and `summary.json` with the source SHA-256, paired two-block and sliding rollout errors, action metrics, and timing. `--config` can point to the same model with a different training cache or batch size. Use separate validation and test episodes long enough for the shared rollout protocol on cached data. The training roll-ins and evaluation both use four Euler steps. All arms measure the growing eight-frame history for the second-block forecast and the sliding history for long-horizon errors through h64.

The shared `src.sampling.rollout_latents` handles sliding windows. `rollout_cached_blocks` keeps absolute positions within a model window and appends clean chunks to the existing cache. The cache is bounded by `model.num_frames`. The CPU regression compares appended caches and forecasts with full causal recomputation and checks that second-block gradients stop at the cached history.

The comparison evaluates the final student weights in all three arms. It selects on generated-history two-block MSE even when the source recipe selected EMA weights or a longer rollout horizon. The summary records the independent loader seed, each student's weight digest and, for cached data, the training clip digest. A skipped optimizer step, changed training cache, mismatched model weights or a different evaluation runtime stops the comparison before the summary is written.

### Post-train a four-step student with DMD

Set `distillation.teacher_checkpoint` to a conventional flow-matching checkpoint trained on the same latent and action representation. Initialize the generator from a four-step Euler checkpoint with `--init-from`. The PushT preset uses four observed frames and two four-frame output blocks. Dense single-device CPU, CUDA, and MPS execution are supported. For a student with baked CFG, DMD scores the real distribution at the inherited guidance scale. [DMD](https://arxiv.org/abs/2311.18828) · [Self Forcing](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f4823f831af67a3ef15e41a85434422a-Abstract-Conference.html)

```bash
python train.py --config configs/dmd_pusht.yaml \
  --init-from runs/pusht_euler_distill/ckpt_002000.pt
```

The student runs the full four-step Euler sampler for each block and keeps parameter gradients through one randomly selected denoising call per block. Clean, detached history K/V carries the first block into the second. The frozen real score and the learned fake score see the same re-noised two-block rollout. Their normalized clean-prediction difference supplies the student update. The fake score learns a flow-matching target on detached student samples with its own AdamW optimizer.

Set `distillation.fake_score_lr` separately from `train.lr`. `distillation.t_min` and `t_max` bound the score noise interval and default to `0.02` and `0.98`. Training logs include `dmd_fake_score_loss`. Checkpoints save the fake score, optimizer, precision scaler, and teacher identity. Resume with the original DMD settings and `--resume`. Offline evaluation reads the student weights and keeps the four-step budget. [PushT configuration](configs/dmd_pusht.yaml)

New DMD runs with a benchmark use `benchmark.two_block_rollout: true` by default and select on the generated-history two-block score unless another metric is configured. Enable this setting explicitly when resuming an older run that saved a sliding-only protocol.

## Optional latent forecast benchmark

Set `benchmark.enabled: true` in a copy of the training YAML to run the fixed development benchmark at `benchmark.every` and the final training step. Every benchmark step also saves its model checkpoint and `ckpt_<step>.benchmark.json`. This can increase the number of saved checkpoints when the benchmark cadence is shorter than `train.save_every`.

The protocol fixes the held-out case IDs, initial noise seeds, action pairings, forecast window, and sampler settings. Each forecast holds the history clean and integrates the prediction block from Gaussian noise at `t=1` to `t=0`. The benchmark generates a second forecast with the same history and noise but another case's future actions. Both forecasts are scored against the recorded future. Set `benchmark.rollout_horizon` above `benchmark.prediction_frames` to evaluate multiple windows. One rollout refreshes context from recorded frames, and another feeds previous predictions back into the model. Both follow the recorded actions. `context_frames + prediction_frames` must fit inside `model.num_frames`, and the whole rollout can extend past that window.

Set `benchmark.two_block_rollout: true` or use `--split test --two-block-rollout` for a new offline test protocol to measure a growing prefix. The second forecast retains the full observed prefix and the first block at their original frame positions. The generated-history and recorded-history conditions share the same cases and noise. This policy requires `context_frames + 2 * prediction_frames` to fit inside `model.num_frames`. It can run alongside the sliding rollout.

Protocol versions 3 and 4 record a SHA-256 fingerprint of the selected latent and action prefixes and the settings used to generate synthetic trajectories. New three-block reports use version 4 so earlier evaluators reject the unsupported policy. Legacy version 3 reports still support exact replay, including early three-block runs. Evaluation and resume verify the referenced data when building the benchmark. A relocated cache works when its scored tensors match. For synthetic comparisons, use matching `model.num_frames`, latent shape, and action dimension. Keep the cache fixed throughout the run.

| Metric | Meaning |
| --- | --- |
| `benchmark_latent_mse` | First prediction block MSE with recorded actions |
| `benchmark_latent_mse_h{n}` | First-block MSE at a specific future frame |
| `benchmark_mismatched_action_mse` | First-block MSE after swapping only the future actions |
| `benchmark_action_gap` | Mismatched-action MSE minus recorded-action MSE. A positive value means the recorded actions helped predict the recorded future |
| `benchmark_rollout_generated_mse` | Mean latent MSE across the rollout using generated history |
| `benchmark_rollout_real_mse` | Mean latent MSE across the rollout using recorded history |
| `benchmark_two_block_generated_mse` | Mean latent MSE across two blocks with a growing generated history |
| `benchmark_two_block_real_mse` | Mean latent MSE across two blocks with a growing recorded history |
| `*_mse_h{n}` | Per-horizon error in each rollout condition |

The report also includes the number of evaluated cases and the number whose paired action sequences actually differed. A fixed benchmark requires at least two eligible clips or full episodes. For cached rollouts, each evaluated episode needs enough frames for the observed context and the longest enabled rollout. For synthetic rollouts, the dataset generates the longer trajectories automatically. [Benchmark implementation](src/benchmark.py)

### Score synthetic counterfactual actions

Set `benchmark.counterfactual: true` or pass `--counterfactual` to the offline evaluator when creating a report. Each synthetic case reuses its observed history and initial noise for positive, negative, and zero-action forecast branches. The simulator renders a separate target for each branch from the same state. The forecast block must contain at least two frames because the simulator renders the first frame before applying the branching action. The option is recorded in the protocol for replay and paired comparisons. An explicitly set option also updates the benchmark when resuming training.

| Field | Meaning |
| --- | --- |
| `benchmark_counterfactual_direction_accuracy` | Fraction of cases where the predicted paired displacement points in the correct direction |
| `benchmark_counterfactual_amplitude_mae` | Absolute error in the magnitude of the paired centroid displacement, in normalized scene coordinates |
| `benchmark_counterfactual_zero_action_drift` | Mean centroid distance from the first predicted frame under zero future actions |
| `benchmark_counterfactual_latent_mse` | Mean error against each branch's own latent targets after its first frame |

Counterfactual targets are available for the synthetic blob simulator. Cached PushT logs use the recorded-action and mismatched-action metrics. [Counterfactual scoring](src/counterfactual.py)

### Replay and select checkpoints

Use the checkpoint's original protocol and recorded weight source to verify its saved development report.

```bash
python scripts/eval_benchmark.py \
  --checkpoint runs/mps_benchmark/ckpt_000100.pt \
  --check \
  --output runs/mps_benchmark/replay_000100.json
```

Create this checkpoint by training a copy of the local config with `benchmark.enabled: true` and `train.output_dir: runs/mps_benchmark`. `--check` uses the validation split and the saved training report's forecast settings and model or EMA weights. Use `--data-dir` to locate a relocated cache, and match the distributed topology and precision for numerical replay. To use a version 1 or 2 checkpoint as a pairing reference, evaluate it without `--check` to write a report with a data fingerprint. Use `--split test --test-settings-from <validation-report>` to inherit forecast settings while selecting fresh test cases and noise.

New reports include `weights_sha256` over the selected model or EMA tensors, independent of the checkpoint path. The checkpoint stores `benchmark.result_sha256` over the original metrics and cases. Replay and best-checkpoint recovery share checks for these digests, the report schema, training runtime, quantization, protocol, weight source, selection eligibility and split evidence. Replay then compares the recomputed scores. Only recomputed floating-point scores use `--rtol` and `--atol`. For same-device verification, try `--check --rtol 0 --atol 0`. Legacy reports can still replay with the evidence they contain. Keep the original report beside each checkpoint so resume can verify an inherited best score.

`best_benchmark.json` points to the checkpoint with the lowest development MSE. The automatic policy uses the longest enabled growing-prefix score with generated history, then the generated-history sliding rollout score when available, and the first-block score for short forecasts. Explicitly changing the growing-prefix settings on resume starts a new evaluation protocol. Resuming a version 1 or 2 run attaches a fingerprint to its saved cases and starts checkpoint selection from the next evaluation. To score a selected checkpoint on independent cases, run the evaluator with `--split test` and the checkpoint path in `best_benchmark.json`. For real data this requires the held-out caches described above. Use `--weights ema` or `--weights model` to override the weight source for a fresh report.

New test reports use a distinct seed for case selection and forecast noise. Both `--split test` and `--test-settings-from` offset the validation seed by 2³¹ modulo 2⁶⁴. To reuse a previous test report's exact cases and noise, including reports from before this change, pass `--split test --protocol-from <test-report>`. The measured comparison below used the earlier seed convention.

### Compare sampling budgets

For a multi-window comparison, enable the benchmark and set `benchmark.rollout_horizon: 32` in the Euler student config before training. Evaluate the same EMA teacher weights at eight and four steps. First write the distilled student's held-out test report. Both teacher evaluations borrow its case IDs, noise seeds, forecast windows, and batch size through `--protocol-from`. Run all three on the same dataset and backend. Each checkpoint supplies its guidance mode and scale, while `--sampling-steps` sets the Euler budget for the comparison.

```bash
python scripts/eval_benchmark.py --checkpoint runs/mps_euler_distill/ckpt_000200.pt \
  --weights ema --split test --sampling-steps 4 --timing \
  --output runs/mps_euler_distill/euler4_distilled.json

python scripts/eval_benchmark.py --checkpoint runs/mps_cfg_distill/ckpt_000200.pt \
  --weights ema --split test --sampling-steps 8 --timing \
  --protocol-from runs/mps_euler_distill/euler4_distilled.json \
  --output runs/mps_cfg_distill/euler8.json

python scripts/eval_benchmark.py --checkpoint runs/mps_cfg_distill/ckpt_000200.pt \
  --weights ema --split test --sampling-steps 4 --timing \
  --protocol-from runs/mps_euler_distill/euler4_distilled.json \
  --output runs/mps_cfg_distill/euler4_direct.json
```

To evaluate a standard teacher with explicit two-forward CFG, use `--guidance-mode cfg --guidance-scale 3.0`. Both CFG-distilled and Euler-distilled checkpoints with inherited guidance use a single forward per Euler step. Timing warms up on the same cases and then synchronizes around each forecast batch. It measures the model and Euler updates, with data loading and scoring outside the timed interval. The report records timing separately so deterministic replay does not need to match elapsed time. [Evaluator](scripts/eval_benchmark.py)

### Compare dense history K/V caching

`--kv-cache` runs one temporal K/V prefill for the clean history, then predicts only the future tokens at each Euler step. Each sliding window prefills its own history, keeping the model's window-relative positions. Explicit two-forward CFG prefills the conditioned and null-action histories separately. The cache uses the checkpoint's existing weights and requires evaluation with dense attention on one device or under DDP.

```bash
python scripts/eval_benchmark.py --checkpoint runs/mps_euler_distill/ckpt_000200.pt \
  --weights ema --split test --sequence-parallel none --timing \
  --output runs/mps_euler_distill/dense_test.json

python scripts/eval_benchmark.py --checkpoint runs/mps_euler_distill/ckpt_000200.pt \
  --weights ema --split test --sequence-parallel none --timing --kv-cache \
  --protocol-from runs/mps_euler_distill/dense_test.json \
  --output runs/mps_euler_distill/cached_test.json
```

Compare the paired case scores with a tolerance appropriate for the chosen precision. Timing reports show `mean_prefill_batch_ms`, `mean_denoise_batch_ms`, and `mean_forecast_batch_ms`. With rollout enabled, `mean_generated_rollout_batch_ms` measures the generated-history path from its first forecast through its final frame, including history updates. `history_prefills` counts prefilled branches separately from the denoising calls. [Shared Euler sampler](src/sampling.py)

### Measured 8-to-4 comparison

One local MPS BF16 run used 12 held-out synthetic test trajectories, four history frames, four forecast frames per block, a 16-frame rollout, and an evaluation batch size of four. All three arms used EMA weights, CFG scale 3, and identical case IDs and noise seeds. Latency is the median of three runs of the mean synchronized latency per forecast batch.

| Sampling setup | Euler steps | Forecast batch latency | Rollout MSE | Frame 16 MSE | Action gap | Model forwards |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single-forward CFG teacher | 8 | 18.83 ms | 0.04132 | 0.04115 | 0.000302 | 192 |
| Same teacher with four steps | 4 | 10.62 ms | 0.04428 | 0.04505 | 0.000263 | 96 |
| Euler-distilled student | 4 | 10.40 ms | 0.04222 | 0.04260 | 0.000277 | 96 |

Rollout MSE averages all 16 forecast frames under generated history. Model forwards are totals across the timed benchmark. In this run, distillation reduced four-step rollout MSE by 4.7% and brought forecast batch latency 44.8% below the eight-step teacher. The student development report replayed with `--check --rtol 0 --atol 0`. These measurements cover the synthetic task on MPS BF16.

<details>
<summary>Settings for the measured run</summary>

Start from the local configuration. Use a 10-frame clip, 8 × 8 latents, width 64, two DiT blocks, four heads, 128 synthetic training clips, batch size four, and gradient accumulation of one. Keep `train.seed: 42` and use ten warmup steps with `train.val_batches: 2`. Enable the benchmark and set `benchmark.every` at or above the run length to evaluate it only at the final step. Set `benchmark.seed: 2026`, `benchmark.num_samples: 12`, `benchmark.batch_size: 4`, `benchmark.prediction_frames: 4`, and `benchmark.rollout_horizon: 16`. Keep `benchmark.context_frames: 4` and the eight-step teacher budget.

| Stage | Run length | Initialization | Objective and learning rate |
| --- | --- | --- | --- |
| Ordinary teacher | 160 steps | Fresh model | Flow matching, `3e-4`, sampler-alignment probability `0.2` |
| Single-forward CFG | Continue from step 160 to step 240 | `--resume` from the ordinary teacher | Pure CFG distillation from ordinary teacher EMA at scale 3, `3e-4`, alignment probability `0.2` |
| Euler student | 100 steps | Fresh optimizer and warm-start from step-240 CFG EMA | Pure 8-to-4 Euler target, `1e-4` |

Evaluate the CFG checkpoint at step 240 and the Euler checkpoint at step 100. Use the corresponding checkpoint paths in the three comparison commands.

</details>

## NVIDIA V100 and distributed training

With `torchrun`, workers join the world process group before opening the recipe or evaluation checkpoint. They agree on the requested topology before creating sequence-parallel groups. Training compares digests of the resolved recipe, frozen teacher identity, parent checkpoint, benchmark protocol and local cache evidence. Offline evaluation checks the selected weights, protocol and split evidence across ranks. Every rank scans its own cache, so node-local copies can have different paths but must contain the same data. A missing input or a cache conflict on one worker stops the group before the first forward. These checks add startup I/O.

Use a CUDA-enabled PyTorch build with V100 (`sm_70`) support. The cluster config expects `data/bridge_latents/` with four latent channels, a 32 × 32 grid, at least 32 frames per clip, and seven action values per frame. Prepare a cache for that schema or change the config to match your dataset. [V100 configuration](configs/v100_cluster.yaml)

```bash
# Single GPU
python train.py --config configs/v100_cluster.yaml

# Four GPUs on one node
torchrun --standalone --nnodes=1 --nproc_per_node=4 \
  train.py --config configs/v100_cluster.yaml

# Slurm launch template
mkdir -p logs
sbatch scripts/slurm_v100.sh
```

Multi-GPU training uses CUDA and NCCL. Set `train.dist_strategy` to `ddp` or `fsdp`. The V100 preset uses FP16, activation checkpointing, and FSDP under `torchrun`. Adjust the Slurm partition, GPU request, and environment for your cluster. The launcher starts one worker for each GPU visible to the training process. The sample presets target different workloads.

| Default | MPS local | V100 cluster |
| --- | ---: | ---: |
| Clip shape | `[4, 16, 16, 16]` | `[4, 32, 32, 32]` |
| Action dimension | 2 | 7 |
| DiT blocks / width / heads | 2 / 192 / 4 | 16 / 768 / 12 |
| Microbatch / accumulation | 4 / 2 | 8 / 2 |
| Training steps | 200 | 20,000 |
| Default data | Synthetic | Cached latents |

### Sequence-parallel temporal attention

Copy `configs/v100_cluster.yaml` to `configs/v100_sequence.yaml`, choose a fresh `train.output_dir`, and set these keys inside the existing `train` mapping.

```yaml
train:
  sequence_parallel: ulysses
  sequence_parallel_size: 2
```

Change `ulysses` to `ring` to use Ring Attention. The default `none` with size `1` uses dense SDPA. With four workers and group size `2`, there are two data-parallel replicas. The group size must divide the world size, and Ulysses also requires it to divide `model.num_heads`. The YAML scaling command preserves this divisibility. The effective batch size is `train.batch_size × train.grad_accum × (world_size / sequence_parallel_size)`.

```bash
torchrun --standalone --nproc-per-node=4 train.py --config configs/v100_sequence.yaml
```

Each group shards frame activations and computes spatial attention locally. Ring passes key/value blocks around the group and accumulates causal attention with online softmax. Ulysses exchanges time shards for head shards, runs causal SDPA, and exchanges the outputs back. Tail padding handles short or uneven forecast windows. The input latents, loss targets, and gathered predictions are replicated inside the sequence group. Frozen distillation teachers use dense attention. [Ring Attention](https://arxiv.org/abs/2310.01889) · [DeepSpeed Ulysses](https://arxiv.org/abs/2309.14509)

For a local correctness check, apply the same settings to a copy of the synthetic config and set `train.dist_strategy: ddp`. On hosts without CUDA, multi-process DDP uses CPU Gloo. The Ring implementation uses blocking peer exchanges and PyTorch block operations. Local tests cover numerical parity, while GPU throughput depends on the hardware and group size.

Benchmark reports record the backend and group size. Launch `scripts/eval_benchmark.py --check` with the saved backend and the same process count for numerical replay. For a single-device evaluation, pass `--sequence-parallel none` to use dense SDPA with the same model weights. Use `--sequence-parallel` and `--sequence-parallel-size` to compare backends on a shared benchmark protocol.

When launched with multiple workers, the evaluator uses DDP for a checkpoint trained with `dist_strategy: none`. On a CPU host it can also replay full FSDP checkpoints with DDP and Gloo. This lets you compare Ring and Ulysses without changing the saved training configuration. FSDP training still requires CUDA.

#### Triton Q/K/V packing for Ulysses

Set `train.ulysses_qkv_pack: triton` to use handwritten CUDA kernels for the local layout transforms before and after the Q/K/V exchange. The kernels also apply the inverse transforms to gradients. Use Linux, NVIDIA Ampere or newer GPUs (sm_80+), and a Triton build compatible with the installed PyTorch. The default `torch` works on V100 and CPU Gloo. [Triton compatibility](https://github.com/triton-lang/triton#compatibility)

```yaml
train:
  sequence_parallel: ulysses
  sequence_parallel_size: 2
  ulysses_qkv_pack: triton
```

The send buffer places each destination's Q/K/V head shard in one contiguous slice. The receive kernel reconstructs the full timeline in source-rank order. Both packing backends use one Q/K/V all-to-all and one output all-to-all per forward pass, with identical communication payloads. Causal SDPA computes attention in both cases. Checkpoints and benchmark reports record the selected packing backend. Replay with `--check` uses the saved setting.

```bash
checkpoint=runs/ulysses/ckpt_002000.pt
torchrun --standalone --nproc-per-node=4 scripts/eval_benchmark.py \
  --checkpoint "$checkpoint" --sequence-parallel ulysses --sequence-parallel-size 2 \
  --ulysses-qkv-pack torch --timing --output runs/ulysses/pack_torch.json
torchrun --standalone --nproc-per-node=4 scripts/eval_benchmark.py \
  --checkpoint "$checkpoint" --sequence-parallel ulysses --sequence-parallel-size 2 \
  --ulysses-qkv-pack triton --timing --protocol-from runs/ulysses/pack_torch.json \
  --output runs/ulysses/pack_triton.json
```

The evaluator warms up each backend before measuring forecast latency. For training throughput, compare warmed `step_time_ms` with the same checkpoint, batch, accumulation, and rank topology.

## Measure training throughput

Use a new output directory for each invocation. Add `--dry-run` to inspect the resolved jobs without creating files or starting workers.

```bash
# NVIDIA sm_80+ with PyTorch 2.13+ and Triton
python scripts/benchmark_training.py --config configs/cuda_compression.yaml \
  --output-dir runs/cuda_matrix --flex

# Local reference on MPS, CPU or CUDA
python scripts/benchmark_training.py --config configs/mps_local.yaml \
  --output-dir runs/local_matrix

# Single-host Cloud TPU with the prepared PushT cache
python scripts/benchmark_training.py --config configs/tpu_pusht.yaml \
  --output-dir runs/tpu_matrix --processes both --warmup-steps 10 --steps 20
```

Each job launches the regular trainer from scratch. The harness takes the model shape, data, seed, learning rate, weight decay, precision preference and context augmentation from the recipe. It uses plain flow matching, one EMA update per optimizer step and a fixed logging cadence. On a local device, it compares dense, dense W8A8, dense W4A16, sparse gather and sparse gather with W8A8 at the configured batch size. `--flex` adds two CUDA FlexAttention variants. QAT simulates quantization during training. These timings do not measure integer inference speed or generation quality.

The TPU jobs use dense BF16 and compare microbatch × accumulation of `4×2` and `8×1` at eight clips per replica. Choose `--processes 1`, `all` or `both`. With both and multiple visible devices, `scaling_efficiency` divides the all-device token rate by the matched single-device rate times the replica count. Use `configs/tpu_synthetic.yaml` for a data-free check.

The harness sets `data.loader_seed` from the training seed unless supplied explicitly. This keeps the sample order independent of model initialization. TPU timing jobs also use `data.epoch_clip_multiple: 8` so both microbatch layouts discard the same incomplete update at each epoch boundary. Each replica needs at least eight training clips.

The default window excludes 10 warmup steps and measures 20 synchronized updates, including data fetch and gradient checks. Validation and checkpoint writes occur after the timed window. `summary.json` reports median and p95 step time, total tokens and clips per elapsed training second, runtime metadata and CUDA peak allocated memory where available. `throughput_ratio` uses dense unquantized training or the matching TPU `4×2` job as the baseline. Missing steps, skipped optimizer updates, nonfinite training or validation metrics, and nonfinite model or EMA weights invalidate the comparison. For cached data, the harness records the manifest and split fingerprints for each job. A mismatch across variants or TPU replica counts stops the comparison before it writes the summary. Each job retains its resolved YAML, log and final checkpoint. [Timing harness](scripts/benchmark_training.py)

## Cloud TPU with PyTorch/XLA

Use one Linux x86-64 TPU VM with glibc 2.31 or newer, Python 3.11, and the PyTorch/XLA 2.9 runtime. Multi-device training requires one TPU device per process, as on TPU v4. Create a separate environment for the pinned Torch and XLA packages. [PyTorch/XLA 2.9 packages](https://pypi.org/project/torch-xla/2.9.0/)

```bash
python3.11 -m venv .venv-tpu
source .venv-tpu/bin/activate
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-tpu.txt
python -m pip check

python scripts/train_tpu.py --config configs/tpu_synthetic.yaml --processes 1
python scripts/eval_benchmark.py \
  --checkpoint runs/tpu_synthetic/ckpt_000020.pt --device xla --processes 1 --check
```

The synthetic run needs no external data and saves a checkpoint with a replayable benchmark report after 20 steps. For PushT, place the same verified latent cache as the [single-GPU baseline](#single-gpu-pusht-baseline) at `data/pusht_baseline/` and choose `all` to use all devices on the VM. Set a distinct `train.output_dir` for each run you intend to compare. [Synthetic preset](configs/tpu_synthetic.yaml) · [PushT preset](configs/tpu_pusht.yaml)

```bash
python scripts/pusht_baseline.py check --config configs/tpu_pusht.yaml
python scripts/train_tpu.py --config configs/tpu_pusht.yaml --processes all
```

The trainer uses BF16 autocast, dense attention, and XLA device prefetch. Each device receives its own data shard. Gradients are averaged after accumulation and before clipping. The effective batch size is `train.batch_size × train.grad_accum × TPU devices`. Use `train.device: xla`, `train.dist_strategy: xla`, `train.sequence_parallel: none`, and `train.generated_history_prob: 0`. This replica layout keeps a complete model on each device. First-use XLA compilation and finite-gradient checks contribute to step time. Use warmed-up steps for throughput comparisons. [XLA execution and data loading](https://github.com/pytorch/xla/blob/v2.9.0/docs/source/learn/xla-advanced.md)

Rank zero writes the checkpoint using regular CPU tensors. Resume with `scripts/train_tpu.py --resume <checkpoint>` and the original run's config and process count. Use `scripts/eval_benchmark.py --device xla --check` with the same `--processes` setting to replay training metrics.

### Compare TPU training throughput

Compare microbatch sizes on the same TPU VM and with the same device count. Both presets process eight clips per device per update and drop the same incomplete final update each epoch. They preserve the original validation batch size and benchmark protocol. The profile starts after the warmup and runs for the specified number of training steps. Training then continues to `train.max_steps`.

```bash
python scripts/train_tpu.py --config configs/tpu_pusht.yaml --processes 1 \
  --microbatch 4x2 --gradient-check host --profile-warmup-steps 10 --profile-steps 20
python scripts/train_tpu.py --config configs/tpu_pusht.yaml --processes 1 \
  --microbatch 8x1 --gradient-check host --profile-warmup-steps 10 --profile-steps 20
python scripts/train_tpu.py --config configs/tpu_pusht.yaml --processes 1 \
  --microbatch 8x1 --gradient-check device --profile-warmup-steps 10 --profile-steps 20 \
  --output-dir runs/tpu_pusht_8x1_device
```

`xla_profile.json` records rank-zero timings and XLA metric deltas for the measured window. Check `successful_updates` and `skipped_updates` first. The profiler counts only successful updates in `effective_tokens_per_sec`. Any skip sets `valid_for_comparison` to false and `training_tokens_per_sec` to null. `window_wall_ms` and the compilation and transfer counters also include validation or saves that fall within the window.

`grad_norm_read_ms` measures the host scalar read used by the standard gradient guard. Device checking is opt-in and keeps the finite-gradient decision on-device. A skipped step preserves model weights, AdamW moments and step, the learning-rate schedule, and EMA. Compare TPU performance against the host guard on the same hardware. [XLA performance counters](https://github.com/pytorch/xla/blob/v2.9.0/docs/source/learn/troubleshoot.md)

For a separate scaling run, repeat the comparison with `--processes all` and a fresh `--output-dir`. The global batch rises with the device count. When resuming, repeat the microbatch and gradient-check flags used for the run.

## Checkpoints, validation, and logs

`ckpt_<step>.pt` contains model and EMA weights, optimizer and scheduler states, scaling state, the current step, and configuration. Benchmark-enabled checkpoints also store the frozen protocol and best-checkpoint state. Resume uses the supplied YAML and restores training state from the checkpoint. Use compatible model and optimizer settings and a `train.max_steps` above the saved step. The data iterator and random streams restart on resume. [Checkpoint loader](src/checkpoint.py)

AdamW state is matched by model parameter name when resuming across single-device, DDP, and FSDP runs. Legacy numbered checkpoints use the original single parameter group's model order. The destination optimizer supplies backend-specific execution flags. The saved EMA update interval carries over when the YAML omits it. Exact resume still requires the original topology.

Keep `training_run.json` with new runs. It records the initial runtime and the ID embedded in the checkpoints. In-place resume checks that ID before changing logs or archiving later weights. Legacy directories with neither ID retain their previous behavior. Resume into a fresh directory to create a separate run from a copied checkpoint. New benchmark checkpoints record the execution backend, precision, parallel layout and a unique ID for each best score. A runtime change or a mismatched best checkpoint starts a fresh comparison.

For `train.resume_mode: exact`, versions 2 and 3 check the numerical environment, including default dtype, matrix multiplication precision, thread count, determinism settings, NumPy version and device details. The trainer fingerprints the first and last generated samples in each synthetic split and hashes cached training and validation inputs. Preserve the EMA weights, update history, branch counts, any sample-based decay clock and the FP16 scaler state. Version 3 also requires the saved sampler evidence and verifies a fingerprint of optimizer parameter groups, initialized AdamW entries, moment shapes and dtypes, step counters and scheduler state before restoring. The check includes the DMD fake-score optimizer when present. It does not hash the values of every moment tensor. Versions 1 and 2 receive compatibility checks for required optimizer and scheduler fields and upgrade on the next save. Keep the original training environment when continuing an older experiment.

Use a fresh output directory for a new run, a warm start, or a resume from another directory. The trainer checks for existing checkpoints, reports, logs, and rollback archives. Resuming from an earlier checkpoint in its own output directory truncates metric records after the restored step. Later checkpoints and their reports move into `archived_checkpoints/` so the top-level `ckpt_*.pt` glob selects the active branch. To resume from an archived PushT checkpoint, pass its explicit path and choose a fresh output directory. The launcher verifies the original run's cache fingerprint.

When a new run inherits a comparable validation best, it copies the checkpoint and any available report into `inherited_best/<sha256>/` and records the digest in `best_benchmark.json`. Allow space for one extra checkpoint. Rolling back the source directory can then reuse the original filename without changing the new run's best weights.

```bash
python train.py --config configs/mps_local.yaml \
  --resume runs/mps_local/ckpt_000100.pt
```

Validation measures flow-matching MSE with fixed noise and sample-weighted reduction. Distributed validation excludes sampler padding from metric totals. Single-device and DDP paths also evaluate EMA weights. FSDP stores EMA on rank 0's CPU and records validation for the trainable model.

Rank 0 appends `metrics.jsonl` at the configured intervals. Training loss reflects the active objective. `data_tokens_per_sec` measures latent patch tokens from the base training clips per second, and `tokens_per_sec` is its legacy name. `student_training_forward_tokens` and `student_training_forward_tokens_per_sec` count logical input tokens in gradient-carrying student forwards, including both branches of counterfactual pairs. For cached training, this counts the forecast input. For DMD, this counts the two differentiable denoising calls. `peak_mem_mb` reports peak allocated CUDA tensor memory, and `current_mem_mb` reports sampled MPS tensor memory. The values in both memory fields are MiB.

```bash
python -m pip install matplotlib
python scripts/plot_metrics.py --runs "Apple Silicon=runs/mps_local" --output_dir runs/plots
```

The plotter writes `convergence_and_vspeed.png` and `summary.md`. It summarizes MPS memory as the largest logged sample. Legacy FSDP reports can contain a copy of ordinary validation loss under `val_ema_loss`, and legacy MPS logs can contain sampled memory under `peak_mem_mb`. [Plotter](scripts/plot_metrics.py)

## Causal research prototypes

Six opt-in research workflows cover causal cache calibration and eviction, orthogonal flow guidance, twin latent editing, paired physics scoring, judge calibration, and hidden-state integration. Each workflow has a small reproducible fixture and a CLI for model or tracker inputs. [Research commands and input formats](docs/causal_research.md)

## Agent engineering benchmarks with Harbor

Run isolated coding tasks with Harbor using a separate Python 3.12 or newer environment and Docker with Compose. The launcher accepts a local task or dataset directory with `--path` and a Harbor registry dataset with `--dataset`. The bundled task adapts this repository's benchmark report writer into a CPU-only repair exercise with a deterministic verifier. [Harbor 0.28.0](https://pypi.org/project/harbor/0.28.0/) · [Task format](https://github.com/harbor-framework/docs/blob/main/guides/creating-tasks.mdx)

```bash
uv tool install --python 3.12 harbor==0.28.0

# Validate the job, then run the reference solution and untouched starter.
python scripts/run_harbor.py --dry-run
python scripts/run_harbor.py --agent oracle --job-name report-oracle
python scripts/run_harbor.py --agent nop --job-name report-nop
```

The expected rewards are `1.0` for `oracle` and `0.0` for `nop`. To evaluate Codex or Claude Code, configure the corresponding provider credentials and set `CODEX_MODEL` or `CLAUDE_MODEL` to a model identifier available to your account. The registry command below selects Terminal-Bench 2.0.

```bash
python scripts/run_harbor.py --agent codex --model "$CODEX_MODEL" --job-name report-codex
python scripts/run_harbor.py --agent claude-code --model "$CLAUDE_MODEL" --job-name report-claude
python scripts/run_harbor.py --dataset terminal-bench@2.0 \
  --agent codex --model "$CODEX_MODEL" --n-concurrent 2
```

Harbor writes job and trial `result.json` files, verifier output, and agent logs under `runs/harbor/` by default. Codex and Claude Code can also write an ATIF trajectory at `agent/trajectory.json` inside the trial directory. Inspect the runs with `harbor view runs/harbor`. The bundled task transfers the candidate's report writer into a separate verifier container. A restricted worker runs the candidate, and the verifier checks files and publishes the reward outside the worker process. [Harbor trajectory format](https://github.com/harbor-framework/harbor/blob/v0.28.0/docs-mintlify/agents/atif.mdx) · [Separate verification](https://github.com/harbor-framework/harbor/blob/v0.28.0/docs-mintlify/tasks/separate-verifier.mdx)

To add an engineering task, put `instruction.md`, `task.toml`, `environment/`, `tests/test.sh`, and `solution/solve.sh` in its own directory under `agent_bench/tasks/`. Put the starter workspace in the image build context and keep the verifier and reference solution in their separate Harbor directories. Use a single-task `--path` to validate the reference and untouched starter before running an agent. [Bundled task](agent_bench/tasks/atomic-benchmark-report)

## Tests and continuous integration

[GitHub Actions](https://github.com/rookiechaos/video-dit-train/actions/workflows/ci.yml) runs the CPU test suite for pushes to `main`, pull requests, and manual runs. Each job checks Python sources and the Slurm script, verifies Gloo and loopback access, then runs the suite on Python 3.11 or 3.12. The tests use synthetic data and temporary caches. No PushT download or pretrained checkpoint is required.

Run the same checks from the repository root in a Linux environment with a CPU build of PyTorch.

```bash
python -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt ruff==0.15.18 "scikit-learn>=1.3"
python -m pip check
ruff check --select F,E9 train.py src scripts tests
python -m compileall -q train.py src scripts tests
bash -n scripts/slurm_v100.sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 GLOO_SOCKET_IFNAME=lo python -m unittest discover -s tests -v
```

On macOS use `lo0` for loopback and install PyTorch as described in the quickstart. The distributed tests use two local workers to reject mismatched teacher and cache inputs, compare AdamW and EMA across checkpoint conversions and to replay dense, Ring, and Ulysses forecasts. Other tests cover PushT recovery, teacher identity, exact resume, paired physics, Chronos, DoFlow, TwinFlow and grouped judge evaluation. CUDA-only tests exercise FlexAttention gradients and BF16 optimizer updates with W8A8 and W4A16. Hardware throughput requires a separate [timing run](#measure-training-throughput).

## Repository layout

| Path | Role |
| --- | --- |
| `train.py` | CLI, runtime lifecycle, gradient accumulation and student updates |
| `src/training_setup.py`, `src/training_loss.py` | Model and EMA initialization, learning rate schedule, training losses and validation |
| `src/training_benchmark.py`, `src/pusht_provenance.py` | Training protocols, best checkpoint selection, split and cache checks |
| `src/dmd_training.py`, `src/dmd.py` | DMD score optimization, rollout supervision and score checkpoint state |
| `configs/` | Local MPS, CUDA, and TPU presets |
| `src/model.py` | Causal DiT, time embedding, and action conditioning |
| `src/ring_attention.py`, `src/ulysses_attention.py`, `src/sequence_parallel.py` | Causal sequence-parallel attention and output gathering |
| `src/scaling.py`, `scripts/scale_model.py` | Exact parameter counting and scaled training YAML generation |
| `src/distillation.py`, `src/guidance.py`, `src/noise.py` | Distillation targets, CFG velocity, and shared Euler noise schedule |
| `src/data.py`, `scripts/preprocess.py` | Synthetic data, latent-cache loading, and episode encoding |
| `src/benchmark.py`, `src/benchmark_results.py`, `scripts/eval_benchmark.py` | Replayable evaluation, rollout, timing, and reports |
| `src/counterfactual.py`, `src/history_training.py`, `src/sampling.py` | Synthetic action branches, EMA history augmentation, and shared Euler forecasting |
| `src/runtime.py`, `src/checkpoint.py`, `src/ema.py`, `src/logger.py` | Runtime, training state, EMA, and metrics |
| `scripts/train_tpu.py`, `requirements-tpu.txt` | PyTorch/XLA launcher and pinned TPU dependencies |
| `scripts/run_harbor.py`, `agent_bench/tasks/` | Harbor launcher and isolated engineering tasks |
| `scripts/slurm_v100.sh`, `scripts/plot_metrics.py` | Cluster launch template and metric summaries |

## References

- [Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748)
- [Diffusion Forcing](https://arxiv.org/abs/2407.01392)
- [Flow Straight and Fast](https://arxiv.org/abs/2209.03003)
- [On Distillation of Guided Diffusion Models](https://arxiv.org/abs/2210.03142)
- [Progressive Distillation for Fast Sampling of Diffusion Models](https://arxiv.org/abs/2202.00512)
