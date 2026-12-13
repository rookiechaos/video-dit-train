# Causal video research prototypes

The six experiments use the repository's action-conditioned CausalVideoDiT, analytic paired trajectories, or externally scored inputs. The training and PushT entry points keep their existing defaults. Use the fixture generator for a small CPU check.

```bash
python scripts/causal_fixtures.py --output-dir runs/causal_fixtures
```

The fixture checkpoint has seeded random weights and nonzero output projections. Only the research loader accepts a step-zero checkpoint marked `research_fixture: causal-v1`. Regenerate older fixtures with the command above. For model-quality experiments, substitute a trained checkpoint and real evaluation inputs. The loader checks the selected model or EMA weights and their recorded branch coverage. CFG experiments need a standard checkpoint with a trained null-action branch, such as a flow-matching baseline with action dropout.

## 1. CausalCache

Calibrate exact head patches on the conditional and null-action branches, then fit a motion projection from randomized velocity-difference Jacobian probes. The report includes exact motion and appearance effects and Spearman correlation on held-out frame patches. Calibration and forecast bind to the same checkpoint bytes and weight family.

```bash
python scripts/causal_cache.py calibrate \
  --checkpoint runs/causal_fixtures/checkpoint.pt --input runs/causal_fixtures/forecast.pt \
  --probes 2 --validation-samples 2 --output runs/causal_calibration.pt

python scripts/causal_cache.py forecast \
  --checkpoint runs/causal_fixtures/checkpoint.pt --input runs/causal_fixtures/forecast.pt \
  --calibration runs/causal_calibration.pt --steps 4 --block-size 2 --budget 3 \
  --anchor-fraction 0.5 --appearance-refresh 4 \
  --output runs/causal_cache.pt
```

The input contains `context [B,C,H_t,H,W]`, `actions [B,H_t+F,A]`, and `noise [B,C,F,H,W]`. An optional `target` tensor matches the shape of `noise`. Forecasting compares full history, recent-window retention, and score-based retention using matched inputs. Kept K/V entries preserve their original frame positions and retain the scores computed when ingested.

Enabling anchor sparsity or a refresh interval above one adds a fourth variant. The first Euler step in each block is dense. Subsequent steps refresh appearance heads at the configured interval and recompute motion heads on exactly `ceil(block_frames * anchor_fraction)` frames per sample, using the actual length of the final block. The `prefix_mean` policy scans scores from the preceding step's CFG K/V differences in time order. It selects a frame when its score exceeds the mean of retained history and earlier frames in the block, until the budget is spent. If the remaining budget equals the number of remaining frames, it selects them all. With the block length fixed, later actions and noise cannot change earlier refresh decisions.

Reports include the anchor policy, retained frame IDs, warm median wall time, denoising and prefill calls, exact temporal attention slots, reused temporal queries, and MSE against the full-history forecast. The current positional table bounds each experiment to the configured frame capacity.

## 2. Do-Flow

Add `confounder_actions` and `joint_actions` of shape `[K,B,H_t+F,A]` and `prior_weights [K]` to the forecast input. Each joint action sequence specifies the intervention together with one confounder. The sampler batches the conditional variants and removes their orthogonalized nuisance subspace from the early guidance direction. Optional `log_likelihoods [steps,B,K]` provide state-specific likelihoods for the mixture. The default high-noise path uses priors.

```bash
python scripts/do_flow.py \
  --checkpoint runs/causal_fixtures/checkpoint.pt --input runs/causal_fixtures/forecast.pt \
  --steps 8 --intervention-min-time 0.75 --max-extra-eval-fraction 0.25 \
  --output runs/do_flow.pt
```

The output contains `prediction` and a report of applied steps, mixture weights, subspace ranks, forward calls, and branch-equivalent cost. The cost limit counts evaluated branches. It also limits the number of high-noise steps when there are many confounders. Use a budget of `0` for matched standard CFG. The action-conditioned interface takes explicit confounder branches. Text enumeration and external likelihood estimation can supply inputs through an adapter. [Rectified Flow](https://arxiv.org/abs/2209.03003)

## 3. TwinFlow

Pass `latent [B,C,T,H,W]`, `factual_actions [B,T,A]`, `counterfactual_actions [B,T,A]`, and a Boolean `target_mask [T,H,W]` or `[B,T,H,W]`. Set `--context-frames` to keep an observed prefix fixed. The two branches share that prefix's actions.

```bash
python scripts/twinflow.py \
  --checkpoint runs/causal_fixtures/checkpoint.pt --input runs/causal_fixtures/edit.pt \
  --context-frames 4 --inversion-steps 6 --denoise-steps 6 --output runs/twinflow.pt
```

Heun inversion supplies the shared latent starting point. Central-difference probes test velocity responses in strictly later frames and select editable descendant patches above `--response-threshold`. Coupled reverse integration preserves the factual path outside target and descendant patches. Factual K/V injection in the protected regions is enabled by default and can be ablated with `--no-kv-injection`. The output includes masks, responses, reconstruction and preservation errors, and forward counts. The descendant mask measures response in the current model and window. [Rectified flow inversion and editing](https://proceedings.mlr.press/v267/wang25ce.html)

## 4. CF-WorldBench

Generate reproducible analytic trajectories with a single treatment change, a fixed seed per pair, and independent distractor tracks. The six scenario families cover gravity, friction, support, buoyancy, shadow projection, and collision. The score combines treatment-effect direction and magnitude with distractor and background DTW invariance.

```bash
python scripts/paired_physics.py generate --suite cf-world --output runs/cf_world_cases.json
python scripts/paired_physics.py baseline --manifest runs/cf_world_cases.json --method oracle --output runs/cf_world_tracks.json
python scripts/paired_physics.py score --manifest runs/cf_world_cases.json --predictions runs/cf_world_tracks.json --output runs/cf_world_scores.json
```

External track exports use the baseline prediction JSON layout. Keep `schema_version: 1`, `suite: cf-world`, each case ID and seed, and `branches.factual` and `branches.counterfactual`. Each branch provides `target` and `distractor` tracks as `[frames, features]`. Include `background` when specified in the manifest. Target tracks must align with the truth's time grid. Nuisance tracks may have different lengths. [Dynamic time warping](https://doi.org/10.1109/TASSP.1978.1163055)

The baseline command records the SHA-256 of the original manifest bytes in `manifest_sha256`. Both paired-physics suites verify this field before CLI scoring. Preserve the exact manifest file alongside predictions. External predictions without this field still use case IDs and seeds for matching.

## 5. DeconfoundJudge

Install scikit-learn in the experiment environment. Feed one JSON object per score with `model`, `score`, and a dictionary of numeric `features`. Use the same feature names in every row. `group_id` keeps repeated prompts in the same cross-fitting fold. For style stress tests, set `variant` and provide one score for each matching model and group in each variant.

```bash
python -m pip install "scikit-learn>=1.3"
python scripts/deconfound_judge.py --scores runs/causal_fixtures/scores.jsonl \
  --style-baseline original --human-scores runs/causal_fixtures/human_scores.json --output runs/judge.json
```

The pipeline estimates model propensities and outcomes out of fold. The report includes raw means, clipped AIPW means, generalized-overlap estimates, effective sample sizes, and clipping rates. Paired style tests standardize AIPW scores to the baseline covariate distribution using an estimated reference density ratio. They report paired absolute score shifts and ranking flips. Overlap estimates target the overlap population of each variant. Optional human scores enable Kendall tau-b comparisons. `frame_style_features()` supplies simple RGB style features and the command also accepts features from external extractors.

Interpret the adjusted scores as style-standardized comparisons under the supplied covariates and overlap assumptions. Transport to the baseline covariates requires a correct outcome model or both correct propensity and reference density models before clipping. Changing the feature set or target population can change the estimand. Style features can be downstream of model identity and clipping introduces a bias–variance tradeoff. [Cross-fitting and orthogonal scores](https://arxiv.org/abs/1608.00060) · [Generalized overlap weighting](https://arxiv.org/abs/1808.05339)

## 6. ChronosCausal

The analytic cases vary occlusion duration within a shared initial state and intervention group. Accumulation, tunnel transit, delayed response, and dissipation test increasing, decreasing, and delayed changes. The evaluator reports amnesia and freeze with eligible denominators, return-state and treatment-effect errors, conditional integration accuracy, and camera-plus-integration joint success.

```bash
python scripts/paired_physics.py generate --suite chronos --lags 4 8 16 --output runs/chronos_cases.json
python scripts/paired_physics.py baseline --manifest runs/chronos_cases.json --method static --output runs/chronos_states.json
python scripts/paired_physics.py score --manifest runs/chronos_cases.json --predictions runs/chronos_states.json --output runs/chronos_scores.json
```

External predictions retain the case IDs and seeds. Each branch reports `return_state`, `occluded`, and `returned`. A camera failure may carry a null return state. The flags can come from an external camera tracker or SLAM. Report both the conditional metric and the joint metric when comparing systems with different camera success rates.

All lags within one `group_id` must share the same scenario, seed, treatment, and departure states. A change of exactly `--epsilon` counts as a trend. A failed camera return excludes both adjacent lag comparisons from conditional accuracy and counts as a failure for joint success.
