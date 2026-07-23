# SLIM

**SLIM: Self-supervised Latent Interaction Model** is a compact,
language-conditioned policy for robot manipulation. It learns action-grounded
predictive representations before optimizing a flow-matching control policy.

SLIM uses a DINOv2 image encoder, T5 language embeddings, and the
**SLIM Transformer**, a two-stream architecture for observation and action
tokens.

## Method

Training has two explicit stages:

1. **Action-Grounded Masked Trajectory Prediction** learns inverse dynamics
   (IDM) and future dynamics (FDM) from current/future observations and action
   chunks.
2. **Flow-Matching Policy Training** learns the control policy from current
   observations, language, proprioception, and demonstrations.

The canonical LIBERO recipe uses all+90 for Stage 1 with IDM:FDM = 0.5:1,
H8 for 3 epochs, followed by policy-only Stage 2 on LIBERO all for 40 epochs.

## Installation

```bash
git clone git@github.com:kzz1031/SLIM.git
cd SLIM
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Set all machine-specific paths through environment variables:

```bash
export LIBERO_DATA_ROOT=/path/to/lerobot/libero
export DINOV2_MODEL_DIR=/path/to/dinov2-vitb14
export T5_MODEL_DIR=/path/to/t5-small
export SLIM_CACHE_DIR=/path/to/cache
export SLIM_LANGUAGE_CACHE=/path/to/language_embeddings  # optional
```

Expected datasets under `LIBERO_DATA_ROOT`:

```text
libero_object_no_noops_1.0.0_lerobot
libero_goal_no_noops_1.0.0_lerobot
libero_spatial_no_noops_1.0.0_lerobot
libero_10_no_noops_1.0.0_lerobot
libero_90_no_noops_lerobot
```

See [docs/environments.md](docs/environments.md) for exact training,
LIBERO, and LIBERO-Plus environments.

## Training

Stage 1:

```bash
torchrun --standalone --nproc-per-node=8 \
  -m slim.training.stage1 \
  --config configs/libero/stage1_idm05_fdm1_h8.yaml
```

Stage 2:

```bash
torchrun --standalone --nproc-per-node=8 \
  -m slim.training.stage2 \
  --config configs/libero/stage2_policy_h8_40ep.yaml \
  --init-checkpoint checkpoints/stage1/<run>/checkpoints/epoch_3_pytorch_model.pt
```

`--init-checkpoint` loads model weights only. To continue an interrupted run
with optimizer, scheduler, RNG, and data position intact:

```bash
python -m slim.training.stage2 \
  --config configs/libero/stage2_policy_h8_40ep.yaml \
  --resume-state checkpoints/stage2/<run>/states/step_00005000
```

Use `--auto-resume` to select the latest state under the configured run
directory. Set `--run.timestamp=false --run.name=<existing-run>` when using
automatic resume. Configuration values can be overridden with dotted CLI
arguments, for example `--training.max_epochs=5`.

## Serving

```bash
python -m slim.serving.server \
  --checkpoint /path/to/epoch_40_pytorch_model.pt \
  --port 10093 \
  --bf16
```

The WebSocket API accepts a batch under `examples` and returns normalized
action chunks.

## Evaluation

Install the two environments described in
[docs/environments.md](docs/environments.md). For one standard suite:

```bash
python -m slim.evaluation.libero.evaluate \
  --checkpoint /path/to/epoch_40_pytorch_model.pt \
  --task_suite_name libero_10 \
  --num_trials_per_task 50 \
  --action_chunk_size 8
```

For LIBERO-Plus:

```bash
python -m slim.evaluation.libero_plus.evaluate \
  --checkpoint /path/to/epoch_40_pytorch_model.pt \
  --task_suite_name all \
  --resume 1 \
  --save_video 0
```

The reported standard LIBERO protocol does not send proprioception. The
reported LIBERO-Plus protocol sends the legacy 7D state; pass
`--no-send-state` to disable it for an explicit ablation.

For the complete 8-GPU protocol, `scripts/evaluate_all_8gpu.sh` waits for a
stable checkpoint and eight idle GPUs, then runs LIBERO followed by
LIBERO-Plus. It writes episode markers and an aggregate `summary.txt`.

## Reproducibility

`scripts/validate_parity.py` compares the independent package against a source
checkout for dataset samples, model keys, latent tensors, losses, and action
predictions. The tolerances are `1e-6` for FP32 and `1e-3` for BF16.

The source revision, dirty runtime hashes, environment versions, and asset
hashes are recorded in `reproducibility/source_manifest.json`. Existing
research checkpoints are supported through `slim.compat.legacy`; experimental
auxiliary-head checkpoints are rejected by strict loading.

## License

MIT. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
