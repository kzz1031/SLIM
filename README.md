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

### LIBERO training data

The reported recipe uses the no-op-filtered **LeRobot v2.1** conversions from
the [IPEC-COMMUNITY LIBERO collection](https://huggingface.co/collections/IPEC-COMMUNITY/libero-benchmark-dataset).
It does not use the original LIBERO HDF5 files or a LeRobot v3 conversion.
Download these five repositories:

| Suite | Hugging Face repository | Episodes | Frames |
| --- | --- | ---: | ---: |
| LIBERO-Object | [`IPEC-COMMUNITY/libero_object_no_noops_1.0.0_lerobot`](https://huggingface.co/datasets/IPEC-COMMUNITY/libero_object_no_noops_1.0.0_lerobot) | 454 | 66,984 |
| LIBERO-Goal | [`IPEC-COMMUNITY/libero_goal_no_noops_1.0.0_lerobot`](https://huggingface.co/datasets/IPEC-COMMUNITY/libero_goal_no_noops_1.0.0_lerobot) | 428 | 52,042 |
| LIBERO-Spatial | [`IPEC-COMMUNITY/libero_spatial_no_noops_1.0.0_lerobot`](https://huggingface.co/datasets/IPEC-COMMUNITY/libero_spatial_no_noops_1.0.0_lerobot) | 432 | 52,970 |
| LIBERO-10 | [`IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot`](https://huggingface.co/datasets/IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot) | 379 | 101,469 |
| LIBERO-90 | [`IPEC-COMMUNITY/libero_90_no_noops_lerobot`](https://huggingface.co/datasets/IPEC-COMMUNITY/libero_90_no_noops_lerobot) | 3,921 | 569,249 |

With `huggingface_hub` installed, the following downloads each repository into
the directory name expected by the configs:

```bash
mkdir -p "$LIBERO_DATA_ROOT"
for repo in \
  IPEC-COMMUNITY/libero_object_no_noops_1.0.0_lerobot \
  IPEC-COMMUNITY/libero_goal_no_noops_1.0.0_lerobot \
  IPEC-COMMUNITY/libero_spatial_no_noops_1.0.0_lerobot \
  IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot \
  IPEC-COMMUNITY/libero_90_no_noops_lerobot
do
  hf download "$repo" \
    --repo-type dataset \
    --local-dir "$LIBERO_DATA_ROOT/${repo#*/}"
done
```

Each dataset must report `codebase_version: v2.1` and `fps: 20` in
`meta/info.json`. The camera keys are `observation.images.image` and
`observation.images.wrist_image`; both contain 256x256 AV1 video. Actions are
7D and the stored `observation.state` is 8D. The canonical config consumes the
first seven state values (`xyz + rotation3 + one gripper value`). The model
resizes images to 224x224 during loading.

Stage 1 uses `libero_all_90`, which combines all five datasets. Stage 2 uses
`libero_all`, which contains only Object, Goal, Spatial, and LIBERO-10. These
mixtures contain 5,614 episodes / 842,714 frames and 1,693 episodes / 273,465
frames, respectively, before splitting. For parity with the reported runs,
the loader excludes Goal episode 82, leaving 5,613 and 1,692 usable episodes.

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
