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

The reported training environment used Python 3.12.9. The repository
`.python-version` records this exact patch version.

Set all machine-specific paths through environment variables:

```bash
export LIBERO_DATA_ROOT=/path/to/lerobot/libero
export DINOV2_MODEL_DIR=/path/to/dinov2-vitb14
export T5_MODEL_DIR=/path/to/t5-small
export SLIM_CACHE_DIR=/path/to/cache
export SLIM_LANGUAGE_CACHE=/path/to/language_embeddings  # optional
```

If `SLIM_CACHE_DIR` is unset, action statistics use `.cache/slim` relative to
the working directory. `SLIM_LANGUAGE_CACHE` has no implicit storage path:
when it is unset, language is encoded online with the local T5 model.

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

For exact input parity with the reported runs, precompute float16 T5 embeddings
for the four `libero_all` datasets. The captured canonical run had no
LIBERO-90 cache and therefore encoded that suite online:

```bash
python scripts/precompute_language_embeddings.py \
  --data-root "$LIBERO_DATA_ROOT" \
  --data-mix libero_all \
  --output-dir "$SLIM_LANGUAGE_CACHE"
```

The canonical Stage 1 config reads the original AV1 videos. The canonical
Stage 2 config matches the reported run and reads deterministic JPEG frames
produced from the four `libero_all` datasets. Extract them once with Pillow
JPEG quality 95:

```bash
python scripts/extract_lerobot_frames.py --workers 16 \
  "$LIBERO_DATA_ROOT/libero_object_no_noops_1.0.0_lerobot" \
  "$LIBERO_DATA_ROOT/libero_goal_no_noops_1.0.0_lerobot" \
  "$LIBERO_DATA_ROOT/libero_spatial_no_noops_1.0.0_lerobot" \
  "$LIBERO_DATA_ROOT/libero_10_no_noops_1.0.0_lerobot"
```

Then use `configs/libero/stage2_policy_h8_40ep.yaml`. The explicit
`configs/libero/stage2_policy_h8_40ep_video.yaml` alternative reads the
original videos but does not reproduce the reported Stage 2 input path. The
Stage 2 configs evaluate four independent flow-matching noise/time samples per observation
(`repeated_diffusion_steps: 4`), as in the reported run.

See [docs/environments.md](docs/environments.md) for exact training,
LIBERO, and LIBERO-Plus environments.

SLIM uses three separate environments:

| Purpose | Python | Simulator |
| --- | --- | --- |
| Training and policy serving | 3.12.9 | None |
| Standard LIBERO evaluation | 3.11.8 | LIBERO at `8f1084e`, MuJoCo 3.3.2 |
| LIBERO-Plus evaluation | 3.11.8 | LIBERO-Plus at `4976dc3`, MuJoCo 3.3.2 |

Do not install LIBERO and LIBERO-Plus into the same environment because both
provide a package named `libero`.

## Training

Stage 1:

```bash
torchrun --standalone --nproc-per-node=8 \
  -m slim.training.stage1 \
  --config configs/libero/stage1_idm05_fdm1_h8.yaml
```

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
[docs/environments.md](docs/environments.md). The following command is a
single-process evaluation client. It connects to the policy server on port
10093 started in the previous section and evaluates one suite:

```bash
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
python -m slim.evaluation.libero.evaluate \
  --checkpoint /path/to/epoch_40_pytorch_model.pt \
  --host 127.0.0.1 \
  --port 10093 \
  --task_suite_name libero_10 \
  --num_trials_per_task 50 \
  --action_chunk_size 8
```

For LIBERO-Plus:

```bash
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
python -m slim.evaluation.libero_plus.evaluate \
  --checkpoint /path/to/epoch_40_pytorch_model.pt \
  --task_suite_name all \
  --resume 1 \
  --save_video 0
```

The reported standard LIBERO protocol does not send proprioception. The
reported LIBERO-Plus protocol sends the legacy 7D state; pass
`--no-send-state` to disable it for an explicit ablation.

For the complete reported protocol, configure the training and evaluation
Python interpreters and run the 8-GPU launcher:

```bash
export SLIM_TRAIN_PYTHON=/path/to/slim-training-env/bin/python
export SLIM_LIBERO_PYTHON=/path/to/libero-mujoco332-env/bin/python
export SLIM_PLUS_PYTHON=/path/to/libero-plus-mujoco332-env/bin/python
export SLIM_LIBERO_HOME=/path/to/LIBERO
export SLIM_PLUS_HOME=/path/to/LIBERO-plus
export LIBERO_PLUS_CLASSIFICATION="$SLIM_PLUS_HOME/libero/libero/benchmark/task_classification.json"

bash scripts/evaluate_all_8gpu.sh \
  /path/to/epoch_40_pytorch_model.pt \
  outputs/canonical_eval \
  12000
```

The optional final argument is the first of eight consecutive server ports.
The launcher requires eight idle GPUs, starts one policy server and one
evaluation worker per GPU, and evaluates the four standard LIBERO suites
before LIBERO-Plus. It waits for a stable checkpoint and free GPUs, so it can
also be started before training finishes. Full evaluation disables video
encoding by default and writes one success/failure marker per episode plus
aggregate summaries to:

```text
outputs/canonical_eval/
  libero/summary.txt
  libero_plus/summary.txt
```

To rerun only one phase, prefix the command with `EVAL_PHASE=standard` or
`EVAL_PHASE=plus`. The launcher gives standard LIBERO and LIBERO-Plus separate
configuration directories, preventing their identically named `libero`
packages from sharing benchmark paths.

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
