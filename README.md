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

The canonical LIBERO recipe uses all+90 for Stage 1 with IDM:FDM = 0.25:1,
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

| Suite          | Hugging Face repository                                                                                                                         | Episodes |  Frames |
| -------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- | -------: | ------: |
| LIBERO-Object  | [`IPEC-COMMUNITY/libero_object_no_noops_1.0.0_lerobot`](https://huggingface.co/datasets/IPEC-COMMUNITY/libero_object_no_noops_1.0.0_lerobot)   |      454 |  66,984 |
| LIBERO-Goal    | [`IPEC-COMMUNITY/libero_goal_no_noops_1.0.0_lerobot`](https://huggingface.co/datasets/IPEC-COMMUNITY/libero_goal_no_noops_1.0.0_lerobot)       |      428 |  52,042 |
| LIBERO-Spatial | [`IPEC-COMMUNITY/libero_spatial_no_noops_1.0.0_lerobot`](https://huggingface.co/datasets/IPEC-COMMUNITY/libero_spatial_no_noops_1.0.0_lerobot) |      432 |  52,970 |
| LIBERO-10      | [`IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot`](https://huggingface.co/datasets/IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot)           |      379 | 101,469 |
| LIBERO-90      | [`IPEC-COMMUNITY/libero_90_no_noops_lerobot`](https://huggingface.co/datasets/IPEC-COMMUNITY/libero_90_no_noops_lerobot)                       |    3,921 | 569,249 |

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

The canonical Stage 1 and Stage 2 configs decode the original LeRobot videos
with TorchVision's PyAV backend (`video_backend: torchvision_av`). No frame
extraction is required for the default recipe.

For experiments that explicitly use the frame-backed configs, extract JPEG
frames once from all five datasets with Pillow JPEG quality 95:

```bash
python scripts/extract_lerobot_frames.py --workers 16 \
  "$LIBERO_DATA_ROOT/libero_object_no_noops_1.0.0_lerobot" \
  "$LIBERO_DATA_ROOT/libero_goal_no_noops_1.0.0_lerobot" \
  "$LIBERO_DATA_ROOT/libero_spatial_no_noops_1.0.0_lerobot" \
  "$LIBERO_DATA_ROOT/libero_10_no_noops_1.0.0_lerobot" \
  "$LIBERO_DATA_ROOT/libero_90_no_noops_lerobot"
```

The explicit `stage1_idm025_fdm1_h8_frames.yaml` and
`stage2_policy_h8_40ep_frames.yaml` alternatives read the extracted JPEGs.
The `*_video.yaml` aliases remain available for compatibility with existing
launch commands.
The Stage 2 configs evaluate four independent flow-matching noise/time samples
per observation (`repeated_diffusion_steps: 4`), as in the reported run.

### CALVIN training data

CALVIN training uses the same Python 3.12 environment as LIBERO and adds no
simulator dependencies to `requirements.txt`. The Stage 1 and Stage 2 configs
both consume the language-windowed ABC-D LeRobot dataset:

The dataset uses 7D relative actions, 15D robot state, two cameras named
`observation.images.rgb_static` and `observation.images.rgb_gripper`, and an
action horizon of 12. Set:

```bash
export CALVIN_LANG_DATASET=/path/to/calvin_ABC_D_lerobot
```

The frame-backed configs expect JPEGs under each dataset's `frames/` directory.
Set `SLIM_LANGUAGE_CACHE` to a directory containing the corresponding
`*_t5small_lang_emb.npy` and `.index.json` files, or leave it unset to encode
language online.

See [docs/environments.md](docs/environments.md) for exact training,
LIBERO, LIBERO-Plus, and CALVIN environments.

SLIM uses four separate environments:

| Purpose                     | Python | Simulator                               |
| --------------------------- | ------ | --------------------------------------- |
| Training and policy serving | 3.12.9 | None                                    |
| Standard LIBERO evaluation  | 3.11.8 | LIBERO at`8f1084e`, MuJoCo 3.3.2      |
| LIBERO-Plus evaluation      | 3.11.8 | LIBERO-Plus at`4976dc3`, MuJoCo 3.3.2 |
| CALVIN evaluation           | 3.8    | CALVIN/PyBullet                         |

Do not install LIBERO and LIBERO-Plus into the same environment because both
provide a package named `libero`.

### CALVIN simulator environment

The official CALVIN stack requires legacy Torch and Hydra releases that
conflict with SLIM training. Install it in a dedicated Python 3.8 environment;
`requirements-calvin.txt` records the versions verified with this repository.

```bash
conda create -n slim-calvin python=3.8
conda activate slim-calvin
python -m pip install setuptools==57.5.0 wheel==0.44.0
python -m pip install -r requirements-calvin.txt

git clone --recurse-submodules https://github.com/mees/calvin.git
export CALVIN_ROOT=/path/to/calvin
python -m pip install -e "$CALVIN_ROOT/calvin_env/tacto" --no-deps
python -m pip install -e "$CALVIN_ROOT/calvin_env" --no-deps
python -m pip install -e "$CALVIN_ROOT/calvin_models" --no-deps
```

Do not install the `slim-policy` package into this Python 3.8 environment,
because its training dependencies require Python 3.11 or newer. The CALVIN
client imports this checkout through `PYTHONPATH` and communicates with the
Python 3.12 policy server over WebSocket.

On the shared development machine, the verified environment and checkout can
be reused without downloading or installing anything:

```bash
export SLIM_CALVIN_PYTHON=/share/project/tzh/miniconda3/envs/calvin_venv/bin/python
export CALVIN_ROOT=/share/project/tzh/calvin
export CALVIN_LANG_DATASET=/share/project/tzh/LIM-root/data/calvin_ABC_D_lerobot
export SLIM_LANGUAGE_CACHE=/share/project/tzh/LIM-root/cache/lang_emb
"$SLIM_CALVIN_PYTHON" -m pip check
```

## Training

### LIBERO

Stage 1:

```bash
torchrun --standalone --nproc-per-node=8 \
  -m slim.training.stage1 \
  --config configs/libero/stage1_idm025_fdm1_h8.yaml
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

### CALVIN

Stage 1 uses language-windowed trajectories with IDM:FDM = 0.125:1:

```bash
torchrun --standalone --nproc-per-node=8 \
  -m slim.training.stage1 \
  --config configs/calvin/stage1_idm0125_fdm1.yaml
```

Stage 2 uses language-windowed trajectories:

```bash
torchrun --standalone --nproc-per-node=8 \
  -m slim.training.stage2 \
  --config configs/calvin/stage2_policy_40ep.yaml \
  --init-checkpoint checkpoints/stage1/<run>/checkpoints/epoch_3_pytorch_model.pt
```

To run both stages as one fault-propagating pipeline, with Stage 2 starting
only after the expected Stage 1 checkpoint exists:

```bash
bash scripts/train_calvin_pipeline.sh
```

The pipeline writes `stage1.log`, `stage2.log`, `pipeline.pid`, and resolved
run paths under `logs/calvin_pipeline/<pipeline-id>/`. It uses all eight GPUs
by default; set `NPROC_PER_NODE` and `CUDA_VISIBLE_DEVICES` to override this.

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

### LIBERO and LIBERO-Plus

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

The reported standard LIBERO and LIBERO-Plus protocols send the legacy 7D
proprioceptive state. Pass `--no-send-state` to either evaluator only for an
explicit state-ablation run.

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

### CALVIN

Start the policy server in the SLIM training environment:

```bash
python -m slim.serving.server \
  --checkpoint /path/to/epoch_40_pytorch_model.pt \
  --port 10093 \
  --bf16
```

Then run the simulator client in the dedicated CALVIN environment. The default
protocol evaluates 1,000 five-instruction sequences and reports success rates
at lengths 1 through 5 plus average completed sequence length:

```bash
export PYTHONPATH=/path/to/SLIM
export PYOPENGL_PLATFORM=egl

"$SLIM_CALVIN_PYTHON" -m slim.evaluation.calvin.evaluate \
  --dataset-path "$CALVIN_ROOT/dataset/task_ABC_D" \
  --action-stats /path/to/stage2/run/action_stats_calvin_ABC_D_lerobot.json \
  --dataset-name calvin_ABC_D_lerobot \
  --action-horizon 12 \
  --exec-stride 12 \
  --host 127.0.0.1 \
  --port 10093 \
  --output-dir evaluation_outputs/calvin
```

The client writes `summary.json` with `SR@1` through `SR@5`, per-sequence
results, and `avg_length`.

To evaluate every fifth Stage 2 checkpoint on the full 1,000-sequence
benchmark, including checkpoints that have not been produced yet, run:

```bash
PIPELINE_PID_FILE=logs/calvin_pipeline/<pipeline-id>/pipeline.pid \
  bash scripts/watch_calvin_eval_5ep.sh \
  checkpoints/stage2/<run>
```

The watcher evaluates epochs 5 through 40 in order. It uses one policy server
and 24 CPU simulator workers by default, waits for each checkpoint file to
reach a stable size, retries failed evaluations, and skips epochs whose
complete `summary.json` already exists. Results are written under
`evaluation_outputs/calvin_5ep/<run>/`, with one directory per epoch and an
aggregate `summary.tsv`. `NUM_WORKERS`, `NUM_SEQUENCES`, `SERVER_GPU`,
`EXEC_STRIDE`, `EPOCHS`, and `OUTPUT_ROOT` are available as environment
overrides.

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
