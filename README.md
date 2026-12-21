<p align="center">
  <img src="docs/images/slim-logo.svg" alt="SLIM logo" width="180">
</p>

# SLIM

<p align="center"><strong>Accepted at ICLR 2027</strong></p>

<p align="center">
  <a href="https://kzz1031.github.io/slim-project-page/"><strong>Project Page</strong></a> |
  <a href="https://arxiv.org/pdf/2608.09771"><strong>Paper</strong></a> |
  <a href="#citation"><strong>Citation</strong></a>
</p>

**SLIM: Self-supervised Latent Interaction Model** is a compact,
language-conditioned policy for robot manipulation. It learns action-grounded
predictive representations before optimizing a flow-matching control policy.

SLIM combines a DINOv2 vision encoder, T5 language embeddings, and the
**SLIM Transformer**, a two-stream transformer for observation and action
tokens.

## Method

Training has two stages:

1. **Action-Grounded Masked Trajectory Prediction** learns inverse dynamics
   (IDM) and future dynamics (FDM) from current/future observations and action
   chunks.
2. **Flow-Matching Policy Training** learns the control policy from current
   observations, language, proprioception, and demonstrations.

The default LIBERO recipe uses:

- Stage 1: LIBERO all+90, IDM:FDM = `0.125:1`, H8, 3 epochs, EMA enabled.
- Stage 2: LIBERO all, policy-only, H8, 40 epochs, EMA disabled.
- Both stages: original LeRobot videos decoded with `torchvision_av`, global
  batch size 128, and bias/norm parameters excluded from weight decay.

## Installation

The reported training environment used Python 3.12.9 and CUDA 12.4.

```bash
git clone https://github.com/kzz1031/SLIM.git
cd SLIM
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

Download DINOv2-B/14 and T5-small using the commands in
[Model assets](docs/data.md#model-assets), then configure machine-specific paths:

```bash
export LIBERO_DATA_ROOT=/path/to/lerobot/libero
export TORCH_HOME=/path/to/torch-cache
export DINOV2_MODEL_DIR=/path/to/dinov2-vitb14
export T5_MODEL_DIR=/path/to/t5-small
export SLIM_CACHE_DIR=/path/to/cache
export SLIM_LANGUAGE_CACHE=/path/to/language_embeddings  # optional
```

See [docs/data.md](docs/data.md) for dataset downloads and schemas, and
[docs/environments.md](docs/environments.md) for the exact training and
evaluation environments.

## Training

The launch helpers use eight GPUs by default. Override `NPROC_PER_NODE` and
`CUDA_VISIBLE_DEVICES` when using a different topology; adjust per-device batch
size if the global batch size should remain 128.

### Stage 1

```bash
export WANDB_MODE=offline  # optional
bash scripts/train_stage1_8gpu.sh
```

Equivalent command:

```bash
torchrun --standalone --nproc-per-node=8 \
  -m slim.training.stage1 \
  --config configs/libero/stage1_idm0125_fdm1_h8.yaml
```

### Stage 2

```bash
bash scripts/train_stage2_8gpu.sh \
  checkpoints/stage1/<run>/checkpoints/epoch_3_pytorch_model.pt
```

Equivalent command:

```bash
torchrun --standalone --nproc-per-node=8 \
  -m slim.training.stage2 \
  --config configs/libero/stage2_policy_h8_40ep.yaml \
  --init-checkpoint checkpoints/stage1/<run>/checkpoints/epoch_3_pytorch_model.pt
```

`--init-checkpoint` loads model weights from Stage 1. To continue an
interrupted distributed run with optimizer, scheduler, RNG, and data position
intact, use the same process topology and pass the saved state:

```bash
torchrun --standalone --nproc-per-node=8 \
  -m slim.training.stage2 \
  --config configs/libero/stage2_policy_h8_40ep.yaml \
  --resume-state checkpoints/stage2/<run>/states/step_00005000
```

Use `--auto-resume` with `--run.timestamp=false --run.name=<existing-run>` to
select the latest state in an existing run. Any config value can be overridden
with a dotted CLI argument, for example `--training.max_epochs=5`.

Alternative objectives, EMA settings, and the direct policy baseline are under
[`configs/libero/ablations`](configs/libero/ablations/README.md). Explicit
frame-backed configs are provided for controlled input-pipeline ablations.

## Released Checkpoints

The Stage 2 checkpoints used for the released LIBERO and CALVIN results are
available on Hugging Face:

- [kzzwang/SLIM-LIBERO](https://huggingface.co/kzzwang/SLIM-LIBERO): epoch 40,
  97.50% on LIBERO and 77.45% on LIBERO-Plus.
- [kzzwang/SLIM-CALVIN](https://huggingface.co/kzzwang/SLIM-CALVIN): epoch 15
  selected from a 40-epoch Stage 2 run, with an average successful sequence
  length of 4.556 on CALVIN ABC-D.

Install the Hugging Face CLI and download each complete release directory. No
authentication is required for these public repositories.

```bash
python -m pip install --upgrade huggingface_hub

export SLIM_RELEASE_ROOT="$PWD/checkpoints/releases"
hf download kzzwang/SLIM-LIBERO \
  --local-dir "$SLIM_RELEASE_ROOT/SLIM-LIBERO"
hf download kzzwang/SLIM-CALVIN \
  --local-dir "$SLIM_RELEASE_ROOT/SLIM-CALVIN"

export SLIM_LIBERO_CHECKPOINT="$SLIM_RELEASE_ROOT/SLIM-LIBERO/checkpoints/epoch_40_pytorch_model.pt"
export SLIM_CALVIN_CHECKPOINT="$SLIM_RELEASE_ROOT/SLIM-CALVIN/checkpoints/epoch_15_pytorch_model.pt"
```

Keep each downloaded directory intact: the policy server reads the included
`config.yaml` and `action_stats.json` from the release root.

After configuring the LIBERO environments below, reproduce both LIBERO
protocols with:

```bash
bash scripts/evaluate_all_8gpu.sh \
  "$SLIM_LIBERO_CHECKPOINT" \
  outputs/slim_libero_release \
  12000
```

This runs standard LIBERO first and then LIBERO-Plus. To evaluate the CALVIN
release, configure the CALVIN variables documented below, start the policy
server in the training environment, and run the simulator client in the CALVIN
environment:

```bash
# Terminal 1: SLIM training environment
"$SLIM_TRAIN_PYTHON" -m slim.serving.server \
  --checkpoint "$SLIM_CALVIN_CHECKPOINT" \
  --port 10093 \
  --bf16

# Terminal 2: CALVIN Python 3.8 environment
export PYTHONPATH=/path/to/SLIM
export PYOPENGL_PLATFORM=egl
"$SLIM_CALVIN_PYTHON" -m slim.evaluation.calvin.evaluate \
  --dataset-path "$CALVIN_ROOT/dataset/task_ABC_D" \
  --action-stats "$SLIM_RELEASE_ROOT/SLIM-CALVIN/action_stats.json" \
  --dataset-name calvin_ABC_D_lerobot \
  --action-horizon 12 \
  --exec-stride 12 \
  --host 127.0.0.1 \
  --port 10093 \
  --output-dir evaluation_outputs/calvin_release
```

## Evaluation

Standard LIBERO and LIBERO-Plus must use separate Python 3.11 environments
because both install a package named `libero`. Follow
[docs/environments.md](docs/environments.md), then configure:

```bash
export SLIM_TRAIN_PYTHON=/path/to/slim-training-env/bin/python
export SLIM_LIBERO_PYTHON=/path/to/libero-mujoco332-env/bin/python
export SLIM_PLUS_PYTHON=/path/to/libero-plus-mujoco332-env/bin/python
export SLIM_LIBERO_HOME=/path/to/LIBERO
export SLIM_PLUS_HOME=/path/to/LIBERO-plus
export LIBERO_PLUS_CLASSIFICATION="$SLIM_PLUS_HOME/libero/libero/benchmark/task_classification.json"
```

Run the complete 8-GPU protocol:

```bash
bash scripts/evaluate_all_8gpu.sh \
  /path/to/epoch_40_pytorch_model.pt \
  outputs/canonical_eval \
  12000
```

The optional final argument is the first of eight consecutive policy-server
ports. The launcher waits for a stable checkpoint and eight idle GPUs, then
runs standard LIBERO followed by LIBERO-Plus. It disables video recording by
default, supports marker-level LIBERO-Plus resume, and writes:

```text
outputs/canonical_eval/
  libero/summary.txt
  libero_plus/summary.txt
```

Set `EVAL_PHASE=standard` or `EVAL_PHASE=plus` to run one phase. Both reported
protocols send the legacy 7D proprioceptive state; `--no-send-state` is reserved
for an explicit state ablation.

For a single standard LIBERO suite, start a policy server:

```bash
python -m slim.serving.server \
  --checkpoint /path/to/epoch_40_pytorch_model.pt \
  --port 10093 \
  --bf16
```

Then run the client in the standard LIBERO environment:

```bash
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
python -m slim.evaluation.libero.evaluate \
  --checkpoint /path/to/epoch_40_pytorch_model.pt \
  --host 127.0.0.1 \
  --port 10093 \
  --task_suite_name libero_10 \
  --num_trials_per_task 50 \
  --action_chunk_size 8 \
  --send-state
```

## CALVIN

CALVIN uses the same training environment but a separate Python 3.8 simulator
environment. Set the model, dataset, and cache paths described in
[docs/data.md](docs/data.md) and [docs/environments.md](docs/environments.md),
then run:

```bash
bash scripts/train_calvin_pipeline.sh
```

For the public LeRobot v3 conversion, select direct video decoding:

```bash
export CALVIN_VIDEO_BACKEND=torchvision_av
bash scripts/train_calvin_pipeline.sh
```

Evaluate a Stage 2 checkpoint with the Python 3.8 CALVIN client:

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

The multi-checkpoint watcher requires an explicit Stage 2 run directory:

```bash
bash scripts/watch_calvin_eval_5ep.sh checkpoints/stage2/<run>
```

## Reproducibility

The public reproducibility record is in
[`reproducibility/README.md`](reproducibility/README.md). Its machine-readable
companion, [`canonical_recipe.json`](reproducibility/canonical_recipe.json),
pins the implementation revision, canonical configuration hashes, datasets,
model assets, training topology, environments, evaluation protocol, and
reference results.

The configurations under [`configs/libero/ablations`](configs/libero/ablations/README.md)
are published for controlled comparisons but are not part of the canonical
recipe. Checkpoint loading requires the public SLIM config schema and rejects
unsupported model parameters instead of silently dropping them.

## Citation

If you use SLIM in your research, please cite our paper.

```bibtex
@misc{wang2026slim05blearningactiongroundedpredictive,
  title         = {{SLIM-0.5B}: Learning Action-Grounded Predictive Latents for Robot Manipulation},
  author        = {Jingkai Wang and Zihan Tang and Gu Zhang and Mingyu Cao and
                   Jiapeng Chen and Jingjiao Zhao and Xiansheng Chen and Pengwei Wang and
                   Lemao Liu and Dejing Dou},
  year          = {2026},
  eprint        = {2608.09771},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2608.09771}
}
```

## License

SLIM includes code derived from StarVLA and NVIDIA components. The upstream
terms and attribution notices are preserved in [LICENSE](LICENSE),
[NOTICE](NOTICE), and the relevant source files. Review those terms before
redistribution.
