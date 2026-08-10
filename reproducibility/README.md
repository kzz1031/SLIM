# Canonical reproducibility recipe

This directory records the public recipe used for the canonical SLIM result.
[`canonical_recipe.json`](canonical_recipe.json) is the machine-readable source
of truth; this page summarizes the settings needed to reproduce it.

## Frozen revision and configurations

The released checkpoint was trained from source revision
`22ef6be64d07eea94b43a3711699df36453441e9`. The public reproduction snapshot
is `454caffb5d7b67e8c0a6152176062f7e1e478360`; it adds the canonical public
configuration paths, evaluation reporting, and stricter checkpoint validation
without changing the model forward pass, losses, optimizer, or data recipe used
for the released run.

Use the public reproduction snapshot for a clean reproduction:

| Stage | Configuration | SHA-256 |
| --- | --- | --- |
| Stage 1 | `configs/libero/stage1_idm0125_fdm1_h8.yaml` | `acb6fc9470361cd81fb2450ac9febcc5f77fa204e78edbd1e39141da82ee9c19` |
| Stage 2 | `configs/libero/stage2_policy_h8_40ep.yaml` | `c4d7a5cb3c71edebcf082f125cdbfbe4f3e2de749619e197da7d88b835a208fe` |

Verify the checkout and configuration files before starting a run:

```bash
git checkout 454caffb5d7b67e8c0a6152176062f7e1e478360
sha256sum \
  configs/libero/stage1_idm0125_fdm1_h8.yaml \
  configs/libero/stage2_policy_h8_40ep.yaml
```

## Canonical training recipe

Both stages use seed 42, split seed 42, one node with eight H100 80GB GPUs,
per-device batch size 16, and global batch size 128. The input pipeline decodes
the original videos with `torchvision_av`.

| Setting | Stage 1 | Stage 2 |
| --- | --- | --- |
| Data | LIBERO all+90 | LIBERO all |
| Objective | IDM:FDM = 0.125:1 | Flow-matching policy |
| Action horizon | 8 | 8 |
| Epochs | 3 | 40 |
| Optimizer steps | 17,736 | 81,200 |
| EMA | Enabled, momentum 0.999 | Disabled |
| Repeated diffusion steps | 1 | 4 |

Bias and normalization parameters use zero weight decay; other trainable
parameters use weight decay 0.01. Stage 2 is initialized from the Stage 1
epoch-3 checkpoint while skipping Stage 1 EMA-only parameters.

After setting the data and model paths described in
[`docs/data.md`](../docs/data.md), run:

```bash
torchrun --standalone --nproc-per-node=8 \
  -m slim.training.stage1 \
  --config configs/libero/stage1_idm0125_fdm1_h8.yaml

torchrun --standalone --nproc-per-node=8 \
  -m slim.training.stage2 \
  --config configs/libero/stage2_policy_h8_40ep.yaml \
  --init-checkpoint checkpoints/stage1/<run>/checkpoints/epoch_3_pytorch_model.pt
```

The published objective and EMA variants remain available under
[`configs/libero/ablations`](../configs/libero/ablations/README.md), but they
are not part of the canonical recipe.

## Data and assets

Training uses the five no-op-filtered IPEC-COMMUNITY LIBERO datasets in
LeRobot v2.1 format. Stage 1 uses all five suites; Stage 2 excludes LIBERO-90.
Goal episode 82 is excluded. Dataset repositories, episode counts, frame
counts, schemas, and download commands are listed in
[`docs/data.md`](../docs/data.md) and `canonical_recipe.json`.

The model assets are DINOv2-B/14 and `google-t5/t5-small`. The exact SHA-256
hashes for the DINOv2 source tree, DINOv2 checkpoint, T5 checkpoint, and both
canonical YAML files are stored in `canonical_recipe.json`.

## Environments

The reported training environment uses Python 3.12.9, CUDA 12.4, PyTorch
2.6.0+cu124, and torchvision 0.21.0+cu124. Evaluation uses Python 3.11.8,
CUDA 12.6, PyTorch 2.7.1+cu126, MuJoCo 3.3.2, NumPy 1.26.4, and robosuite
1.4.0. Exact package and simulator revisions are listed in
`canonical_recipe.json` and [`docs/environments.md`](../docs/environments.md).

## Evaluation protocol

Run the complete protocol with:

```bash
bash scripts/evaluate_all_8gpu.sh \
  /path/to/epoch_40_pytorch_model.pt \
  outputs/canonical_eval \
  12000
```

Standard LIBERO evaluates 50 trials for every task in LIBERO-10, Spatial,
Object, and Goal, for 2,000 rollouts total. The canonical result is
1,950/2,000, or 97.50%.

LIBERO-Plus evaluates 10,030 cases with 32 interleaved workers over eight policy
servers and supports per-case marker resume. The canonical result is
7,768/10,030, or 77.45%, with complete marker coverage.

Both protocols execute action chunks of length 8, send the 7D proprioceptive
state, and disable video recording by default. See the root README for the
required environment variables and single-suite commands.
