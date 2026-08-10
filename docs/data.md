# Data and model assets

## LIBERO

The reported recipe uses no-op-filtered **LeRobot v2.1** conversions from the
[IPEC-COMMUNITY LIBERO collection](https://huggingface.co/collections/IPEC-COMMUNITY/libero-benchmark-dataset).
It does not use the original LIBERO HDF5 files or a LeRobot v3 conversion.

| Suite | Hugging Face repository | Episodes | Frames |
| --- | --- | ---: | ---: |
| Object | `IPEC-COMMUNITY/libero_object_no_noops_1.0.0_lerobot` | 454 | 66,984 |
| Goal | `IPEC-COMMUNITY/libero_goal_no_noops_1.0.0_lerobot` | 428 | 52,042 |
| Spatial | `IPEC-COMMUNITY/libero_spatial_no_noops_1.0.0_lerobot` | 432 | 52,970 |
| LIBERO-10 | `IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot` | 379 | 101,469 |
| LIBERO-90 | `IPEC-COMMUNITY/libero_90_no_noops_lerobot` | 3,921 | 569,249 |

Download the five repositories into the directory names expected by the
configs:

```bash
python -m pip install huggingface_hub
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

Each dataset reports `codebase_version: v2.1` and `fps: 20`. The two camera
keys are `observation.images.image` and `observation.images.wrist_image`, both
stored as 256x256 AV1 video. Actions are 7D and `observation.state` is 8D; the
canonical config consumes the first seven state values. Images are resized to
224x224 by the model.

Stage 1 uses `libero_all_90` (all five datasets). Stage 2 uses `libero_all`
(Object, Goal, Spatial, and LIBERO-10). For parity with the reported data
loading, Goal episode 82 is excluded.

The default configs decode the original videos with `torchvision_av`. For a
frame-backed ablation, extract JPEGs once:

```bash
python scripts/extract_lerobot_frames.py --workers 16 \
  "$LIBERO_DATA_ROOT/libero_object_no_noops_1.0.0_lerobot" \
  "$LIBERO_DATA_ROOT/libero_goal_no_noops_1.0.0_lerobot" \
  "$LIBERO_DATA_ROOT/libero_spatial_no_noops_1.0.0_lerobot" \
  "$LIBERO_DATA_ROOT/libero_10_no_noops_1.0.0_lerobot" \
  "$LIBERO_DATA_ROOT/libero_90_no_noops_lerobot"
```

Language can be encoded online. To precompute the float16 T5 cache for
`libero_all`:

```bash
python scripts/precompute_language_embeddings.py \
  --data-root "$LIBERO_DATA_ROOT" \
  --data-mix libero_all \
  --output-dir "$SLIM_LANGUAGE_CACHE"
```

## CALVIN

The source demonstrations are distributed by
[`mees/calvin`](https://github.com/mees/calvin). A compatible community-hosted
LeRobot v3 conversion is available at
[`lewislf/calvin-abc-lerobot-depth`](https://huggingface.co/datasets/lewislf/calvin-abc-lerobot-depth):

```bash
export CALVIN_LANG_DATASET=/path/to/calvin_ABC_D_lerobot
hf download lewislf/calvin-abc-lerobot-depth \
  --repo-type dataset \
  --local-dir "$CALVIN_LANG_DATASET"
```

The recipe uses 7D relative actions, 15D robot state, two cameras
(`observation.images.rgb_static` and `observation.images.rgb_gripper`), and an
action horizon of 12. In the public v3 conversion, the relative action is
stored in `action.rel`; the pipeline detects this from `meta/info.json`. Set
`CALVIN_ACTION_KEY` only when overriding that detection.

The public conversion is video-sharded. Set
`CALVIN_VIDEO_BACKEND=torchvision_av` to decode it directly. The default
frame backend is retained for parity with the original per-episode conversion.

## Model assets

SLIM uses the official DINOv2-B/14 PyTorch checkpoint and the complete
`google-t5/t5-small` Hugging Face snapshot. The training jobs load both assets
with local-only paths.

Choose persistent locations first:

```bash
export TORCH_HOME=/path/to/torch-cache
export DINOV2_MODEL_DIR=/path/to/dinov2-vitb14
export T5_MODEL_DIR=/path/to/t5-small

mkdir -p "$TORCH_HOME/hub" "$DINOV2_MODEL_DIR" "$T5_MODEL_DIR"
```

### DINOv2-B/14

SLIM instantiates DINOv2 through its official PyTorch Hub source. Clone that
source into the exact directory expected by `torch.hub`, then download the
official ViT-B/14 backbone checkpoint:

```bash
git clone https://github.com/facebookresearch/dinov2.git \
  "$TORCH_HOME/hub/facebookresearch_dinov2_main"
git -C "$TORCH_HOME/hub/facebookresearch_dinov2_main" checkout --detach \
  7764ea0f912e53c92e82eb78a2a1631e92725fc8

curl -fL --retry 5 \
  https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth \
  -o "$DINOV2_MODEL_DIR/dinov2_vitb14_pretrain.pth"
```

If the source directory already exists, update or replace it deliberately
instead of nesting a second clone inside it. The resulting layout must include:

```text
$TORCH_HOME/hub/facebookresearch_dinov2_main/hubconf.py
$DINOV2_MODEL_DIR/dinov2_vitb14_pretrain.pth
```

Do not substitute `facebook/dinov2-base` from Hugging Face. Its Transformers
state-dict keys do not match the official PyTorch Hub architecture used here.

### T5-small

Install the Hugging Face CLI and download the complete pinned snapshot. The
tokenizer and configuration files are required in addition to
`model.safetensors`.

```bash
python -m pip install --upgrade huggingface_hub

hf download google-t5/t5-small \
  --revision a9fdd0943b3d9aaa74f3dab502f1686e60ec2c0d \
  --include "*.json" "*.model" "*.safetensors" \
  --local-dir "$T5_MODEL_DIR"
```

### Verify the assets

The canonical weight hashes are:

```bash
printf '%s  %s\n' \
  0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73 \
  "$DINOV2_MODEL_DIR/dinov2_vitb14_pretrain.pth" | sha256sum --check

printf '%s  %s\n' \
  bd944e5f1b3ad9b70dd9d00010a517059e19265671076b8b0a4a58d9491842bc \
  "$T5_MODEL_DIR/model.safetensors" | sha256sum --check

(
  cd "$TORCH_HOME/hub/facebookresearch_dinov2_main"
  find . -type f ! -path './.git/*' ! -path '*/__pycache__/*' -print0 \
    | sort -z | xargs -0 sha256sum | sha256sum
)
```

The final command must print source-tree hash
`949c3df7acb4b4dd097b6d4c7de228d058f1fded32584d397d0848fb2ab815e2`.

Run a local-only smoke test from the SLIM training environment:

```bash
python - <<'PY'
import os
from pathlib import Path

import torch
from transformers import AutoTokenizer, T5EncoderModel

hub_source = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
dino_weights = Path(os.environ["DINOV2_MODEL_DIR"]) / "dinov2_vitb14_pretrain.pth"
t5_root = os.environ["T5_MODEL_DIR"]

dino = torch.hub.load(
    str(hub_source), "dinov2_vitb14", source="local", pretrained=False
)
state = torch.load(dino_weights, map_location="cpu", weights_only=True)
dino.load_state_dict(state, strict=True)
AutoTokenizer.from_pretrained(t5_root, local_files_only=True)
T5EncoderModel.from_pretrained(t5_root, local_files_only=True)
print("DINOv2-B/14 and T5-small loaded successfully from local assets.")
PY
```

The expected DINOv2 source-tree hash and both weight hashes are also recorded
in [`reproducibility/canonical_recipe.json`](../reproducibility/canonical_recipe.json).
