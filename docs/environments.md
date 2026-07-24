# Environments

SLIM uses separate environments for training, standard LIBERO evaluation, and
LIBERO-Plus evaluation. The two simulators both install a Python package named
`libero` and must not share an environment.

## Training

Use Python 3.12.9 and CUDA 12.4:

```bash
python3.12 -m venv .venv-train
source .venv-train/bin/activate
pip install -r requirements.txt
pip install -e .
```

Clone the official DINOv2 repository under
`${TORCH_HOME}/hub/facebookresearch_dinov2_main`, then place
`dinov2_vitb14_pretrain.pth` in `${DINOV2_MODEL_DIR}`. The exact source-tree
and weight hashes used for the reported runs are recorded in
`reproducibility/source_manifest.json`.

## LIBERO

Use a separate Python 3.11.8 environment:

```bash
python3.11 -m venv .venv-libero
source .venv-libero/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-eval.txt
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
cd LIBERO
git checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01
git apply --check /path/to/SLIM/patches/libero-noninteractive.patch
git apply /path/to/SLIM/patches/libero-noninteractive.patch
pip install -e . --no-deps
cd /path/to/SLIM
pip install -e . --no-deps
```

`requirements-eval.txt` pins the reported environment, including Python-side
packages for PyTorch 2.7.1 with CUDA 12.6, MuJoCo 3.3.2, robosuite 1.4.0, and
NumPy 1.26.4. Installing LIBERO with `--no-deps` prevents its package metadata
from replacing these versions.

Set `LIBERO_CONFIG_PATH` if the environment should not write its default
configuration under the home directory.

PyTorch 2.6 and newer default `torch.load()` to `weights_only=True`, while
LIBERO initialization states contain NumPy objects. For a manual evaluation,
allow loading these trusted benchmark files:

```bash
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
```

The 8-GPU launcher sets this variable automatically.

## LIBERO-Plus

Create another Python 3.11.8 environment from `requirements-eval.txt`, install
LIBERO-Plus at revision
`4976dc30028e805ff8094b55501d532c48fec182`, and apply:

```bash
python3.11 -m venv .venv-libero-plus
source .venv-libero-plus/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-eval.txt
git clone https://github.com/sylvestf/LIBERO-plus.git
cd LIBERO-plus
git checkout 4976dc30028e805ff8094b55501d532c48fec182
git apply --check /path/to/SLIM/patches/libero-plus-mujoco332.patch
git apply /path/to/SLIM/patches/libero-plus-mujoco332.patch
pip install -e . --no-deps
cd /path/to/SLIM
pip install -e . --no-deps
```

Do not install the two environment repositories into the same virtual
environment; both expose the `libero` Python package.

For category-level reports, set:

```bash
export LIBERO_PLUS_CLASSIFICATION=/path/to/LIBERO-plus/libero/libero/benchmark/task_classification.json
```

The 8-GPU evaluation launcher accepts these environment paths without
installing either simulator into the other environment:

```bash
export SLIM_LIBERO_HOME=/path/to/LIBERO
export SLIM_PLUS_HOME=/path/to/LIBERO-plus
export SLIM_LIBERO_PYTHON=/path/to/libero-env/bin/python
export SLIM_PLUS_PYTHON=/path/to/libero-plus-env/bin/python
```

The launcher creates separate LIBERO configuration directories under the
evaluation output root, so the standard and Plus checkouts never share BDDL,
asset, or initialization-state paths. Set `EVAL_PHASE=standard` or
`EVAL_PHASE=plus` to rerun only one phase; the default is `all`.

Verify both evaluation environments before launching:

```bash
python - <<'PY'
import mujoco
import numpy
import robosuite
import torch

assert mujoco.__version__ == "3.3.2"
assert numpy.__version__ == "1.26.4"
assert robosuite.__version__ == "1.4.0"
assert torch.__version__.startswith("2.7.1")
print("evaluation environment is ready")
PY
```
