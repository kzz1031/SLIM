# Environments

## Training

Use Python 3.12 and CUDA 12.4:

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

Use a separate Python 3.11 environment:

```bash
python3.11 -m venv .venv-libero
source .venv-libero/bin/activate
pip install -r requirements-eval.txt
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
cd LIBERO
git checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01
git apply /path/to/SLIM/patches/libero-noninteractive.patch
pip install -e .
cd /path/to/SLIM
pip install -e . --no-deps
```

Set `LIBERO_CONFIG_PATH` if the environment should not write its default
configuration under the home directory.

## LIBERO-Plus

Create another Python 3.11 environment from `requirements-eval.txt`, install
LIBERO-Plus at revision
`4976dc30028e805ff8094b55501d532c48fec182`, and apply:

```bash
git clone https://github.com/sylvestf/LIBERO-plus.git
cd LIBERO-plus
git checkout 4976dc30028e805ff8094b55501d532c48fec182
git apply /path/to/SLIM/patches/libero-plus-mujoco332.patch
pip install -e .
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
