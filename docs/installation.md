# Installation

Use Python 3.12 and run these commands from the project directory.

## Model weights

Contact the repository maintainer to request the model weights and checksum. Place `tbmxaieval-weights-v1.0.0.tar` and `tbmxaieval-weights-v1.0.0.tar.sha256` in the project directory.

Verify the archive and extract the two checkpoints. On macOS, use `shasum -a 256 -c tbmxaieval-weights-v1.0.0.tar.sha256` for the verification step.

```bash
sha256sum -c tbmxaieval-weights-v1.0.0.tar.sha256
tar -xf tbmxaieval-weights-v1.0.0.tar \
  models/rad-dino.safetensors models/convnext-t.safetensors
```

The loader verifies both checkpoints against [the model manifest](../models/manifest.json) at startup.

## Linux CPU

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 torchvision==0.29.1
python -m pip install -r requirements.txt
```

## macOS (Apple Silicon)

Use macOS 14 or newer and native ARM64 Python 3.12. In the first command below, look for `arm64` and macOS version 14 or later. If Python reports `x86_64` on an Apple Silicon Mac, open a native terminal and use an ARM64 Python installation to create the new environment. The [pinned PyTorch wheel](https://pypi.org/project/torch/2.14.1/#files) is available for macOS ARM64. For an Intel Mac, run the pinned environment on a Linux host.

```bash
python3.12 -c 'import platform; print(platform.machine(), platform.mac_ver()[0])'
python3.12 -m venv .venv-macos
source .venv-macos/bin/activate
python -m pip install --upgrade pip
python -m pip install --index-url https://pypi.org/simple -r requirements.txt
python smoke_test.py
```

These commands run inference on the Mac's CPU.

## NVIDIA GPU (CUDA 12.6)

Use an NVIDIA GPU and a [driver compatible with CUDA 12.6](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-toolkit-release-notes/index.html#cuda-driver). Run `nvidia-smi` to check that the host can see the GPU.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu126 \
  'torch==2.14.1+cu126' 'torchvision==0.29.1+cu126'
python -m pip install -r requirements.txt
python -c 'import torch; print(torch.version.cuda, torch.cuda.get_device_name(0))'
```

Select the GPU before the subcommand:

```bash
python app.py --device cuda:0 serve
python app.py --device cuda:0 batch --manifest images.csv --output predictions.csv
```

## Offline installation

For offline installation, provide a wheelhouse built for the target system and run `python -m pip install --no-index --find-links /path/to/wheelhouse -r requirements.txt`.
