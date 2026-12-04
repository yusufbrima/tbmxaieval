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

The [pinned PyTorch wheels](https://pypi.org/project/torch/2.14.1/#files) require macOS 14 or newer and native ARM64 Python 3.12. To check the interpreter used by pip, run:

```bash
python -c 'import platform, sys; print(platform.machine(), platform.mac_ver()[0], sys.version.split()[0], sys.executable)'
```

If pip only lists PyTorch 2.2.x and the check prints `x86_64`, pip is using Intel Python. On Apple Silicon, use a native ARM64 interpreter to create a fresh environment. For example, with [native Homebrew](https://docs.brew.sh/Installation.html) installed at its default Apple Silicon prefix:

```bash
arch -arm64 /opt/homebrew/bin/brew install python@3.12

mac_python=/opt/homebrew/bin/python3.12
mac_venv="$HOME/.venvs/tbmxaieval-arm64"
arch -arm64 "$mac_python" -c 'import platform, sys; assert platform.machine() == "arm64" and sys.version_info[:2] == (3, 12) and int(platform.mac_ver()[0].split(".")[0]) >= 14, "Requires ARM64 Python 3.12 on macOS 14 or newer"' && \
  arch -arm64 "$mac_python" -m venv "$mac_venv" && \
  arch -arm64 "$mac_venv/bin/python" -m pip --isolated install --upgrade pip && \
  arch -arm64 "$mac_venv/bin/python" -m pip --isolated install --index-url https://pypi.org/simple -r requirements.txt && \
  arch -arm64 "$mac_venv/bin/python" smoke_test.py
```

A different native ARM64 Python 3.12 distribution can be used by setting `mac_python` to its executable. These commands run inference on the Mac's CPU. For Intel Macs or older macOS, use the [Linux environment](#linux-cpu).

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
