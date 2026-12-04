# TB CXR Evaluation

Run tuberculosis (TB) scoring on frontal chest radiographs with RAD-DINO and ConvNeXt-T. The project provides a CSV batch runner, an HTTP API, and a Python API for local research evaluation.

## Model weights

Contact the repository maintainer to request the model weights and checksum. After you receive `tbmxaieval-weights-v1.0.0.tar` and `tbmxaieval-weights-v1.0.0.tar.sha256`, place both files in the project directory.

Verify the archive and extract the two checkpoints. On macOS, use `shasum -a 256 -c tbmxaieval-weights-v1.0.0.tar.sha256` for the verification step.

```bash
sha256sum -c tbmxaieval-weights-v1.0.0.tar.sha256
tar -xf tbmxaieval-weights-v1.0.0.tar \
  models/rad-dino.safetensors models/convnext-t.safetensors
```

The loader verifies both checkpoints against [the model manifest](models/manifest.json) at startup.

## Installation

Use Python 3.12.

### Linux CPU

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 torchvision==0.29.1
python -m pip install -r requirements.txt
```

### macOS (Apple Silicon)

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

### NVIDIA GPU (CUDA 12.6)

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

### Offline installation

For offline installation, provide a wheelhouse built for the target system and run `python -m pip install --no-index --find-links /path/to/wheelhouse -r requirements.txt`.

## Usage

Input is one frontal chest radiograph per file. Supported formats are PNG, JPEG, TIFF, and single-frame monochrome DICOM. Compressed DICOM requires a decoder for the file's transfer syntax. Images are limited to 64 MiB and 25 million pixels.

Commands use CPU by default. With a compatible CUDA installation, select a GPU by passing `--device cuda:0` before the subcommand.

### Batch inference

Create an input CSV with an image identifier and a path. Paths can be absolute or relative to the CSV.

```csv
image_id,path
case-001,cxr/001.dcm
case-002,cxr/002.png
```

```bash
python app.py batch --manifest images.csv --output predictions.csv
```

The output contains one row per image and model. Use `--model rad-dino` or `--model convnext-t` to run a single model. Use a new output filename for each run. Input errors produce error rows, and the command exits with status 1 after finishing the batch.

### HTTP API

```bash
python app.py serve
```

The server listens on `127.0.0.1:8080` by default.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/healthz` | Check readiness. |
| GET | `/v1/models` | List models and thresholds. |
| POST | `/v1/predict` | Score one image supplied as raw bytes. |

```bash
curl -fsS -H 'Content-Type: application/dicom' \
  --data-binary @cxr/001.dcm \
  'http://127.0.0.1:8080/v1/predict?model=all'
```

The optional `model` parameter accepts `all`, `rad-dino`, or `convnext-t`. The response contains a `predictions` array with one result per selected model.

### Python API

```python
from pathlib import Path

from inference import Evaluator, file_image

evaluator = Evaluator()
predictions = evaluator.predict(file_image(Path("cxr/001.dcm")), model="all")
```

## Models and outputs

| Model ID | Pretraining | Fine-tuning | TB threshold |
| --- | --- | --- | --- |
| `rad-dino` | Microsoft RAD-DINO ViT-B/14 | Shenzhen, encoder learning rate 10⁻⁵ | 0.7859664559364319 |
| `convnext-t` | Supervised MIMIC-CXR pretraining | Shenzhen | 0.2747403681278229 |

Both checkpoints use training seed 1 and the same patient-level split. Each frozen threshold is the highest score reaching 90% sensitivity on the Shenzhen validation set. See [the model manifest](models/manifest.json) for provenance and checksums.

| Field | Description |
| --- | --- |
| `model_id`, `version` | Model and bundle version identifiers. |
| `tb_score` | Uncalibrated TB-class softmax score on a 0–1 scale. |
| `cad_score_0_100` | TB score rescaled to 0–100. |
| `threshold` | Frozen model threshold on the 0–1 scale. |
| `flagged_tb` | Whether the TB score reaches the threshold. |

## Testing

Run `python smoke_test.py` to check model loading, image decoding, and batch inference. Add `--http` to exercise the loopback API.

## License

See [LICENSE](LICENSE) for the code and [LICENSE-RAD-DINO](LICENSE-RAD-DINO) for the upstream RAD-DINO license.

For distribution of the MIMIC-CXR–pretrained ConvNeXt-T checkpoint, check the applicable data-use terms.
