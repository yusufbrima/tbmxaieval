# TB CXR Evaluation

Run tuberculosis (TB) scoring on frontal chest radiographs with RAD-DINO and ConvNeXt-T. The project provides a CSV batch runner, an HTTP API, and a Python API for local research evaluation.

## Quick start

If you need a copy of the repository, clone it and enter the project directory.

```bash
git clone https://github.com/yusufbrima/tbmxaieval.git
cd tbmxaieval
```

Choose one of the following options for CPU inference on Linux. For macOS, CUDA, and offline setup, see the [installation guide](docs/installation.md).

### uv

Use uv to install Python 3.12, create the environment, and install the dependencies.

```bash
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi

uv python install 3.12 --no-bin
uv venv --python 3.12 --managed-python
uv pip install --python .venv/bin/python --torch-backend cpu -r requirements.txt
source .venv/bin/activate
```

Continue to [Model weights](#model-weights).

### venv

With Python 3.12 and its `venv` module available, create and activate a virtual environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Continue to [Install dependencies](#install-dependencies).

### Conda

With Conda installed and initialized for your shell, create and activate an environment. See the [Conda installation guide](https://docs.conda.io/projects/conda/en/latest/user-guide/install/index.html) for setup.

```bash
conda create --name tbmxaieval --override-channels -c conda-forge python=3.12 pip
conda activate tbmxaieval
```

Continue to [Install dependencies](#install-dependencies).

### Install dependencies

Run these commands in the activated venv or Conda environment.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu \
  'torch==2.14.1+cpu' 'torchvision==0.29.1+cpu'
python -m pip install -r requirements.txt
```

Continue to [Model weights](#model-weights).

## Model weights

Contact the repository maintainer to request the weights archive and its checksum. Place `tbmxaieval-weights-v1.0.0.tar` and `tbmxaieval-weights-v1.0.0.tar.sha256` in the project directory. Verify the archive and extract both checkpoints. If your Linux system lacks `shasum`, use `sha256sum -c` in place of `shasum -a 256 -c`.

```bash
shasum -a 256 -c tbmxaieval-weights-v1.0.0.tar.sha256 && \
  tar -xf tbmxaieval-weights-v1.0.0.tar \
    models/rad-dino.safetensors models/convnext-t.safetensors
```

Run the smoke test in your activated environment.

```bash
python smoke_test.py
```

The smoke test checks that both models load and score input images.

## Usage

Input is one frontal chest radiograph per file. Supported formats are PNG, JPEG, TIFF, and single-frame monochrome DICOM. Compressed DICOM requires a decoder for the file's transfer syntax. Images are limited to 64 MiB and 25 million pixels.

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

| Model ID | Model |
| --- | --- |
| `rad-dino` | Fine-tuned RAD-DINO ViT-B/14 |
| `convnext-t` | Fine-tuned ConvNeXt-T with MIMIC-CXR pretraining |

Each model uses a frozen validation threshold. See [the model manifest](models/manifest.json) for exact thresholds, checkpoint provenance, and checksums.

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
