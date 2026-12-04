# TB CXR Evaluation

Run tuberculosis (TB) scoring on frontal chest radiographs with RAD-DINO and ConvNeXt-T. The project provides a CSV batch runner, an HTTP API, and a Python API for local research evaluation.

## Model weights

Contact the repository maintainer to request the model weights and checksum. Follow the [checkpoint setup instructions](docs/installation.md#model-weights) to verify and extract the files.

## Installation

Use Python 3.12 and follow the [installation guide](docs/installation.md) for your platform.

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
