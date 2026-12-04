# Stop TB Partnership CXR evaluation

Two frozen chest X-ray models for independent evaluation on the Stop TB Partnership secure server. The bundle runs locally using the included weights and provides a Python API, a loopback HTTP API, and a CSV batch runner.

| Model ID | Checkpoint | TB flag threshold |
| --- | --- | --- |
| `rad-dino` | Microsoft RAD-DINO ViT-B/14, fine-tuned on Shenzhen at encoder learning rate 10⁻⁵, journal run 1 | 0.7859664559364319 |
| `convnext-t` | ConvNeXt-T with supervised MIMIC-CXR pretraining, fine-tuned on Shenzhen, journal run 1 | 0.2747403681278229 |

Both runs used the same fixed patient-level development split. The bundle uses the first frozen seed for each model as the MVP checkpoint. Each threshold is the highest validation score reaching 90% sensitivity on Shenzhen. These thresholds allow a fixed-threshold transfer evaluation. The continuous score also supports ROC and local-threshold analyses. See [the manifest](models/manifest.json) for file checksums and run provenance.

## Install

Use Python 3.12. The commands below set up the CPU runtime. For an offline server, prepare a wheelhouse on a connected machine with the same OS, architecture, and Python version, then install from it with `python -m pip install --no-index --find-links /path/to/wheelhouse -r requirements.txt`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 torchvision==0.29.1
python -m pip install -r requirements.txt
python smoke_test.py
```

The runtime uses local files only. It checks each weight file's SHA-256 digest at startup. It runs in float32 and uses four CPU threads by default. A compatible CUDA PyTorch installation can be selected with `python app.py --device cuda:0 serve`.

## Score radiographs

Supply one frontal chest X-ray per input. The accepted formats are PNG, JPEG, TIFF, and single-frame monochrome DICOM. DICOM files with compressed pixels require a local decoder that supports their transfer syntax. The limits are 64 MiB per file and 25 million pixels. The loader applies the model-specific preprocessing used in the original inference pipeline. Use the original images when available.

### CSV batch runner

Create a CSV whose paths resolve relative to the manifest. Absolute paths also work.

```csv
image_id,path
case-001,cxr/001.dcm
case-002,cxr/002.png
```

```bash
python app.py batch --manifest evaluation.csv --output predictions.csv
```

The output has one row per image and model, in input order. Use `--model rad-dino` or `--model convnext-t` to score just one model. An unreadable input produces an error row and the command exits with status 1 after processing the manifest. Use a new output filename for each run. Input paths stay out of the results CSV.

### HTTP API

```bash
python app.py serve
curl -fsS http://127.0.0.1:8080/healthz
curl -fsS http://127.0.0.1:8080/v1/models
curl -fsS -H 'Content-Type: application/dicom' --data-binary @cxr/001.dcm \
  'http://127.0.0.1:8080/v1/predict?model=all'
```

`POST /v1/predict` takes the raw bytes of one file in a request with a `Content-Length` header. The optional `model` parameter takes `all`, `rad-dino`, or `convnext-t`. A successful response contains a `predictions` array with the same score fields as the CSV. Use `application/octet-stream` for standard files with an identifiable format, or `application/dicom` for DICOM. The listener binds to loopback by default and processes images serially. The service keeps images in memory while scoring and suppresses request logs.

### Python API

```python
from pathlib import Path
from inference import Evaluator, file_image

evaluator = Evaluator()
predictions = evaluator.predict(file_image(Path("cxr/001.dcm")), model="all")
```

| Field | Meaning |
| --- | --- |
| `tb_score` | Uncalibrated TB-class softmax score from 0 to 1. Higher values rank as more suggestive of TB. |
| `cad_score_0_100` | `100 × tb_score`, for evaluation pipelines that use a 0–100 CAD scale. |
| `threshold` | Frozen Shenzhen validation threshold on the 0–1 scale. |
| `flagged_tb` | Whether the TB score reaches the frozen threshold. |
| `model_id`, `version` | Scoring model and bundle version. |

This bundle is for research evaluation of chest X-ray triage scores. Its scores and flags are model outputs for comparison against the evaluation reference standard. It contains weights and code for secure evaluation. The project team should confirm the permitted handoff of the MIMIC-CXR–pretrained ConvNeXt-T checkpoint with its data governance contacts before transfer. Upstream RAD-DINO is distributed under the [MIT license](LICENSE-RAD-DINO).
