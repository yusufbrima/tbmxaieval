"""Offline inference for the two Stop TB evaluation checkpoints."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from safetensors.torch import load_file
from torch import Tensor, nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
MAX_BYTES = 64 * 1024 * 1024
MAX_PIXELS = 25_000_000


class InputError(ValueError):
    """An input problem that can be reported without exposing file metadata."""


def check_dimensions(width: int, height: int) -> None:
    if min(width, height) < 1 or width * height > MAX_PIXELS:
        raise InputError("invalid or oversized image dimensions")


def dicom_image(data: bytes) -> Image.Image:
    import pydicom

    try:
        dataset = pydicom.dcmread(io.BytesIO(data))
        check_dimensions(int(dataset.Columns), int(dataset.Rows))
        photometric = dataset.PhotometricInterpretation
        if (
            int(getattr(dataset, "NumberOfFrames", 1)) != 1
            or int(dataset.SamplesPerPixel) != 1
            or photometric not in {"MONOCHROME1", "MONOCHROME2"}
        ):
            raise InputError("expected a single-frame monochrome DICOM")
        pixels = dataset.pixel_array.astype(np.float32)
        pixels = pixels * float(getattr(dataset, "RescaleSlope", 1)) + float(
            getattr(dataset, "RescaleIntercept", 0)
        )
        if pixels.ndim != 2 or not np.isfinite(pixels).all():
            raise InputError("invalid DICOM pixel data")
    except InputError:
        raise
    except (AttributeError, OSError, ValueError, RuntimeError, NotImplementedError) as exc:
        raise InputError("could not decode DICOM; check the transfer syntax and decoder") from exc
    pixels = (pixels - pixels.min()) / max(float(pixels.max() - pixels.min()), 1e-6)
    if photometric == "MONOCHROME1":
        pixels = 1.0 - pixels
    return Image.fromarray((pixels * 255).astype(np.uint8))


def decode_image(data: bytes, *, dicom: bool = False) -> Image.Image:
    if not data or len(data) > MAX_BYTES:
        raise InputError("empty image or file larger than 64 MiB")
    if dicom or data[128:132] == b"DICM":
        return dicom_image(data)
    try:
        with Image.open(io.BytesIO(data), formats=["PNG", "JPEG", "TIFF"]) as image:
            check_dimensions(*image.size)
            if getattr(image, "n_frames", 1) != 1:
                raise InputError("expected a single-frame image")
            return image.convert("L")
    except InputError:
        raise
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError, ValueError) as exc:
        raise InputError("could not decode a PNG, JPEG, TIFF or DICOM image") from exc


def file_image(path: Path) -> Image.Image:
    try:
        with path.open("rb") as stream:
            return decode_image(stream.read(MAX_BYTES + 1), dicom=path.suffix.lower() == ".dcm")
    except OSError as exc:
        raise InputError("could not read image file") from exc


def prepare_image(image: Image.Image, spec: dict) -> Tensor:
    # Matches ImageCache.resize and the evaluation transform in the training repository.
    scale = spec["cache_short_side"] / min(image.size)
    if scale < 1:
        image = image.resize(
            tuple(max(1, round(length * scale)) for length in image.size), Image.Resampling.BILINEAR
        )
    size = spec["image_size"]
    image = image.resize((size, size), Image.Resampling.BILINEAR)
    pixels = torch.from_numpy(np.array(image, dtype=np.uint8)).to(torch.float32)
    return pixels.unsqueeze(0).mul_(1 / 255).sub_(spec["image_mean"]).div_(spec["image_std"])


class CXRModel(nn.Module):
    def __init__(self, spec: dict) -> None:
        super().__init__()
        self.architecture = spec["architecture"]
        self.image_mean = spec["image_mean"]
        self.image_std = spec["image_std"]
        if self.architecture == "convnext_tiny":
            import timm

            self.backbone = timm.create_model(
                "convnext_tiny", pretrained=False, num_classes=0, in_chans=1
            )
            features = self.backbone.num_features
        elif self.architecture == "rad_dino":
            from transformers import Dinov2Config, Dinov2Model

            config = Dinov2Config.from_dict(spec["backbone_config"])
            self.backbone = Dinov2Model(config)
            self.encoder_size = spec["encoder_size"]
            self.register_buffer(
                "encoder_mean",
                torch.tensor(spec["encoder_mean"]).view(1, 3, 1, 1),
                persistent=False,
            )
            self.register_buffer(
                "encoder_std", torch.tensor(spec["encoder_std"]).view(1, 3, 1, 1), persistent=False
            )
            features = config.hidden_size
        else:
            raise ValueError(f"Unknown architecture: {self.architecture}")
        self.head = nn.Sequential(nn.Linear(features, 2))

    def forward(self, image: Tensor) -> Tensor:
        if self.architecture == "rad_dino":
            image = (image * self.image_std + self.image_mean).clamp(0, 1)
            image = F.interpolate(
                image,
                size=(self.encoder_size, self.encoder_size),
                mode="bilinear",
                align_corners=False,
            )
            rgb = (image.repeat(1, 3, 1, 1) - self.encoder_mean) / self.encoder_std
            return self.head(self.backbone(pixel_values=rgb).pooler_output)
        return self.head(self.backbone(image))


class Evaluator:
    """Load verified local weights once and score single frontal radiographs."""

    def __init__(self, device: str = "cpu", models_dir: Path = ROOT / "models") -> None:
        self.device = torch.device(device)
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError("device must be cpu or cuda")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable in this environment")
        manifest = json.loads((models_dir / "manifest.json").read_text())
        self.version = manifest["version"]
        self.specs = manifest["models"]
        self.models: dict[str, CXRModel] = {}
        for name, spec in self.specs.items():
            weights = models_dir / spec["filename"]
            with weights.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != spec["sha256"]:
                    raise ValueError(f"checkpoint checksum mismatch for {name}")
            model = CXRModel(spec)
            model.load_state_dict(load_file(str(weights), device="cpu"), strict=True)
            self.models[name] = model.to(self.device).eval()

    def model_ids(self, model: str) -> list[str]:
        if model == "all":
            return list(self.models)
        if model not in self.models:
            raise InputError("unknown model; use all, rad-dino or convnext-t")
        return [model]

    def describe(self) -> dict:
        return {
            "version": self.version,
            "device": str(self.device),
            "models": [
                {
                    "model_id": name,
                    "development_cohort": spec["development_cohort"],
                    "training_seed": spec["training_seed"],
                    "threshold": spec["threshold"],
                }
                for name, spec in self.specs.items()
            ],
        }

    @torch.inference_mode()
    def predict(self, image: Image.Image, model: str = "all") -> list[dict]:
        results = []
        for name in self.model_ids(model):
            spec = self.specs[name]
            tensor = prepare_image(image, spec).unsqueeze(0).to(self.device)
            logits = self.models[name](tensor).float().cpu()
            score = float(logits.softmax(dim=1)[0, 1])
            if not np.isfinite(score):
                raise RuntimeError(f"Non-finite model score: {name}")
            threshold = spec["threshold"]
            results.append(
                {
                    "model_id": name,
                    "version": self.version,
                    "tb_score": score,
                    "cad_score_0_100": 100 * score,
                    "threshold": threshold,
                    "flagged_tb": score >= threshold,
                }
            )
        return results
