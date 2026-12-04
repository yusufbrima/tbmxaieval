"""Check both models, DICOM polarity, batch error handling, and optional loopback HTTP."""

from __future__ import annotations

import argparse
import csv
import http.client
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

import numpy as np
import pydicom
import torch
from app import LocalServer, run_batch
from inference import Evaluator, decode_image
from PIL import Image
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid


def synthetic_images() -> tuple[bytes, bytes]:
    rows, cols = np.indices((280, 384))
    pixels = (((rows // 8 + cols // 13) % 2) * 255).astype(np.uint8)
    png = io.BytesIO()
    Image.fromarray(pixels).save(png, format="PNG")
    sop_id = generate_uid()
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    meta.MediaStorageSOPInstanceUID = sop_id
    dataset = FileDataset(None, {}, file_meta=meta)
    dataset.SOPClassUID = SecondaryCaptureImageStorage
    dataset.SOPInstanceUID = sop_id
    dataset.Rows, dataset.Columns = pixels.shape
    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME1"
    dataset.BitsAllocated = dataset.BitsStored = 8
    dataset.HighBit = 7
    dataset.PixelRepresentation = 0
    dataset.PixelData = (255 - pixels).tobytes()
    dicom = io.BytesIO()
    pydicom.dcmwrite(dicom, dataset, enforce_file_format=True)
    return png.getvalue(), dicom.getvalue()


def check_http(evaluator: Evaluator, png: bytes, dicom: bytes, expected: list[dict]) -> None:
    with LocalServer(("127.0.0.1", 0), evaluator) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=30)

        def request(method, path, body=None, headers=None):
            connection.request(method, path, body=body, headers=headers or {})
            response = connection.getresponse()
            return response.status, json.loads(response.read())

        try:
            assert request("GET", "/healthz")[0] == 200
            assert request("GET", "/v1/models")[1] == evaluator.describe()
            status, body = request("POST", "/v1/predict", png, {"Content-Type": "image/png"})
            assert status == 200 and body == {"predictions": expected}
            status, body = request(
                "POST", "/v1/predict?model=rad-dino", dicom, {"Content-Type": "application/dicom"}
            )
            assert status == 200 and body == {"predictions": expected[:1]}
            assert request("POST", "/v1/predict", b"bad", {"Content-Type": "image/png"})[0] == 400
            assert (
                request("POST", "/v1/predict?model=x", png, {"Content-Type": "image/png"})[0] == 400
            )
        finally:
            connection.close()
            server.shutdown()
            worker.join(timeout=5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--http", action="store_true", help="also open a local test socket")
    args = parser.parse_args()
    torch.set_num_threads(4)
    evaluator = Evaluator()
    png, dicom = synthetic_images()
    image = decode_image(png)
    decoded_dicom = decode_image(dicom, dicom=True)
    np.testing.assert_array_equal(np.asarray(image), np.asarray(decoded_dicom))
    scores = evaluator.predict(image)
    assert scores == evaluator.predict(decoded_dicom)
    assert [score["model_id"] for score in scores] == ["rad-dino", "convnext-t"]
    for row in scores:
        assert 0 <= row["tb_score"] <= 1
        assert row["flagged_tb"] == (row["tb_score"] >= row["threshold"])
    with TemporaryDirectory() as work:
        folder = Path(work)
        (folder / "test.png").write_bytes(png)
        (folder / "test.dcm").write_bytes(dicom)
        manifest = folder / "images.csv"
        output = folder / "predictions.csv"
        manifest.write_text("image_id,path\npng,test.png\ndicom,test.dcm\nmissing,missing.png\n")
        assert run_batch(evaluator, manifest, output, "all") == 1
        with output.open(newline="") as stream:
            results = list(csv.DictReader(stream))
        assert [row["status"] for row in results] == ["ok"] * 4 + ["error"] * 2
        for row, expected in zip(results[:4], scores * 2, strict=True):
            assert row["model_id"] == expected["model_id"]
            assert float(row["tb_score"]) == expected["tb_score"]
    if args.http:
        check_http(evaluator, png, dicom, scores)
    print(
        "Both checkpoints, PNG/DICOM and CSV batch checks passed."
        + (" HTTP checks passed." if args.http else "")
    )


if __name__ == "__main__":
    main()
