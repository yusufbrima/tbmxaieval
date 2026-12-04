"""Loopback HTTP API and CSV batch runner for Stop TB evaluators."""

from __future__ import annotations

import argparse
import csv
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import torch
from inference import MAX_BYTES, Evaluator, InputError, decode_image, file_image

MODELS = ("all", "rad-dino", "convnext-t")
FIELDS = (
    "image_id",
    "model_id",
    "version",
    "tb_score",
    "cad_score_0_100",
    "threshold",
    "flagged_tb",
    "status",
    "error",
)
MEDIA_TYPES = {
    "application/octet-stream",
    "application/dicom",
    "image/png",
    "image/jpeg",
    "image/tiff",
}


class LocalServer(HTTPServer):
    """Serial requests keep memory bounded when scoring large radiographs."""

    def __init__(self, address: tuple[str, int], evaluator: Evaluator) -> None:
        self.evaluator = evaluator
        super().__init__(address, PredictHandler)


class PredictHandler(BaseHTTPRequestHandler):
    server: LocalServer

    def setup(self) -> None:
        self.request.settimeout(20)
        super().setup()

    def log_message(self, format: str, *args: object) -> None:
        """Keep request paths and image identifiers out of default logs."""

    def reply(self, status: HTTPStatus, body: dict) -> None:
        data = json.dumps(body, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path == "/healthz":
            self.reply(HTTPStatus.OK, {"status": "ready", "version": self.server.evaluator.version})
        elif self.path == "/v1/models":
            self.reply(HTTPStatus.OK, self.server.evaluator.describe())
        else:
            self.reply(HTTPStatus.NOT_FOUND, {"error": "unknown endpoint"})

    def do_POST(self) -> None:
        target = urlsplit(self.path)
        if target.path != "/v1/predict":
            self.reply(HTTPStatus.NOT_FOUND, {"error": "unknown endpoint"})
            return
        lengths = self.headers.get_all("Content-Length", [])
        if (
            self.headers.get("Transfer-Encoding") is not None
            or len(lengths) != 1
            or not lengths[0].isascii()
            or not lengths[0].isdecimal()
            or len(lengths[0]) > 12
        ):
            self.reply(HTTPStatus.BAD_REQUEST, {"error": "send one Content-Length header"})
            return
        size = int(lengths[0])
        if size > MAX_BYTES:
            self.reply(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "image exceeds 64 MiB"})
            return
        media_type = self.headers.get_content_type()
        if media_type not in MEDIA_TYPES:
            self.reply(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "send raw image bytes"})
            return
        try:
            query = parse_qs(target.query, keep_blank_values=True, max_num_fields=1)
            if set(query) - {"model"}:
                raise InputError("the only supported query parameter is model")
            model = query.get("model", ["all"])[0]
            self.server.evaluator.model_ids(model)
            data = self.rfile.read(size)
            if len(data) != size:
                raise InputError("request body is incomplete")
            image = decode_image(data, dicom=media_type == "application/dicom")
        except (InputError, ValueError, TimeoutError) as exc:
            message = str(exc) if isinstance(exc, InputError) else "invalid query or request body"
            self.reply(HTTPStatus.BAD_REQUEST, {"error": message})
            return
        try:
            predictions = self.server.evaluator.predict(image, model)
        except RuntimeError:
            self.reply(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "model inference failed"})
            return
        self.reply(HTTPStatus.OK, {"predictions": predictions})


def run_batch(evaluator: Evaluator, manifest: Path, output: Path, model: str) -> int:
    names = evaluator.model_ids(model)
    failed = False
    with manifest.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if not {"image_id", "path"}.issubset(reader.fieldnames or []):
            raise ValueError("the manifest must have image_id and path columns")
        with output.open("x", newline="", encoding="utf-8") as destination:
            writer = csv.DictWriter(destination, fieldnames=FIELDS)
            writer.writeheader()
            for row in reader:
                image_id = row["image_id"] or ""
                try:
                    if not image_id or not row["path"]:
                        raise InputError("image_id and path are required")
                    image = file_image(manifest.parent / row["path"])
                    predictions = evaluator.predict(image, model)
                except (InputError, RuntimeError) as exc:
                    failed = True
                    message = str(exc) if isinstance(exc, InputError) else "model inference failed"
                    for name in names:
                        writer.writerow(
                            {
                                "image_id": image_id,
                                "model_id": name,
                                "version": evaluator.version,
                                "status": "error",
                                "error": message,
                            }
                        )
                    continue
                for prediction in predictions:
                    writer.writerow({"image_id": image_id, "status": "ok", **prediction})
    return int(failed)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="cpu or a CUDA device, e.g. cuda:0")
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads")
    modes = parser.add_subparsers(dest="mode", required=True)
    serve = modes.add_parser("serve", help="run the local HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8080)
    batch = modes.add_parser("batch", help="score a CSV of image_id,path records")
    batch.add_argument("--manifest", type=Path, required=True)
    batch.add_argument("--output", type=Path, required=True)
    batch.add_argument("--model", default="all", choices=MODELS)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be at least one")
    torch.set_num_threads(args.threads)
    try:
        evaluator = Evaluator(args.device)
        if args.mode == "batch":
            return run_batch(evaluator, args.manifest, args.output, args.model)
        with LocalServer((args.host, args.port), evaluator) as server:
            print(
                f"Stop TB evaluation API listening on {args.host}:{server.server_port}", flush=True
            )
            server.serve_forever()
    except KeyboardInterrupt:
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
