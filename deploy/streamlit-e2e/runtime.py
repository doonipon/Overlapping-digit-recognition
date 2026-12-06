"""E2-E CPU baseline using the existing P06-A/B contracts."""

import hashlib
import io
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from PIL import Image
import torch

from overlap_digits.inference import InferenceError, InferenceSession, MAPPING_VERSION, predict_request
from overlap_digits.models import CapsNet
from overlap_digits.predict import _read_real_config
from overlap_digits.preprocessing import PreprocessingConfig, preprocess_image

WEIGHTS_FILE = "e2e-inference-only.pt"
CONFIG_FILE = "locked-preprocessing-real-v2.json"
ORIGINAL_SHA = "6f22e811455e6ff96898a66547443d50a4ff0798ed7b3b1a2a05abf91b4e3166"
WEIGHTS_SHA = "1ad0db7a7cd485e7d462483d4118c69a498916ffb1ad9ae739bb2121ed29fb3f"
CONFIG_SHA = "08e87cb3f00d3b2694dc888c079bc372f60115986d156dbd4a370dd30a0f9430"
RUN_ID = "e2e-120k-run01"
EPOCH = 25


class TrialError(ValueError):
    """An input or artifact cannot be used."""


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def validate_upload(payload):
    if not payload or len(payload) > 10 * 1024**2:
        raise TrialError("Ảnh trống hoặc vượt giới hạn 10 MiB.")
    try:
        with Image.open(io.BytesIO(payload)) as image:
            if image.format not in ("PNG", "JPEG") or getattr(image, "n_frames", 1) != 1:
                raise TrialError("Chỉ chấp nhận PNG/JPEG một frame.")
            if image.width * image.height > 16_000_000:
                raise TrialError("Ảnh vượt giới hạn 16 triệu pixel.")
            image.verify()
    except TrialError:
        raise
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise TrialError("Ảnh hỏng hoặc không phải PNG/JPEG hợp lệ.") from None


class E2EResource:
    def __init__(self, session, config):
        self.session = session
        self.config = config
        self.lock = Lock()

    def predict(self, payload):
        with self.lock:
            validate_upload(payload)
            try:
                with Image.open(io.BytesIO(payload)) as image:
                    image.load()
                    tensor = preprocess_image(image, self.config)
                response = predict_request(self.session, tensor.unsqueeze(0), input_mode="tensor")
                if response["status"] != "ok":
                    raise TrialError("Không thể nhận diện ảnh này.")
            except (OSError, ValueError, TypeError, RuntimeError, InferenceError):
                raise TrialError("Không thể nhận diện ảnh này.") from None
        prediction = response["prediction"]
        return {
            "labels": list(prediction["labels"]),
            "digit_count": len(prediction["labels"]),
            "image_sha256": hashlib.sha256(payload).hexdigest(),
        }


def load_resource(weights, config):
    if sha256(weights) != WEIGHTS_SHA or sha256(config) != CONFIG_SHA:
        raise TrialError("Checkpoint or preprocessing checksum mismatch")
    payload = torch.load(weights, weights_only=True, map_location="cpu")
    identity = {key: value for key, value in payload.items() if key != "state_dict"}
    if identity != {
        "schema": "e2e-weights-v1",
        "run_id": RUN_ID,
        "epoch": EPOCH,
        "best_epoch": EPOCH,
        "source_sha256": ORIGINAL_SHA,
        "mapping_version": MAPPING_VERSION,
    }:
        raise TrialError("Unexpected E2-E checkpoint identity")
    torch.set_num_threads(2)
    model = CapsNet().to(device="cpu", dtype=torch.float32)
    model.load_state_dict(payload["state_dict"], strict=True)
    preprocessor = PreprocessingConfig(**_read_real_config(str(config)))
    return E2EResource(InferenceSession(model, run_id=RUN_ID), preprocessor)


def load_private_resource(repo, revision, token):
    if not repo or not token or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise TrialError("Private artifact source requires an exact revision and read token")
    from huggingface_hub import HfApi, hf_hub_download

    info = HfApi().model_info(repo, revision=revision, token=token)
    if info.private is not True or info.sha != revision:
        raise TrialError("Artifact source must be private and match its pinned revision")
    with TemporaryDirectory(prefix="e2e-model-") as temp:
        weights, config = (
            hf_hub_download(repo, filename, revision=revision, token=token, local_dir=temp)
            for filename in (WEIGHTS_FILE, CONFIG_FILE)
        )
        return load_resource(weights, config)
