"""Load the original Timestral-5M weights used for training and for the base comparison."""

import torch

from experiment import ROOT, fingerprints

MODEL_ID = "mistralai/Timestral-5M"
REVISION = "bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f"
BASE_FILES = {
    "weights_sha256": "7ace108c4987e7f2a99a75a445240019d1d31c2117139d1bd05ffdfd25aca738",
    "config_sha256_lf": "b5f27f61513f8fd1a3aa996f3720d3679cb40bce5bcb08eb3dc320ce726e7c2f",
}
PRETRAINED = {MODEL_ID: {"id": MODEL_ID, "revision": REVISION, **BASE_FILES}}


def base_checkpoint():
    directory = ROOT / "pretrained"
    if fingerprints(directory) != BASE_FILES:
        raise ValueError(f"Pretrained weights or configuration differ from the pinned checkpoint in {directory}")
    return directory


def inference_device(requested=None):
    device = requested or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu.")
    return device
