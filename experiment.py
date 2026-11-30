"""Read experiment records, check weight identities, and publish completed outputs."""

from contextlib import contextmanager
import csv
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fingerprints(directory):
    # Git can translate text-file line endings when a collaborator checks out the model.
    config = (directory / "config.json").read_text(encoding="utf-8").encode()
    with (directory / "model.safetensors").open("rb") as weights:
        digest = hashlib.file_digest(weights, "sha256").hexdigest()
    return {"config_sha256_lf": hashlib.sha256(config).hexdigest(), "weights_sha256": digest}


@contextmanager
def new_output(destination):
    """Publish the complete directory once. A failed attempt leaves the name reusable."""
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}. Choose a new output path.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".working-") as temp:
        stage = Path(temp) / "output"
        stage.mkdir()
        yield stage
        if destination.exists():
            raise FileExistsError(destination)
        stage.rename(destination)


def read_table(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def csv_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def spatial_norm(values):
    dx = 2 * np.pi / values.shape[1]
    return np.sqrt(dx * np.sum(np.abs(values)**2, axis=1))
