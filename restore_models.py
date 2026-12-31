"""Restore original model bundles from compressed parts; verify each checksum."""
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for model in json.loads((ROOT / "models/manifest.json").read_text()):
    destination = ROOT / model["file"]
    compressed = b"".join(part.read_bytes() for part in sorted((ROOT / model["parts"]).glob("*.part")))
    original = gzip.decompress(compressed)
    if hashlib.sha256(original).hexdigest() != model["sha256"]:
        raise RuntimeError(f"Checksum mismatch: {destination}")
    temporary = destination.with_suffix(".tmp")
    temporary.write_bytes(original)
    temporary.replace(destination)
    print(f"Restored {destination.relative_to(ROOT)}")
