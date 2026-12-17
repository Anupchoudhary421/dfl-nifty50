"""Reconstruct the original forecast NPZ from transport-size chunks."""
import hashlib
import json
from pathlib import Path

directory = Path(__file__).resolve().parents[1] / "results" / "series"
manifest = json.loads((directory / "predictions_main.manifest.json").read_text())
target = directory / manifest["file"]
if target.exists():
    if hashlib.sha256(target.read_bytes()).hexdigest() != manifest["sha256"]:
        raise SystemExit("Existing forecast archive does not match the manifest; refusing to overwrite.")
    print("Original forecast archive already verified.")
else:
    chunks = []
    for entry in manifest["parts"]:
        data = (directory / entry["name"]).read_bytes()
        if len(data) != entry["size"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise SystemExit(f"Invalid forecast chunk: {entry['name']}")
        chunks.append(data)
    data = b"".join(chunks)
    if len(data) != manifest["size"] or hashlib.sha256(data).hexdigest() != manifest["sha256"]:
        raise SystemExit("Reconstructed archive failed verification.")
    target.write_bytes(data)
    print(f"Restored and verified {target.name}")
