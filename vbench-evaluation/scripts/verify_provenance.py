"""Verify generated files against the device and digest recorded at submission."""
import argparse
import hashlib
import json
from pathlib import Path


def verify(manifest, base, expected_device):
    seen = set()
    devices = set()
    errors = []
    for line, raw in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
            name = row["video"]
            path = (base / name).resolve()
            if path in seen or not path.is_relative_to(base.resolve()):
                raise ValueError("duplicate or outside video root")
            seen.add(path)
            if row.get("status") != "succeeded" or not row.get("task_id"):
                raise ValueError("missing completed generation job")
            device = (row.get("generation_device") or {}).get("id")
            if not device or (expected_device and device != expected_device):
                raise ValueError("unknown or unexpected generation device")
            devices.add(device)
            if not path.stat().st_size or path.stat().st_size != row.get("bytes"):
                raise ValueError("size mismatch")
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != row.get("sha256"):
                raise ValueError("sha256 mismatch")
        except (KeyError, TypeError, ValueError, OSError, AttributeError) as exc:
            errors.append(f"line {line}: {exc}")
    if not seen:
        errors.append("empty manifest")
    return {"manifest": str(manifest), "files": len(seen), "devices": sorted(devices), "errors": errors}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, help="base for manifest-relative paths")
    parser.add_argument("--device-name", help="expected generation_device.id")
    args = parser.parse_args()
    result = verify(args.manifest, args.video_root or args.manifest.parent, args.device_name)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(int(bool(result["errors"])))
