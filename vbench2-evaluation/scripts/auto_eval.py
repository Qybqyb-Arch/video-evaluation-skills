"""Score a planned standard run, one dimension at a time, on the selected execution host."""
import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

from aggregate import planned_groups, audit
from make_tasks import atomic_json, load_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workdir", "--root", default=os.environ.get("VBENCH2_ROOT", "."))
    ap.add_argument("--subset-dir", default="vbench2_eval")
    ap.add_argument("--scope")
    ap.add_argument("--repo")
    ap.add_argument("--python")
    ap.add_argument("--cache-dir")
    ap.add_argument("--gpus", "--gpu-pool")
    ap.add_argument("--model")
    ap.add_argument("--source-commit")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    root = Path(a.workdir).resolve()
    path = Path(a.scope or root / a.subset_dir / "scope.json").resolve()
    scope = load_json(path)
    work = path.parent
    scripts = Path(__file__).resolve().parent
    meta = work / scope["meta_file"]
    groups = planned_groups(load_json(meta))
    if list(groups) != scope["dimensions"]:
        ap.error("Scope and metadata select different dimensions")
    failed = []
    for dim, prompts in groups.items():
        folder = work / scope["videos_dir"] / dim
        dest = work / scope["out_subdir"] / dim
        expected = {n for names in prompts.values() for n in names}
        files = list(folder.iterdir()) if folder.is_dir() else []
        present = {p.name for p in files if p.is_file() and p.stat().st_size > 0}
        missing = expected - present
        extras = {p.name for p in files} - expected
        print(f"{dim}: {len(expected)-len(missing)}/{len(expected)} input videos, {len(extras)} extra entries", flush=True)
        if a.dry_run:
            continue
        if dim == "Diversity" and any(len(names) < 2 for names in prompts.values()):
            print("Diversity needs two samples per prompt. Keeping the requested single generation.")
            failed.append(dim)
            continue
        if missing or extras:
            print(f"Check input directory: {folder}. Example: {min(missing or extras)}")
            failed.append(dim)
            continue
        fingerprint = hashlib.sha256()
        for file in sorted(files):
            stat = file.stat()
            fingerprint.update(f"{file.name}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode("utf-8"))
        identity = {"inputs": fingerprint.hexdigest(), "source_commit": a.source_commit, "model": a.model,
                    "config": scope["config"], "repo": a.repo or os.environ.get("VBENCH2_REPO"),
                    "cache": a.cache_dir or os.environ.get("VBENCH2_CACHE_DIR"),
                    "meta": hashlib.sha256(meta.read_bytes()).hexdigest()}
        receipt = dest / "run_identity.json"
        if receipt.exists() and load_json(receipt) != identity:
            print(f"Inputs or scoring configuration changed. Start a fresh run: {dest}")
            failed.append(dim)
            continue
        if receipt.exists() and audit(dest, dim, prompts)["status"] == "ok":
            print(f"Reusing verified result: {dest}")
            continue
        if not receipt.exists() and list(dest.glob("*_eval_results.json")):
            print(f"Existing external scores: audit with aggregate.py or choose a new output directory: {dest}")
            failed.append(dim)
            continue
        atomic_json(receipt, identity)
        cmd = [sys.executable, str(scripts / "run_dim.py"), "--root", str(root), "--dim", dim,
               "--videos-path", str(folder), "--output-path", str(dest), "--meta", str(meta)]
        for key in ("repo", "python", "cache_dir", "gpus"):
            if getattr(a, key):
                cmd.extend(["--" + key.replace("_", "-"), getattr(a, key)])
        if subprocess.run(cmd).returncode:
            failed.append(dim)
    if a.dry_run:
        return 0
    cmd = [sys.executable, str(scripts / "aggregate.py"), "--scope", str(path)]
    for key in ("model", "source_commit"):
        if getattr(a, key):
            cmd.extend(["--" + key.replace("_", "-"), getattr(a, key)])
    if failed:
        cmd.extend(["--unavailable", *failed])
    code = subprocess.run(cmd).returncode
    if failed:
        print("Input or scorer failure: " + ", ".join(failed))
    return code or int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
