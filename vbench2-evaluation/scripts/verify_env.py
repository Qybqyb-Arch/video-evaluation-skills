"""Check imports, accelerator visibility and video decoding tools in the scoring interpreter."""
import argparse
import importlib
import os
import shutil
import sys
from pathlib import Path

from make_tasks import DIM_ORDER


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--dimensions", nargs="+", choices=DIM_ORDER, default=DIM_ORDER)
    a = ap.parse_args()
    repo = Path(a.repo).expanduser().resolve()
    cache = Path(a.cache).expanduser().resolve()
    if not (repo / "evaluate.py").is_file():
        ap.error("Choose the VBench-2.0 directory containing evaluate.py")
    os.environ["VBENCH2_CACHE_DIR"] = str(cache)
    vendor = repo / "vbench2" / "third_party"
    sys.path[:0] = list(map(str, [repo, vendor, vendor / "LLaVA_NeXT", vendor / "Instance_detector", vendor / "YOLO-World"]))
    os.chdir(repo)
    import torch
    print(f"Python {sys.version.split()[0]}, torch {torch.__version__}, CUDA API devices {torch.cuda.device_count()}")
    print(f"Cache {cache}, ffmpeg {shutil.which('ffmpeg')}, ffprobe {shutil.which('ffprobe')}")
    ok = torch.cuda.is_available()
    for dim in a.dimensions:
        try:
            importlib.import_module("vbench2." + dim.lower().replace("-", "_"))
            print("IMPORT OK", dim)
        except Exception as exc:
            print("IMPORT FAILED", dim, str(exc))
            ok = False
    return int(not ok)


if __name__ == "__main__":
    raise SystemExit(main())
