#!/usr/bin/env python3
"""Recreate the container WITHOUT probe mounts (uses the same preserved config)."""
import argparse, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from apply_probe import DEFAULT_CONFIG, build, load_cfg

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    cfg = load_cfg(parser.parse_args().config)
    args = build(cfg, with_probe=False)
    subprocess.run(["docker", "rm", "-f", cfg["CONTAINER"]], check=False,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(args, check=True)
    print("restored", cfg["CONTAINER"], "without probe mounts")
