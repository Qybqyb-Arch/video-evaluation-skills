"""Replay the bundled GPU request and verify the first forward's Block 17."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Directory for the converted input, PDF and HTML")
    output = parser.parse_args().output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    scripts = Path(__file__).resolve().parent
    sample = scripts.parent / "assets" / "example"
    probe = sample / "probe-15215438.json"
    stage = sample / "stage-run-15215438.json"
    forward = output / "forward-15215438.json"
    pdf = output / "report-15215438.pdf"
    commands = (
        ("convert_probe_to_forward.py", probe, forward),
        ("report.py", forward, pdf, "--mode", "full", "--stage-run", stage, "--peak-memory-unit", "MiB"),
        ("verify_block.py", probe, pdf, "1", "17"),
    )
    for script, *args in commands:
        subprocess.run([sys.executable, "-B", "-X", "utf8", scripts / script, *args], check=True)
    print(pdf)


if __name__ == "__main__":
    main()
