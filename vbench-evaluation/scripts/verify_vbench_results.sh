#!/usr/bin/env bash
# Fail loudly if a VBench config did not actually produce valid results for all 16 dims.
set -u
ROOT="${VBENCH_ROOT:-$(pwd)}"
CFG=""; PER_DIM=""
while [ $# -gt 0 ]; do
  case "$1" in
    --root) ROOT="$2"; shift 2 ;;
    --config) CFG="$2"; shift 2 ;;
    --per-dim) PER_DIM="$2"; shift 2 ;;
    -h|--help) echo "usage: $0 --root DIR --config CFG --per-dim N"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done
[ -n "$CFG" ] || { echo "[verify] ERROR: --config required" >&2; exit 2; }
[ -n "$PER_DIM" ] || { echo "[verify] ERROR: --per-dim required" >&2; exit 2; }
OUT="$ROOT/subset_${PER_DIM}perdim/official_vbench/$CFG"
python3 - "$OUT" "$PER_DIM" <<'PY'
import json, os, sys
out, n_expect = sys.argv[1], int(sys.argv[2])
from pathlib import Path
from collections import Counter
meta = Path(out).parents[1] / "samples_meta.json"
counts = None
if meta.is_file():
    with meta.open(encoding="utf-8") as f:
        counts = Counter(d for row in json.load(f)["items"] for d in row["dimensions"])
dims = ["subject_consistency","background_consistency","temporal_flickering","motion_smoothness",
        "dynamic_degree","aesthetic_quality","imaging_quality","temporal_style","overall_consistency",
        "object_class","multiple_objects","color","spatial_relationship","appearance_style","human_action","scene"]
bad = []
for d in dims:
    p = os.path.join(out, f"{d}_result.json")
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        bad.append(f"{d}:missing"); continue
    try:
        j = json.load(open(p, encoding="utf-8"))
    except Exception as e:
        bad.append(f"{d}:badjson({e})"); continue
    if j.get("error"):
        bad.append(f"{d}:error({str(j.get('error'))[:120]})"); continue
    score = j.get("score", j.get("average_score"))
    n = j.get("n")
    if score is None or not isinstance(score, (int, float)):
        bad.append(f"{d}:score={score!r}"); continue
    expected = counts[d] if counts is not None else n_expect
    if n is None or int(n) != expected:
        bad.append(f"{d}:n={n!r},expect={expected}"); continue
if bad:
    print("[verify] FAIL config=%s dir=%s issues=%d: %s" % (os.path.basename(out), out, len(bad), "; ".join(bad)), file=sys.stderr)
    sys.exit(2)
print("[verify] OK config=%s dir=%s dims=16" % (os.path.basename(out), out))
PY
