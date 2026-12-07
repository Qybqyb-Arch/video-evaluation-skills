"""Run one AVGen-Bench scorer using the selected module's own Python environment."""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from make_subset_prompts import read, rounds
from report_metrics import METRICS, score_result, tag_arg


MODULE_DIR = {"q_align": "Q-Align", "audiobox": "audiobox-aesthetics", "syncformer": "Syncformer",
              "syncnet": "syncnet_python", "videophy": "videophy/VIDEOPHY2", "facial": "facial_consistency"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--module", choices=MODULE_DIR, required=True)
    ap.add_argument("--videos-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--run-tag", type=tag_arg, required=True)
    ap.add_argument("--videophy-checkpoint", default="videophy_2_auto")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--device", help="Pass a device supported by Q-Align, Synchformer or VideoPhy2")
    ap.add_argument("--ctx-id", type=int, help="InsightFace execution context")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    plan = read(a.plan)
    root, videos = a.out_dir.resolve(), a.videos_dir.resolve()
    if plan.get("round_layout"):
        codes = []
        for folder, subplan in rounds(plan):
            if not a.dry_run and score_result(root / folder, a.run_tag, a.module, subplan)["status"] == "ok":
                continue
            codes.append(run_one(a, ap, subplan, root / folder, videos / folder))
        return int(any(codes))
    return run_one(a, ap, plan, root, videos)


def run_one(a, ap, plan, root, videos):
    m, tag = a.module, a.run_tag
    if a.device and m not in ("q_align", "syncformer", "videophy"):
        ap.error("Selected module does not expose --device")
    if a.ctx_id is not None and m != "facial":
        ap.error("--ctx-id applies to facial")
    if a.workers is not None and (m != "syncnet" or a.workers < 1):
        ap.error("--workers requires syncnet and a positive value")
    workdir = a.repo.resolve() / "eval" / MODULE_DIR[m]
    output = root / METRICS[m][1].format(tag=tag)
    interpreter = os.path.abspath(shutil.which(a.python) or os.path.expanduser(a.python))
    cmd = [interpreter, str(workdir / "batch_eval.py")]
    if m == "facial":
        cmd += ["--root_videos", str(videos), "--prompts_dir", str(workdir / "prompts_expected_faces"),
                "--out_json", str(output)]
    elif m == "syncnet":
        cmd += ["--video_root", str(videos), "--save_csv", str(output), "--conf_th", "1.0",
                "--data_dir", str(output.parent / "work_batch"), "--inference_py", "inference.py"]
        if a.workers is not None:
            cmd += ["--workers", str(a.workers)]
    else:
        cmd += ["--root", str(videos), "--save_summary_csv", str(output),
                "--save_csv", str(output.with_name(f"{tag}_per_video.csv"))]
        if m == "syncformer":
            cmd += ["--exp_name", "24-01-04T16-39-21"]
        if m == "videophy":
            ckpt = Path(a.videophy_checkpoint)
            cmd += ["--checkpoint", str(ckpt.resolve()) if ckpt.exists() else str(ckpt), "--task", "pc"]
    if a.device:
        cmd += ["--device", a.device]
    if a.ctx_id is not None:
        cmd += ["--ctx_id", str(a.ctx_id)]
    print("cwd:", workdir, "\nargv:", cmd, flush=True)
    if not (workdir / "batch_eval.py").is_file() or not Path(interpreter).is_file():
        ap.error("Scorer entry point or selected interpreter missing")
    if a.dry_run:
        return 0
    expected = {task["video"] for task in plan["tasks"]}
    present = {p.relative_to(videos).as_posix() for p in videos.rglob("*")
               if p.is_file() and p.suffix.lower() == ".mp4"}
    if not expected or present != expected or any((videos / n).stat().st_size == 0 for n in present):
        ap.error("Input set differs from plan. Run check_inputs.py for details.")
    if output.exists():
        ap.error(f"Existing score: audit with report_metrics.py. For a new attempt use a fresh result directory.")
    output.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join([str(Path(interpreter).parent), env.get("PATH", "")])
    env["PYTHONPATH"] = os.pathsep.join([str(workdir), env.get("PYTHONPATH", "")])
    status = subprocess.run(cmd, cwd=workdir, env=env).returncode
    if status:
        if output.exists():
            os.replace(output, output.with_suffix(output.suffix + ".failed"))
        return status
    rec = score_result(root, tag, m, plan)
    print(rec)
    return int(rec["status"] != "ok")


if __name__ == "__main__":
    raise SystemExit(main())
