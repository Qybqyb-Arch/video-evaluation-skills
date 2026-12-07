"""Resolve planned input files and record portable image hashes."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess

from make_tasks import digest, load, save
from prepare_images import prepare_images


def image_hash(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def images_for(tasks, root):
    images = {}
    for name in dict.fromkeys(t["image_name"] for t in tasks):
        if Path(name).name != name or not (root / name).is_file():
            raise ValueError(f"Missing or invalid input image: {name}")
        images[name] = (root / name).resolve()
    return images


def videos_for(tasks, root):
    expected = {t["output_name"] for t in tasks}
    found = defaultdict(list)
    for p in root.rglob("*"):
        if p.is_file() and p.name in expected:
            found[p.name].append(p.resolve())
    for name in sorted(expected):
        if len(found[name]) != 1:
            raise ValueError(f"Expected one copy of {name}, found {len(found[name])} in {root}")
    return {name: paths[0] for name, paths in found.items()}


def verify_images(tasks, root, reference, plan):
    if root is None:
        root = prepare_images(tasks, plan["ratio"])
    images = images_for(tasks, root)
    hashes = {name: image_hash(path) for name, path in images.items()}
    if reference:
        if reference["plan_digest"] != digest(plan):
            raise ValueError("Image record belongs to a different plan")
        for name, value in hashes.items():
            if reference["images"].get(name) != value:
                raise ValueError(f"Reference image changed: {name}")
    return images, hashes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--image-root", type=Path, help="existing reference images; defaults to the official cache")
    ap.add_argument("--videos-path", type=Path)
    ap.add_argument("--record", type=Path, help="write the generation-time image record")
    ap.add_argument("--reference", type=Path, help="compare against an existing image record")
    ap.add_argument("--decode", action="store_true", help="decode every image and video with FFmpeg")
    a = ap.parse_args()
    plan = load(a.tasks)
    tasks = plan["tasks"]
    images, hashes = verify_images(tasks, a.image_root, load(a.reference) if a.reference else None, plan)
    videos = videos_for(tasks, a.videos_path) if a.videos_path else {}
    if a.decode:
        width, height = map(int, plan["ratio"].split("-"))
        for p in images.values():
            info = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                            "-show_entries", "stream=width,height", "-of", "json", str(p)])
            stream = json.loads(info)["streams"][0]
            if abs(stream["width"] - stream["height"] * width / height) > max(3, stream["width"] * 0.01):
                ap.error(f"{p.name}: actual reference aspect ratio differs from {plan['ratio']}")
        video_files = set(videos.values())
        for p in [*images.values(), *videos.values()]:
            progress = subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-xerror",
                                                "-progress", "pipe:1", "-i", str(p), "-map", "0:v:0",
                                                "-f", "null", "-"], text=True)
            frames = [int(line[6:]) for line in progress.splitlines() if line.startswith("frame=")]
            if max(frames, default=0) < (2 if p in video_files else 1):
                ap.error(f"{p.name}: insufficient decodable frames")
    if a.record:
        record = {"plan_digest": digest(plan), "ratio": plan["ratio"], "images": hashes}
        if a.record.exists() and load(a.record) != record:
            ap.error("Existing image record differs. Check the plan and source images.")
        save(a.record, record)
    print(f"{len(images)} distinct input images, {len(videos)} planned videos located")


if __name__ == "__main__":
    main()
