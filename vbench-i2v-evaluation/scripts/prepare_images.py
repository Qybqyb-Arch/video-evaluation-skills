"""Cache the official VBench-I2V crop archive and materialize planned inputs."""
import argparse
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import zipfile
import zlib
from urllib.request import Request, urlopen

from make_tasks import ASSET, load


# crop.zip from Vchitect/VBench's vbench2_beta_i2v/download_data.sh.
URL = ("https://drive.usercontent.google.com/download?"
       "id=1Y_JnYnyJ3a6QhiranoX0MQVZFcTDPekZ&export=download&confirm=t")
ARCHIVE_BYTES = 2459914664
RANGE_BYTES = 8 * 1024 * 1024
RATIOS = ("1-1", "16-9", "8-5", "7-4", "3-2")


def default_cache():
    override = os.environ.get("VBENCH_I2V_IMAGE_CACHE")
    if override:
        return Path(override).expanduser()
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "vbench-i2v" / "images"


def ensure_archive(cache):
    archive = cache / "crop.zip"
    if archive.is_file() and archive.stat().st_size == ARCHIVE_BYTES and zipfile.is_zipfile(archive):
        return archive
    partial = cache / "crop.zip.part"
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > ARCHIVE_BYTES:
        partial.unlink()
        offset = 0
    if offset < ARCHIVE_BYTES:
        print(f"Downloading official crop.zip ({offset}/{ARCHIVE_BYTES} bytes cached)", file=sys.stderr)
    while offset < ARCHIVE_BYTES:
        end = min(offset + RANGE_BYTES, ARCHIVE_BYTES) - 1
        request = Request(URL, headers={"Range": f"bytes={offset}-{end}"})
        with urlopen(request, timeout=90) as response:
            if response.headers.get_content_type() == "text/html":
                raise ValueError("Google Drive did not serve the archive (access or download quota). "
                                 "Retry later or use existing official images with --image-root.")
            if response.status == 206:
                expected = f"bytes {offset}-{end}/{ARCHIVE_BYTES}"
                if response.headers.get("Content-Range") != expected:
                    raise ValueError("Unexpected byte range for the official image archive")
            elif response.status == 200:
                offset = 0  # A server without range support returned the full file.
                end = ARCHIVE_BYTES - 1
            else:
                raise ValueError(f"Unexpected download status {response.status}")
            length = response.headers.get("Content-Length")
            if length and int(length) != end - offset + 1:
                raise ValueError("Unexpected archive size. Check the current official release.")
            with partial.open("ab" if offset else "wb") as out:
                shutil.copyfileobj(response, out, 1024 * 1024)
            offset = partial.stat().st_size
            if offset != end + 1:
                raise OSError("Incomplete crop.zip segment; rerun to resume the download")
    if not zipfile.is_zipfile(partial):
        partial.unlink()
        raise ValueError("Downloaded file is not a ZIP archive; rerun to retry")
    partial.replace(archive)
    return archive


def matches_member(path, info):
    if not path.is_file() or path.stat().st_size != info.file_size:
        return False
    checksum = 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            checksum = zlib.crc32(chunk, checksum)
    return checksum == info.CRC


def prepare_images(tasks, ratio, cache=None):
    if ratio not in RATIOS:
        raise ValueError(f"No bundled official crop for {ratio}; supply --image-root for this ratio")
    names = {t["image_name"] for t in tasks}
    official = {row["image_name"] for row in load(ASSET)}
    if not names or names - official or any(Path(n).name != n for n in names):
        raise ValueError("Automatic preparation requires official VBench-I2V image names")
    cache = (cache or default_cache()).expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    root = cache / "crop" / ratio
    # SQLite's OS-backed lock is released even if a downloading process is killed.
    lock = sqlite3.connect(str(cache / "prepare.sqlite"), timeout=3600)
    try:
        lock.execute("BEGIN IMMEDIATE")
        archive = ensure_archive(cache)
        root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as bundle:
            for name in sorted(names):
                info = bundle.getinfo(f"crop/{ratio}/{name}")
                target = root / name
                if matches_member(target, info):
                    continue
                temp = target.with_suffix(".part")
                try:
                    with bundle.open(info) as source, temp.open("wb") as out:
                        shutil.copyfileobj(source, out, 1024 * 1024)
                    temp.replace(target)
                finally:
                    temp.unlink(missing_ok=True)
    except zipfile.BadZipFile:
        archive.unlink(missing_ok=True)
        raise ValueError("Damaged cached image archive; rerun to fetch a fresh copy") from None
    finally:
        lock.close()
    return root


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path)
    args = ap.parse_args()
    plan = load(args.tasks)
    print(prepare_images(plan["tasks"], plan["ratio"], args.cache_dir))


if __name__ == "__main__":
    main()
