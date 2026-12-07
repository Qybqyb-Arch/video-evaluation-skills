#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Idempotent portability patches for a VBench-2.0 source checkout.

Select a workaround for an observed error in an isolated environment.

Required env:
  VBENCH2_REPO   path to VBench-2.0 source (contains vbench2/)
  VBENCH2_VENV   path to the Python venv (used to locate site-packages)
Optional:
  VBENCH2_CACHE_DIR   used by YOLO-World CLIP path patches
"""
import glob
import os
import shutil
import sys
import sysconfig
from pathlib import Path

REPO = os.environ.get("VBENCH2_REPO", "")
VENV = os.environ.get("VBENCH2_VENV", "")
CACHE = os.environ.get("VBENCH2_CACHE_DIR", "")

if not REPO or not (Path(REPO) / "vbench2").is_dir():
    raise SystemExit(f"[patches] invalid VBENCH2_REPO: {REPO!r}")
REPO = str(Path(REPO).resolve())
if not VENV:
    VENV = str(Path(sys.executable).resolve().parent.parent)
SP = sysconfig.get_paths()["purelib"]
CHANGED = []


def _read(p):
    return Path(p).read_text(encoding="utf-8")


def _write(p, s):
    Path(p).write_text(s, encoding="utf-8")
    CHANGED.append(str(p))


def _replace_file(path, old, new, marker=None, required=True):
    p = Path(path)
    if not p.is_file():
        if required:
            raise FileNotFoundError(p)
        return
    s = _read(p)
    if marker and marker in s:
        return
    if old not in s:
        if required:
            raise RuntimeError(f"pattern not found in {p}: {old[:80]!r}")
        return
    _write(p, s.replace(old, new, 1))


def patch_llava_attn():
    p = Path(REPO) / "vbench2/third_party/LLaVA_NeXT/llava/model/builder.py"
    _replace_file(p,
                  'torch_dtype="float16",attn_implementation="flash_attention_2"',
                  'torch_dtype="float16",attn_implementation="sdpa"',
                  marker='attn_implementation="sdpa"')
    _replace_file(p,
                  'torch_dtype="float16", attn_implementation="flash_attention_2"',
                  'torch_dtype="float16", attn_implementation="sdpa"',
                  marker='attn_implementation="sdpa"')


def patch_llava_image_newline_device():
    p = Path(REPO) / "vbench2/third_party/LLaVA_NeXT/llava/model/llava_arch.py"
    _replace_file(
        p,
        'image_feature = torch.cat((image_feature, self.model.image_newline[None]), dim=0)',
        'image_feature = torch.cat((image_feature, self.model.image_newline[None].to(image_feature.device)), dim=0)',
        marker='.to(image_feature.device)',
    )


def patch_llava_siglip_local():
    p = Path(REPO) / "vbench2/third_party/LLaVA_NeXT/llava/model/multimodal_encoder/siglip_encoder.py"
    s = _read(p)
    if 'SigLipVisionModel(_siglip_cfg)' not in s:
        old = '''    def load_model(self, device_map=None):
        if self.is_loaded:
            rank0_print("{} is already loaded, `load_model` called again, skipping.".format(self.vision_tower_name))
            return

        self.vision_tower = SigLipVisionModel.from_pretrained(self.vision_tower_name, device_map=device_map)
'''
        new = '''    def load_model(self, device_map=None):
        if self.is_loaded:
            rank0_print("{} is already loaded, `load_model` called again, skipping.".format(self.vision_tower_name))
            return

        _siglip_override = os.environ.get("VBENCH2_SIGLIP_PATH")
        if _siglip_override and os.path.isdir(_siglip_override):
            rank0_print(f"Using local SigLIP vision-tower config: {_siglip_override}")
            self.vision_tower_name = _siglip_override
            _siglip_cfg = SigLipVisionConfig.from_pretrained(_siglip_override)
            self.vision_tower = SigLipVisionModel(_siglip_cfg)
        else:
            self.vision_tower = SigLipVisionModel.from_pretrained(self.vision_tower_name, device_map=device_map)
'''
        if old not in s:
            raise RuntimeError(f"siglip load_model pattern not found in {p}")
        _write(p, s.replace(old, new, 1))


def patch_instance_split_ffmpeg():
    p = Path(REPO) / "vbench2/third_party/Instance_detector/split.py"
    s = _read(p)
    if 'VBENCH2_SPLIT_PATCHED' in s:
        return
    old_imports = "import os\nimport subprocess\nimport json\nfrom pathlib import Path\n"
    new_imports = ("import os\nimport subprocess\nimport json\nfrom pathlib import Path\n"
                   "import cv2  # VBENCH2_SPLIT_PATCHED\n"
                   "import imageio_ffmpeg  # VBENCH2_SPLIT_PATCHED\n")
    if old_imports not in s:
        raise RuntimeError(f"instance split import block not found in {p}")
    s = s.replace(old_imports, new_imports, 1)
    old_probe = '''def get_video_info(filepath):
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=avg_frame_rate,duration",
        "-of", "json", filepath
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    info = json.loads(result.stdout)
    duration = float(info['streams'][0]['duration'])
    fr_str = info['streams'][0]['avg_frame_rate']
    if '/' in fr_str:
        num, den = map(int, fr_str.split('/'))
        fps = num / den if den != 0 else 25
    else:
        fps = float(fr_str)
    return duration, fps
'''
    new_probe = '''def get_video_info(filepath):
    # VBENCH2_SPLIT_PATCHED: use OpenCV instead of system ffprobe.
    cap = cv2.VideoCapture(filepath)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    duration = frame_count / fps if fps else 0.0
    return float(duration), float(fps)
'''
    if old_probe not in s:
        raise RuntimeError(f"get_video_info block not found in {p}")
    s = s.replace(old_probe, new_probe, 1)
    old_cmd = '''        cmd = [
            "ffmpeg", "-y",
            "-i", filepath,
'''
    new_cmd = '''        cmd = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-y",  # VBENCH2_SPLIT_PATCHED
            "-i", filepath,
'''
    if old_cmd not in s:
        raise RuntimeError(f"ffmpeg cmd block not found in {p}")
    _write(p, s.replace(old_cmd, new_cmd, 1))


def patch_mm_version_guards():
    for pkg in ("mmdet", "mmyolo"):
        p = Path(SP) / pkg / "__init__.py"
        if not p.is_file():
            continue
        s = _read(p)
        if "mmcv_maximum_version = '2.3.0'" in s or 'mmcv_maximum_version = "2.3.0"' in s:
            continue
        ns = s.replace("mmcv_maximum_version = '2.1.0'", "mmcv_maximum_version = '2.3.0'")
        ns = ns.replace('mmcv_maximum_version = "2.1.0"', 'mmcv_maximum_version = "2.3.0"')
        if ns != s:
            _write(p, ns)


def patch_timm_pil_interp():
    old = "from timm.data.transforms import _pil_interp"
    new = "from timm.data.transforms import str_to_pil_interp as _pil_interp  # VBENCH2 env patch (timm>=0.9)"
    for p in glob.glob(os.path.join(REPO, "vbench2", "third_party", "ViTDetector", "**", "*.py"), recursive=True):
        s = _read(p)
        if new in s or old not in s:
            continue
        _write(p, s.replace(old, new))


def _yolo_config_paths():
    d = Path(REPO) / "vbench2/third_party/YOLO-World"
    return sorted(glob.glob(str(d / "yolo_world_v2_*_lvis_minival.py")))


def patch_yolo_clip_configs():
    header = ("import os as _os\n"
              "_vb2_cache = _os.environ.get('VBENCH2_CACHE_DIR') or _os.path.join(_os.path.expanduser('~'), '.cache', 'vbench2')\n"
              "text_model_name = _os.path.join(_vb2_cache, 'openai', 'clip-vit-base-patch32')\n")
    for p in _yolo_config_paths():
        s = _read(p)
        if 'text_model_name = _os.path.join' in s and 'model_name=text_model_name' in s:
            continue
        if 'text_model_name = _os.path.join' not in s:
            lines = s.splitlines()
            out, inserted = [], False
            for line in lines:
                if not inserted and 'text_model_name' in line:
                    out.append(header.rstrip('\n'))
                    inserted = True
                    continue
                if 'text_model_name' in line:
                    continue
                out.append(line)
            if not inserted:
                out = [header.rstrip('\n')] + out
            s = '\n'.join(out) + '\n'
        # Ensure model_name is passed.
        old = ("            type='HuggingCLIPLanguageBackbone',\n"
               "            frozen_modules=['all']))")
        new = ("            type='HuggingCLIPLanguageBackbone',\n"
               "            model_name=text_model_name,\n"
               "            frozen_modules=['all']))")
        if 'model_name=text_model_name' not in s and old in s:
            s = s.replace(old, new, 1)
        if not Path(p + '.orig').exists():
            shutil.copy2(p, p + '.orig')
        _write(p, s)


def patch_yolo_backbone_clip_path():
    p = Path(REPO) / "vbench2/third_party/YOLO-World/yolo_world/models/backbones/mm_backbone.py"
    s = _read(p)
    if 'VBENCH2_CLIP_PATH' in s:
        return
    old_import = 'import itertools\n'
    new_import = 'import itertools\nimport os\n'
    old = '''        super().__init__(init_cfg=init_cfg)

        self.frozen_modules = frozen_modules
        self.training_use_cache = training_use_cache
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
'''
    new = '''        super().__init__(init_cfg=init_cfg)

        _clip_override = os.environ.get("VBENCH2_CLIP_PATH")
        if _clip_override and os.path.isdir(_clip_override):
            model_name = _clip_override

        self.frozen_modules = frozen_modules
        self.training_use_cache = training_use_cache
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
'''
    if old_import not in s or old not in s:
        raise RuntimeError(f"YOLO-World backbone patterns not found in {p}")
    s = s.replace(old_import, new_import, 1).replace(old, new, 1)
    if not Path(p + '.orig').exists():
        shutil.copy2(p, p + '.orig')
    _write(p, s)


def main():
    import argparse
    patches = {name[6:]: fn for name, fn in globals().items() if name.startswith("patch_")}
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("fix", nargs="+", choices=sorted(patches))
    for name in ap.parse_args().fix:
        patches[name]()
    print("[patches] changed:", CHANGED or "none")


if __name__ == "__main__":
    main()
