"""Use the official CLI parser and scorer with a Windows-compatible result filename."""
import json
from datetime import datetime
from pathlib import Path

import torch
from evaluate import parse_args
from vbench2 import VBench2


class PlannedVBench2(VBench2):
    def build_full_info_json(self, videos_path, name, dimension_list, *args, **kwargs):
        rows = json.loads(Path(self.full_info_dir).read_text(encoding="utf-8-sig"))
        if kwargs.get("mode", "vbench_standard") == "custom_input" or not any("samples_per_prompt" in r for r in rows):
            return super().build_full_info_json(videos_path, name, dimension_list, *args, **kwargs)
        selected = []
        for row in rows:
            dim, = row["dimension"]
            if dim not in dimension_list:
                continue
            copies = row["samples_per_prompt"]
            if dim == "Diversity" and copies < 2:
                raise ValueError("Diversity needs two distinct samples for a pairwise comparison")
            paths = [Path(videos_path) / f"{row['prompt_en'][:180]}-{i}.mp4" for i in range(copies)]
            for path in paths:
                if not path.is_file():
                    raise FileNotFoundError(path)
            selected.append({**row, "video_list": [str(p.resolve()) for p in paths]})
        path = Path(self.output_path) / (name + "_full_info.json")
        path.write_text(json.dumps(selected, ensure_ascii=True), encoding="utf-8")
        return str(path)


def main():
    args = parse_args()
    prompts = []
    if args.prompt != "None" or args.prompt_file:
        if args.mode != "custom_input" or (args.prompt_file and args.prompt != "None"):
            raise ValueError("Specify only one prompt source in custom_input mode")
        if args.prompt_file:
            prompts = json.loads(Path(args.prompt_file).read_text(encoding="utf-8"))
            if not isinstance(prompts, dict):
                raise ValueError("Expected a file-to-prompt mapping")
        else:
            prompts = [args.prompt]
    scorer = PlannedVBench2(torch.device("cuda"), args.full_json_dir, args.output_path)
    scorer.evaluate(videos_path=args.videos_path, name=datetime.now().strftime("results_%Y-%m-%d_%H-%M-%S_%f"),
                    prompt_list=prompts, dimension_list=args.dimension, local=args.load_ckpt_from_local,
                    read_frame=args.read_frame, mode=args.mode,
                    imaging_quality_preprocessing_mode=args.imaging_quality_preprocessing_mode)


if __name__ == "__main__":
    main()
