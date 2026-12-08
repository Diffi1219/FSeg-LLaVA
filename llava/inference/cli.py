# CLI argument parsing and image record management.
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple


@dataclass
class ImageRecord:
    image_path: str
    output_path: str
    output_path_nobg: str
    image_id: str


def _parse_extra_bg(value):
    if isinstance(value, bool):
        return value
    lowered = str(value).lower()
    if lowered in {"1", "true", "yes", "y"}:
        return True
    if lowered in {"0", "false", "no", "n"}:
        return False
    if lowered in {"change", "subtract", "-1"}:
        return "Change"
    raise argparse.ArgumentTypeError("expected true, false, or Change")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Training-free open-vocabulary semantic segmentation with LLaVA priors.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-base", default=None)
    parser.add_argument("--load-4bit", action="store_true", help="Load LLaVA on CUDA using bitsandbytes NF4.")
    parser.add_argument("--vision-tower", default=None, help="Path to a local copy of the model's CLIP vision tower.")
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--image-list", default=None)
    parser.add_argument("--class-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--output-dir-nobg", required=True)
    parser.add_argument("--sam-checkpoint", required=True)
    parser.add_argument("--sam-model-type", default="vit_h", choices=["vit_b", "vit_l", "vit_h"])
    parser.add_argument("--sam-device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--dataset-format", default="auto", choices=["auto", "plain", "voc", "cityscapes"])
    parser.add_argument("--conv-mode", default=None)
    parser.add_argument("--image-aspect-ratio", default="resize", choices=["resize", "pad"])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--tth", type=float, default=0.19)
    parser.add_argument("--alpha", type=float, default=0.75)
    parser.add_argument("--par-iters", type=int, default=3)
    parser.add_argument("--start", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--extra-bg", type=_parse_extra_bg, default=True, metavar="{true,false,Change}")
    return parser


def normalize_args(args):
    if not hasattr(args, "image_root") and hasattr(args, "image_file_root_path"):
        args.image_root = args.image_file_root_path
    if not hasattr(args, "image_list") and hasattr(args, "image_file_list"):
        args.image_list = args.image_file_list
    if not hasattr(args, "output_dir") and hasattr(args, "save_path"):
        args.output_dir = args.save_path
    if not hasattr(args, "output_dir_nobg") and hasattr(args, "save_path_nobg"):
        args.output_dir_nobg = args.save_path_nobg
    if not hasattr(args, "sam_checkpoint") and hasattr(args, "sam_model_path"):
        args.sam_checkpoint = args.sam_model_path
    if not hasattr(args, "sam_model_type"):
        args.sam_model_type = "vit_h"
    if not hasattr(args, "model_base"):
        args.model_base = None
    if not hasattr(args, "load_4bit"):
        args.load_4bit = False
    if not hasattr(args, "vision_tower"):
        args.vision_tower = None
    if not hasattr(args, "sam_device"):
        args.sam_device = "auto"
    if not hasattr(args, "conv_mode"):
        args.conv_mode = None
    if not hasattr(args, "image_aspect_ratio"):
        args.image_aspect_ratio = "resize"
    if not hasattr(args, "max_new_tokens"):
        args.max_new_tokens = 128
    if not hasattr(args, "extra_bg"):
        args.extra_bg = True
    if not hasattr(args, "class_file"):
        args.class_file = None
    if not hasattr(args, "dataset_format"):
        args.dataset_format = "auto"
    if not hasattr(args, "batch_size"):
        args.batch_size = 1
    if not hasattr(args, "skip_existing"):
        args.skip_existing = False
    if not hasattr(args, "tth"):
        args.tth = 0.19
    if not hasattr(args, "alpha"):
        args.alpha = 0.75
    if not hasattr(args, "par_iters"):
        args.par_iters = 3
    return args


def _read_image_entries(image_root: str, image_list) -> List[str]:
    if image_list is None:
        image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        return sorted(path.name for path in Path(image_root).iterdir() if path.suffix.lower() in image_exts)
    if isinstance(image_list, (list, tuple)):
        return [str(item).strip() for item in image_list if str(item).strip()]
    with open(image_list, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def _infer_dataset_format(image_root: str, dataset_format: str) -> str:
    if dataset_format != "auto":
        return dataset_format
    root_lower = image_root.lower()
    if "voc2012" in root_lower or "voc2010" in root_lower:
        return "voc"
    if "city" in root_lower:
        return "cityscapes"
    return "plain"


def _resolve_image_path(image_root: str, entry: str, dataset_format: str) -> Tuple[str, str]:
    entry_path = Path(entry)
    if dataset_format == "cityscapes":
        image_id = entry_path.stem
        return str(Path(image_root) / f"{image_id}_leftImg8bit.png"), f"{image_id}_gtFine_labelTrainIds.png"
    if dataset_format == "voc":
        image_id = entry_path.stem
        return str(Path(image_root) / f"{image_id}.jpg"), f"{image_id}.png"
    if entry_path.suffix:
        return str(Path(image_root) / entry), f"{entry_path.stem}.png"
    return str(Path(image_root) / f"{entry}.jpg"), f"{entry}.png"


def build_image_records(args) -> List[ImageRecord]:
    dataset_format = _infer_dataset_format(args.image_root, args.dataset_format)
    records = []
    for entry in _read_image_entries(args.image_root, args.image_list):
        image_path, output_name = _resolve_image_path(args.image_root, entry, dataset_format)
        output_path = str(Path(args.output_dir) / output_name)
        output_path_nobg = str(Path(args.output_dir_nobg) / output_name)
        records.append(ImageRecord(
            image_path=image_path,
            output_path=output_path,
            output_path_nobg=output_path_nobg,
            image_id=Path(output_name).stem,
        ))
    return records


def main():
    args = build_parser().parse_args()
    from llava.inference.pipeline import eval_model

    eval_model(args)


def batch_main():
    parser = build_parser()
    parser.description = "Batched LLaVA-prior segmentation. Increase --batch-size to trade memory for speed."
    args = parser.parse_args()
    args.batch_size = max(1, args.batch_size)

    from llava.inference.pipeline import eval_model

    eval_model(args)
