import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def read_entries(image_list):
    with open(image_list, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def apply_reduce_zero_label(mask, ignore_index):
    mask = mask.copy()
    mask[mask == 0] = ignore_index
    valid = mask != ignore_index
    mask[valid] = mask[valid] - 1
    return mask


def intersect_and_union(pred, target, num_classes, ignore_index):
    valid = target != ignore_index
    pred = pred[valid]
    target = target[valid]

    pred_valid = (pred >= 0) & (pred < num_classes)
    target_valid = (target >= 0) & (target < num_classes)
    intersect = pred[(pred == target) & pred_valid & target_valid]

    area_intersect = np.bincount(intersect.astype(int), minlength=num_classes).astype(np.float64)
    area_pred = np.bincount(pred[pred_valid].astype(int), minlength=num_classes).astype(np.float64)
    area_target = np.bincount(target[target_valid].astype(int), minlength=num_classes).astype(np.float64)
    area_union = area_pred + area_target - area_intersect
    return area_intersect, area_union, area_pred, area_target


def resolve_name(entry, suffix):
    path = Path(entry)
    stem = path.stem if path.suffix else entry
    return f"{stem}{suffix}"


def evaluate(args):
    total_intersect = np.zeros(args.num_classes, dtype=np.float64)
    total_union = np.zeros(args.num_classes, dtype=np.float64)
    total_pred = np.zeros(args.num_classes, dtype=np.float64)
    total_target = np.zeros(args.num_classes, dtype=np.float64)
    entries = read_entries(args.image_list)
    if args.limit is not None:
        entries = entries[args.start : args.start + args.limit]
    else:
        entries = entries[args.start :]

    missing = []
    for entry in entries:
        pred_path = Path(args.pred_dir) / resolve_name(entry, args.pred_suffix)
        gt_path = Path(args.gt_dir) / resolve_name(entry, args.gt_suffix)
        if not pred_path.exists() or not gt_path.exists():
            missing.append({"entry": entry, "pred": str(pred_path), "gt": str(gt_path)})
            continue

        pred = np.array(Image.open(pred_path), dtype=np.int64)
        target = np.array(Image.open(gt_path), dtype=np.int64)
        if pred.shape != target.shape:
            if not args.resize_pred_to_gt:
                raise ValueError(
                    f"Shape mismatch for {entry}: pred {pred.shape} vs gt {target.shape}. "
                    "Pass --resize-pred-to-gt to mimic the old helper behavior."
                )
            pred_img = Image.fromarray(pred.astype(np.uint8))
            pred = np.array(
                pred_img.resize((target.shape[1], target.shape[0]), Image.Resampling.NEAREST),
                dtype=np.int64,
            )
        if args.reduce_zero_label:
            target = apply_reduce_zero_label(target, args.ignore_index)
        if args.pred_offset:
            pred = pred + args.pred_offset
        area_intersect, area_union, area_pred, area_target = intersect_and_union(
            pred, target, args.num_classes, args.ignore_index
        )
        total_intersect += area_intersect
        total_union += area_union
        total_pred += area_pred
        total_target += area_target

    with np.errstate(divide="ignore", invalid="ignore"):
        iou = total_intersect / total_union
        acc = total_intersect / total_target
        miou = float(np.nanmean(iou) * 100.0)
        pixel_acc = float(total_intersect.sum() / total_target.sum() * 100.0)

    result = {
        "samples": len(entries),
        "evaluated": len(entries) - len(missing),
        "missing": len(missing),
        "mIoU": miou,
        "aAcc": pixel_acc,
        "mAcc": float(np.nanmean(acc) * 100.0),
        "per_class_iou": (iou * 100.0).tolist(),
        "per_class_acc": (acc * 100.0).tolist(),
    }
    print(json.dumps(result, indent=2))
    if missing:
        print("Missing files:")
        for item in missing[:20]:
            print(item)


def build_parser():
    parser = argparse.ArgumentParser(description="Evaluate semantic segmentation masks with mIoU.")
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--gt-dir", required=True)
    parser.add_argument("--image-list", required=True)
    parser.add_argument("--num-classes", type=int, required=True)
    parser.add_argument("--pred-suffix", default=".png")
    parser.add_argument("--gt-suffix", default=".png")
    parser.add_argument("--ignore-index", type=int, default=255)
    parser.add_argument("--reduce-zero-label", action="store_true")
    parser.add_argument("--pred-offset", type=int, default=0)
    parser.add_argument("--resize-pred-to-gt", action="store_true")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    return parser


if __name__ == "__main__":
    evaluate(build_parser().parse_args())
