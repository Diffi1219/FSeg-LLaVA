# LLaVA-Prior

The Power of Prior: Training-Free Open-Vocabulary Semantic Segmentation with LLaVA.

[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)

This repository contains the inference code for **The Power of Prior: Training-Free Open-Vocabulary Semantic Segmentation with LLaVA**. It builds on [LLaVA](https://github.com/haotian-liu/LLaVA) and [Segment Anything](https://github.com/facebookresearch/segment-anything).

## Method

The pipeline has three stages:

1. **Class verification**: ask LLaVA whether each target category appears in the image.
2. **Activation map generation**: convert LLaVA hidden states, attentions, and CLIP patch features into class activation maps.
3. **SAM refinement**: derive point and box prompts from activation regions and refine the final semantic mask.

## Repository Layout

```text
.
├── infer.py                    # CLI wrapper for inference
├── run_batch.py                # CLI wrapper with batch-size guard
├── configs/                    # Dataset class-name files
├── llava/
│   ├── activation.py           # Activation and SAM-prompt utilities
│   ├── PAR.py                  # Pixel affinity refinement module
│   ├── inference/              # Main inference package
│   ├── model/                  # Adapted LLaVA model code
│   ├── mm_utils.py             # Image preprocessing utilities
│   └── eval/run_llava.py       # Backward-compatible wrapper
├── tools/evaluate_miou.py      # Segmentation evaluation helper
├── CONTRIBUTING.md
├── pyproject.toml
└── requirements.txt
```

Generated outputs are intentionally ignored by git. Use `runs/`, `results/`, or another external directory for masks and logs.

## Installation

```bash
conda create -n llava-prior python=3.10 -y
conda activate llava-prior
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Download the required checkpoints separately:

- LLaVA checkpoint, for example `liuhaotian/llava-v1.5-7b`
- SAM checkpoint, for example `sam_vit_h_4b8939.pth`

## Data Format

Each dataset needs:

- an image root directory;
- an optional image list, one image id or filename per line;
- a class file, one class name per line.

Class files live in `configs/`. Comma-separated class aliases are supported, for example:

```text
building, edifice
windowpane, window
```

Dataset path handling is controlled by `--dataset-format`:

| Format         | Image-list entry            | Resolved image                                           |
| -------------- | --------------------------- | -------------------------------------------------------- |
| `plain`      | `ADE_val_00000001.jpg`    | `<image-root>/ADE_val_00000001.jpg`                    |
| `plain`      | `ADE_val_00000001`        | `<image-root>/ADE_val_00000001.jpg`                    |
| `voc`        | `2007_000033`             | `<image-root>/2007_000033.jpg`                         |
| `cityscapes` | `frankfurt_000000_000294` | `<image-root>/frankfurt_000000_000294_leftImg8bit.png` |
| `auto`       | any                         | inferred from `--image-root`                           |

## Inference

Single-class-query mode:

```bash
python infer.py \
  --model-path /path/to/llava-v1.5-7b \
  --image-root /path/to/VOC2012/JPEGImages \
  --image-list /path/to/VOC2012/ImageSets/Segmentation/val.txt \
  --class-file /path/to/cls_voc20.txt \
  --output-dir runs/voc21_bg \
  --output-dir-nobg runs/voc21 \
  --sam-checkpoint /path/to/sam_vit_h_4b8939.pth \
  --dataset-format voc \
  --image-aspect-ratio resize \
  --batch-size 1
```

Batched class-query mode:

```bash
python run_batch.py \
  --model-path /path/to/llava-v1.5-7b \
  --image-root /path/to/ADEChallengeData2016/images/validation \
  --class-file /path/to/cls_ade20k.txt \
  --output-dir runs/ade150_bg \
  --output-dir-nobg runs/ade150 \
  --sam-checkpoint /path/to/sam_vit_h_4b8939.pth \
  --dataset-format plain \
  --batch-size 2
```

Useful options:

- `--batch-size`: number of class queries per LLaVA forward pass. Larger values can be faster but use more memory.
- `--start` and `--limit`: run a slice of the image list.
- `--skip-existing`: resume by skipping masks that already exist in `--output-dir-nobg`.
- `--tth` and `--alpha`: activation threshold controls.
- `--extra-bg Change`: subtract one from the no-background output, matching the legacy setting used for datasets that expect shifted labels.

## Evaluation

The evaluation helper matches the core aggregation logic of mmseg's `IoUMetric`:
empty classes are skipped with `NaN`-aware averaging, and `aAcc` / `mAcc` are
reported alongside `mIoU`.

VOC-style masks:

```bash
python tools/evaluate_miou.py \
  --pred-dir runs/voc21_bg \
  --gt-dir /path/to/VOC2012/SegmentationClass \
  --image-list /path/to/VOC2012/ImageSets/Segmentation/val.txt \
  --num-classes 21
```

## Citation

```bibtex
@inproceedings{zhang2026power,
  title={The Power of Prior: Training-Free Open-Vocabulary Semantic Segmentation with LLaVA},
  author={Bingfeng Zhang and Siyue Yu and Hui Li and Jiahua Lin and Wenwu Wang and Jimin Xiao},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={6336--6345},
  year={2026}
}
```

## Acknowledgements

This project builds on LLaVA and Segment Anything. Please follow their licenses and model terms when using the corresponding code and checkpoints.
